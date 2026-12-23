"""Ordinary and block SR, with explicit persistent and runtime solve state."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, cast

import torch
import torch.distributed as dist
from loguru import logger
from torch import Tensor
from torch.nn import Module
from torch.nn.parallel import DistributedDataParallel as DDP

from pynqs.config import dtype_config
from pynqs.distributed import get_rank
from pynqs.linalg import (
    IterativeInfo,
    LinearOperator,
    NormalEquations,
    SolveSpace,
    VectorLayout,
    solve_dense,
    solve_least_squares,
    solve_linear,
)

from ..config import SRConfig
from .blocks import BlockKey, ParameterBlock, build_parameter_blocks
from .damping import TraceState, effective_damping
from .derivatives import LogDerivative, SRJacobian
from .utils_sr import assign_flat_grad


class SolveInfo(IterativeInfo, total=False):
    solver: Literal["direct", "iterative"]
    space: Literal["sample", "parameter", "mixed"]
    configured_damping: float
    effective_damping: float
    residual_kind: str
    blocks: dict[str, "SolveInfo"]


@dataclass
class SolveRuntime:
    initial_guess: Tensor | None = None
    method: str | None = None
    memory_estimate_logged: bool = False


@dataclass
class SRState:
    """Trace metadata and runtime caches are physically separate mappings."""

    trace_states: dict[BlockKey, TraceState] = field(default_factory=dict)
    runtime: dict[BlockKey, SolveRuntime] = field(default_factory=dict)

    def for_block(self, key: BlockKey) -> tuple[TraceState, SolveRuntime]:
        if key not in self.trace_states:
            self.trace_states[key] = {}
        if key not in self.runtime:
            self.runtime[key] = SolveRuntime()
        return self.trace_states[key], self.runtime[key]

    def proposal(self) -> "SRState":
        return SRState(
            {key: dict(value) for key, value in self.trace_states.items()},
            {key: replace(value) for key, value in self.runtime.items()},
        )

    def reset_runtime(self) -> None:
        self.runtime.clear()

    def prune(self, blocks: Sequence[ParameterBlock]) -> None:
        active = {block.key for block in blocks}
        for mapping in (self.trace_states, self.runtime):
            for key in set(mapping) - active:
                del mapping[key]


def _log_direct_memory(jacobian: SRJacobian, space: SolveSpace, label: str) -> None:
    """Estimate dominant live tensors before allocation, using the largest shard.

    Rank zero retains the Gram matrix, a shifted FP64 copy and an FP64 LU
    factor. Autograd activations and backend workspace cannot be inferred here.
    Layer blocks pass their own P and are solved sequentially.
    """
    if get_rank() != 0:
        return
    samples, params = jacobian.n_samples, jacobian.n_params
    world = len(jacobian.counts)
    itemsize = jacobian.prob.element_size()
    rows = max(jacobian.counts) * params * itemsize
    width = (params + world - 1) // world
    columns = samples * width * itemsize
    factor, construction = rows, rows
    if space == "sample" and world > 1:
        retained_rows = rows if jacobian.keep_rows else 0
        packed = world * max(jacobian.counts) * width * itemsize
        factor = columns + retained_rows
        construction = max(rows + packed, retained_rows + packed + columns)
    size = samples if space == "sample" else params
    gram = size * size * itemsize
    fp64_solve = 2 * size * size * 8  # Shifted system and LU factors on rank zero.
    peak = max(construction, factor + gram + fp64_solve)
    mib = 1024**2
    logger.info(
        "{} direct memory estimate: space={}, Ns={}, P={}, Jacobian={}; "
        "Jacobian shards<={:.3f} MiB/rank, Gram={:.3f} MiB/rank, "
        "FP64 system+LU~{:.3f} MiB on rank 0, peak~{:.3f} MiB/rank "
        "(main tensors; excludes model, autograd and backend workspace)",
        label,
        space,
        samples,
        params,
        jacobian.dtype,
        factor / mib,
        gram / mib,
        fp64_solve / mib,
        peak / mib,
        master=True,
    )


def _initial_guess(jacobian: SRJacobian, runtime: SolveRuntime, method: str) -> Tensor | None:
    previous = runtime.initial_guess
    compatible = (
        runtime.method == method and isinstance(previous, Tensor) and previous.numel() == jacobian.n_params
    )
    # All ranks must choose the same warm/cold branch, including empty ranks.
    valid = torch.tensor(int(compatible), device=jacobian.device)
    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    return previous.to(jacobian.prob) if valid.item() else None


def prepare_sr_inputs(
    model: DDP | Module, sample: Tensor, eloc: Tensor, eloc_mean: Tensor, prob: Tensor
) -> tuple[Module, Tensor, Tensor, VectorLayout]:
    """Prepare the shared real SR inputs once, before iterating over blocks."""
    if eloc.is_complex() or eloc_mean.is_complex() or prob.is_complex():
        raise NotImplementedError("SR requires real energies and probabilities")
    module = model.module if isinstance(model, DDP) else model
    prob = prob.reshape(-1).to(device=sample.device, dtype=dtype_config.real_dtype)
    rhs = (eloc.reshape(-1).to(prob) - eloc_mean.to(prob)) * prob.sqrt()
    return module, prob, rhs, VectorLayout.from_local_size(len(sample), sample.device)


@torch.no_grad()
def solve_sr_block(
    jacobian: SRJacobian,
    rhs: Tensor,
    config: SRConfig,
    trace_state: TraceState,
    runtime: SolveRuntime,
    step: int = 0,
    column_scale: Tensor | None = None,
    label: str = "SR",
    *,
    damping_value: float,
    reference: Tensor | None = None,
) -> tuple[Tensor, SolveInfo]:
    """Return the block's solve vector in parameter coordinates, plus diagnostics.

    AdamSR correction returns z; the caller assembles mhat + D*z.
    """
    space = config.resolve_space(jacobian.n_samples, jacobian.n_params)
    direct = config.solver == "direct"
    rhs = rhs.to(jacobian.prob)
    if direct:
        if not runtime.memory_estimate_logged:
            _log_direct_memory(jacobian, space, label)
            runtime.memory_estimate_logged = True
        # Build A before the reference product; kernel(scale) may consume it as B.
        jacobian.materialize(space)
    if reference is not None:
        rhs = rhs - jacobian.matvec(reference.to(jacobian.prob))
    if direct:
        kernel, factor = jacobian.kernel(space, column_scale)
    else:
        kernel, factor = None, jacobian.operator(column_scale)
    damping = effective_damping(
        jacobian, config, trace_state, step, column_scale, kernel, damping_value=damping_value
    )
    if space == "sample":
        layout = factor.range
        size = factor.shape[0]
    else:
        layout = factor.domain
        size = factor.shape[1]
    use_warm_start = not direct and space == "parameter" and config.iterative.warm_start
    if direct:
        if space == "sample":
            normal_rhs = rhs
        else:
            normal_rhs = factor.adjoint(rhs)
        target = layout.gather(normal_rhs.double())
        solution, info = solve_dense(kernel, target, damping=damping, dtype=torch.float64)
        solution = layout.local(solution)
    else:
        iterative = config.iterative
        guess = _initial_guess(jacobian, runtime, iterative.method) if use_warm_start else None
        max_iter = iterative.max_iter if iterative.max_iter is not None else size
        actions = jacobian.iteration_operator(column_scale)
        if iterative.method == "lsmr":
            solution, info = solve_least_squares(
                actions,
                rhs,
                damping=math.sqrt(damping),
                x0=guess,
                tol=iterative.tol,
                max_iter=max_iter,
                use_fp64=iterative.fp64_inner_products,
            )
        else:
            equation = NormalEquations(factor.matvec, factor.adjoint, rhs, damping, space)
            matvec = equation.iteration_matvec(actions.matvec, actions.adjoint)
            operator = LinearOperator((size, size), matvec, domain=layout, range=layout)
            solution, info = solve_linear(
                operator,
                equation.build_rhs(),
                x0=guess,
                tol=iterative.tol,
                max_iter=max_iter,
                use_fp64=iterative.fp64_inner_products,
            )
    if space == "sample":
        direction = factor.adjoint(solution)
    else:
        direction = solution
    direction = direction.to(jacobian.dtype)
    if not torch.isfinite(direction).all():
        raise RuntimeError(f"{label} direction is not finite")
    runtime.initial_guess = solution.detach().clone() if use_warm_start else None
    runtime.method = config.iterative.method if use_warm_start else None
    solve_info = cast(SolveInfo, info)
    solve_info.update(
        solver=config.solver,
        space=space,
        configured_damping=damping_value,
        effective_damping=damping,
    )
    if get_rank() == 0:
        logger.info(
            "{} {} solve: space={space}, iters={num_iter}, rel_res={rel_res:.4e}, "
            "converged={converged}, warm_start={warm_start}, effective_damping={effective_damping:.6e}",
            label,
            "direct" if direct else config.iterative.method,
            **solve_info,
            master=True,
        )
        if not solve_info["converged"]:
            logger.warning("{} did not converge: {}", label, solve_info, master=True)
    return direction, solve_info


def make_sr_jacobian(
    model: Module,
    sample: Tensor,
    prob: Tensor,
    block: ParameterBlock,
    configs: Sequence[SRConfig],
    batch_size: int,
    sample_layout: VectorLayout,
) -> SRJacobian:
    n_samples = sum(sample_layout.counts)
    keep_rows = any(
        c.solver == "direct" and c.resolve_space(n_samples, block.numel) == "parameter" for c in configs
    )
    return LogDerivative(
        model, sample, parameter_names=list(block.param_names), real_wavefunction_only=True
    ).weighted(
        prob,
        batch_size,
        cache_vjp=any(c.solver == "iterative" for c in configs),
        keep_rows=keep_rows,
        sample_layout=sample_layout,
    )


def summarize_block_info(infos: dict[str, SolveInfo], config: SRConfig) -> SolveInfo:
    if len(infos) == 1:
        return next(iter(infos.values()))
    spaces = {info["space"] for info in infos.values()}
    return dict(
        blocks=infos,
        space=next(iter(spaces)) if len(spaces) == 1 else "mixed",
        solver=config.solver,
        converged=all(info["converged"] for info in infos.values()),
        warm_start=all(info["warm_start"] for info in infos.values()),
        breakdown=any(info["breakdown"] for info in infos.values()),
        num_iter=max(info["num_iter"] for info in infos.values()),
        rel_res=max(info["rel_res"] for info in infos.values()),
        preconditioned=any(info["preconditioned"] for info in infos.values()),
        residual_kind="block_max",
    )


@torch.no_grad()
def sr_grad(
    model: DDP | Module,
    eloc: Tensor,
    eloc_mean: Tensor,
    state_prob: Tensor,
    batch_size: int,
    sample_state: Tensor,
    *,
    config: SRConfig | None = None,
    step: int = 0,
    state: SRState | None = None,
) -> SolveInfo:
    """Assign ordinary/block SR gradients; derivative storage uses real_dtype."""
    config = SRConfig() if config is None else config
    config.validate()
    module, prob, rhs, layout = prepare_sr_inputs(model, sample_state, eloc, eloc_mean, state_prob)
    blocks = build_parameter_blocks(module, config.layer_sr, config.layer_groups)
    damping_value = config.damping_at(step)
    state = SRState() if state is None else state
    state.prune(blocks)
    direction = rhs.new_zeros(sum(block.numel for block in blocks))
    infos: dict[str, SolveInfo] = {}
    for block in blocks:
        with make_sr_jacobian(module, sample_state, prob, block, (config,), batch_size, layout) as jacobian:
            value, infos[block.name] = solve_sr_block(
                jacobian,
                rhs,
                config,
                *state.for_block(block.key),
                step,
                label=f"SR {block.name}",
                damping_value=damping_value,
            )
        block.put(direction, value)
    info = summarize_block_info(infos, config)
    assign_flat_grad(module, direction)
    return info
