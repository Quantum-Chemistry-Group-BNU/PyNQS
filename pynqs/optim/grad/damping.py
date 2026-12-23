"""Trace estimation (Hutchinson or exact) and relative damping."""

import math
from typing import Literal, TypeAlias, TypedDict, cast

import torch
import torch.distributed as dist
from loguru import logger
from torch import Tensor

from pynqs.distributed import get_rank, get_world_size
from ..config import SRConfig, TraceConfig
from .derivatives import LogDerivative, _MatrixFreeWeightedDerivative, SRJacobian

TraceSignature: TypeAlias = tuple[str, int, int, int, int, int]


class TraceState(TypedDict, total=False):
    trace_scale: float | None
    probe_refreshes: int
    trace_signature: TraceSignature


class DampingInfo(TypedDict):
    trace_scale: float
    effective_damping: float
    cached: bool
    estimator: Literal["hutchinson", "exact"]


def _update_relative_damping_estimate(trace_scale: float | None, mean_diag: float) -> float:
    if trace_scale is None:
        return float(mean_diag)
    return math.sqrt(float(trace_scale) * float(mean_diag))


@torch.no_grad()
def hutchinson_trace(
    engine: LogDerivative,
    prob: Tensor,
    mean_grad: Tensor,
    batch_size: int,
    num_probes: int = 8,
    probe_batch_size: int = 4,
    probe_seed: int = 0,
    parameter_metric: Tensor | None = None,
    jacobian: SRJacobian | None = None,
) -> tuple[Tensor, int]:
    """Trace from batched adjoint products, without duplicating derivatives."""
    if parameter_metric is not None:
        parameter_metric = parameter_metric.reshape(-1).to(mean_grad)
        if parameter_metric.numel() != engine.num_params:
            raise ValueError(
                f"parameter_metric has {parameter_metric.numel()} entries, expected {engine.num_params}"
            )
    if jacobian is not None:
        counts = jacobian.counts
    else:
        local_count = torch.tensor(prob.numel(), device=prob.device, dtype=torch.int64)
        gathered = [torch.empty_like(local_count) for _ in range(get_world_size())]
        dist.all_gather(gathered, local_count)
        counts = tuple(int(count.item()) for count in gathered)
    n_global = sum(counts)
    if n_global == 0:
        raise ValueError("Hutchinson trace requires at least one global sample")
    offset = sum(counts[: get_rank()])
    generator = torch.Generator(device="cpu").manual_seed(probe_seed)
    signs = torch.randint(0, 2, (num_probes, n_global), generator=generator).to(prob)
    signs.mul_(2).sub_(1)
    if jacobian is not None:
        adjoint = jacobian.rmatmat
    else:
        adjoint = _MatrixFreeWeightedDerivative(engine, prob, batch_size, mean_grad).vjp_batch
    norms = []
    for start in range(0, num_probes, probe_batch_size):
        probes = signs[start : start + probe_batch_size, offset : offset + len(prob)].T
        # The adjoint result belongs to this call, so reuse its FP64 storage
        # for ||A.T z||^2 instead of allocating another P-by-probe matrix.
        values = adjoint(probes).double()
        values.square_()
        if parameter_metric is not None:
            values.mul_(parameter_metric[:, None])
        norms.append(values.sum(0))
    return torch.cat(norms).mean(), n_global


def _exact_trace(
    engine: LogDerivative,
    prob: Tensor,
    mean_grad: Tensor,
    batch_size: int,
    metric: Tensor | None,
    jacobian: SRJacobian | None,
) -> tuple[Tensor, int]:
    trace = torch.zeros((), device=prob.device, dtype=torch.float64)
    cached = None if jacobian is None else jacobian.cached_matrix()
    if cached is not None:
        matrix, part = cached
        if metric is not None and part is not None:
            metric = metric[part]
        for rows in matrix.split(batch_size):
            values = rows.square()
            if metric is not None:
                values.mul_(metric)
            trace.add_(values.sum(dtype=torch.float64))
    else:
        for start, rows in engine.iter_rows(batch_size):
            values = rows.sub_(mean_grad).square_()
            if metric is not None:
                values.mul_(metric)
            trace.add_((prob[start : start + len(rows)] * values.sum(1)).sum(dtype=torch.float64))
    dist.all_reduce(trace, op=dist.ReduceOp.SUM)
    if jacobian is not None:
        return trace, jacobian.n_samples
    count = torch.tensor(len(prob), device=prob.device, dtype=torch.int64)
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    return trace, int(count.item())


def _trace_damping(
    engine: LogDerivative,
    prob: Tensor,
    mean_grad: Tensor,
    batch_size: int,
    coefficient: float,
    mode: Literal["absolute", "relative"],
    options: TraceConfig,
    step: int | None,
    state: TraceState | None,
    metric: Tensor | None = None,
    jacobian: SRJacobian | None = None,
) -> tuple[float, DampingInfo]:
    """Numerical policy only: update an explicit trace proposal, return diagnostics."""
    previous = None if state is None else state.get("trace_scale")
    cached = (
        mode == "relative"
        and options.update_interval > 1
        and previous is not None
        and step is not None
        and step % options.update_interval != 0
    )
    if cached:
        scale = max(cast(float, previous), torch.finfo(engine.dtype).tiny)
    else:
        if options.estimator == "hutchinson":
            update = int(state.get("probe_refreshes", 0)) if state is not None else int(step or 0)
            trace, count = hutchinson_trace(
                engine,
                prob,
                mean_grad,
                batch_size,
                options.num_probes,
                options.probe_batch_size,
                (options.seed + update) % (2**63),
                metric,
                jacobian,
            )
            if state is not None:
                state["probe_refreshes"] = update + 1
        else:
            trace, count = _exact_trace(engine, prob, mean_grad, batch_size, metric, jacobian)
        if not torch.isfinite(trace):
            raise RuntimeError("SR trace is not finite; check wavefunction values and gradients")
        scale = max(float(trace.item()) / max(count, 1), torch.finfo(engine.dtype).tiny)
        if mode == "relative" and state is not None:
            if options.update_interval > 1:
                scale = _update_relative_damping_estimate(previous, scale)
            state["trace_scale"] = scale
    shift = float(coefficient) * scale if mode == "relative" else float(coefficient)
    return shift, dict(trace_scale=scale, effective_damping=shift, cached=cached, estimator=options.estimator)


def _log_damping(prefix: str, info: DampingInfo) -> None:
    if get_rank() == 0:
        logger.info(
            "{} trace scale: estimator={}, trace_scale={:.6e}, cached={}, effective_damping={:.6e}",
            prefix,
            info["estimator"],
            info["trace_scale"],
            info["cached"],
            info["effective_damping"],
            master=True,
        )


@torch.no_grad()
def compute_trace_damping(
    *,
    engine: LogDerivative,
    prob: Tensor,
    mean_grad: Tensor,
    batch_size: int,
    damping_lambda: float,
    damping_mode: Literal["absolute", "relative"],
    log_prefix: str,
    step: int | None = None,
    relative_damping_update_interval: int = 1,
    relative_damping_state: TraceState | None = None,
    diag_estimator: Literal["exact", "hutchinson"] = "exact",
    num_probes: int = 8,
    probe_batch_size: int = 4,
    probe_seed: int = 0,
    parameter_metric: Tensor | None = None,
    jacobian: SRJacobian | None = None,
) -> float:
    """Compute damping for Two-Step callers with flat trace settings."""
    options = TraceConfig(
        estimator=diag_estimator,
        update_interval=relative_damping_update_interval,
        num_probes=num_probes,
        probe_batch_size=probe_batch_size,
        seed=probe_seed,
    )
    shift, info = _trace_damping(
        engine,
        prob,
        mean_grad,
        batch_size,
        damping_lambda,
        damping_mode,
        options,
        step,
        relative_damping_state,
        parameter_metric,
        jacobian,
    )
    _log_damping(log_prefix, info)
    return shift


def effective_damping(
    jacobian: SRJacobian,
    config: SRConfig,
    state: TraceState,
    step: int,
    scale: Tensor | None = None,
    kernel: Tensor | None = None,
    *,
    damping_value: float,
) -> float:
    """Resolve a coefficient to an actual shift; state is owned by the caller."""
    coefficient = damping_value
    if config.damping_mode == "absolute" or kernel is not None:
        state.clear()
    if config.damping_mode == "absolute":
        return coefficient
    if kernel is not None:
        shift = torch.tensor(coefficient, device=jacobian.device, dtype=torch.float64)
        if get_rank() == 0:
            mean = kernel.diagonal().real.sum().item() / jacobian.n_samples
            shift *= max(mean, torch.finfo(kernel.real.dtype).tiny)
        dist.broadcast(shift, src=0)
        return float(shift.item())
    trace = config.trace
    profile = (
        trace.estimator,
        trace.update_interval,
        trace.num_probes,
        trace.probe_batch_size,
        trace.seed,
        trace.batch_size,
    )
    if state.get("trace_signature", profile) != profile:
        state.pop("trace_scale", None)
        state.pop("probe_refreshes", None)
    state["trace_signature"] = profile
    shift, info = _trace_damping(
        jacobian.engine,
        jacobian.prob,
        jacobian.mean_grad,
        min(jacobian.batch_size, trace.batch_size) if trace.estimator == "exact" else jacobian.batch_size,
        coefficient,
        "relative",
        trace,
        step,
        state,
        None if scale is None else scale.square(),
        jacobian,
    )
    _log_damping("SR", info)
    return shift
