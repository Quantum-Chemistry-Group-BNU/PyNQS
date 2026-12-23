"""AdamSR with block-local two-stage fusion and transactional state updates."""

import math
from copy import deepcopy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT

from ..config import SRConfig, IterativeConfig
from .blocks import ParameterBlock, build_parameter_blocks
from .sr import (
    SRState,
    SolveInfo,
    make_sr_jacobian,
    prepare_sr_inputs,
    solve_sr_block,
    summarize_block_info,
)
from .utils_sr import assign_flat_grad


class MomentState(TypedDict):
    exp_avg: Tensor
    exp_avg_sq: Tensor


@dataclass
class PendingStep:
    update_step: int
    moments: dict[Tensor, MomentState]
    solve_states: dict[str, SRState]


class AdamSR(Optimizer):
    r"""Two SR solves with moments of the unclipped vanilla direction.

    Configure ``vanilla=SRConfig(...)`` and ``correction=SRConfig(...)``. For global
    solves, the second stage targets

        min_d ||A d-b||^2 + lambda ||D^{-1}(d-mhat)||^2,
        D = diag((vhat**(1/4) + eps)**(-1)).

    LayerSR uses the corresponding parameter-block diagonal approximation.
    Both stages must use identical layer_sr and layer_groups settings. Each
    block completes both stages while retaining only that block's Jacobian.

    Moments, trace estimates and parameter-space warm starts are proposals until
    step(). Checkpoints contain moments, one update counter and trace metadata;
    initial guesses and pending proposals are runtime-only. Trainable parameter
    layout must remain fixed after construction.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1.0,
        betas: tuple[float, float] = (0.95, 0.995),
        eps: float = 1.0e-8,
        max_norm: float = 1.0,
        norm_decay_steps: float | None = None,
        norm_delay: int = 0,
        *,
        vanilla: SRConfig | None = None,
        correction: SRConfig | None = None,
    ) -> None:
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("AdamSR lr must be non-negative and finite")
        if len(betas) != 2 or any(not math.isfinite(b) or not 0 <= b < 1 for b in betas):
            raise ValueError("AdamSR betas must contain two finite values in [0, 1)")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("AdamSR eps must be positive and finite")
        if not math.isfinite(max_norm) or max_norm <= 0:
            raise ValueError("AdamSR max_norm must be positive and finite")
        if norm_decay_steps is not None and (not math.isfinite(norm_decay_steps) or norm_decay_steps <= 0):
            raise ValueError("AdamSR norm_decay_steps must be positive and finite or None")
        if not isinstance(norm_delay, int) or norm_delay < 0:
            raise ValueError("AdamSR norm_delay must be a non-negative integer")
        if vanilla is not None:
            self.vanilla = deepcopy(vanilla)
        else:
            self.vanilla = SRConfig(
                space="sample",
                solver="iterative",
                damping=1e-3,
                iterative=IterativeConfig(tol=1e-2),
            )
        if correction is not None:
            self.correction = deepcopy(correction)
        else:
            self.correction = SRConfig(
                space="sample",
                solver="iterative",
                damping=0.1,
                damping_mode="relative",
                iterative=IterativeConfig(tol=1e-2),
            )
        self._validate_configs()
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                eps=eps,
                max_norm=max_norm,
                norm_decay_steps=norm_decay_steps,
                norm_delay=norm_delay,
            ),
        )
        self._params: list[Tensor] = [p for p in self.param_groups[0]["params"] if p.requires_grad]
        if not self._params or any(p.is_complex() for p in self._params):
            raise ValueError("AdamSR requires real trainable parameters")
        if any(p.dtype != self._params[0].dtype or p.device != self._params[0].device for p in self._params):
            raise ValueError("AdamSR requires trainable parameters with a common dtype and device")
        self._update_step = 0
        self._solve_states = {"vanilla": SRState(), "correction": SRState()}
        self._pending_step: PendingStep | None = None
        self._model: Module | None = None

    def _validate_configs(self) -> None:
        for config in (self.vanilla, self.correction):
            if not isinstance(config, SRConfig):
                raise TypeError("AdamSR vanilla and correction must be SRConfig instances")
            config.validate()
        if (
            self.vanilla.layer_sr != self.correction.layer_sr
            or self.vanilla.layer_groups != self.correction.layer_groups
        ):
            raise ValueError("AdamSR vanilla and correction must use identical layer_sr and layer_groups")

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if self.param_groups:
            raise ValueError("AdamSR requires one parameter group to preserve the SR direction")
        super().add_param_group(param_group)

    def _propose_block_moments(
        self,
        block: ParameterBlock,
        vanilla_direction: Tensor,
        update_step: int,
    ) -> tuple[Tensor, Tensor, dict[Tensor, MomentState]]:
        group = self.param_groups[0]
        mu, beta = group["betas"]
        pending: dict[Tensor, MomentState] = {}
        mhat_parts, scale_parts = [], []
        pointer = 0
        finite = torch.ones((), dtype=torch.bool, device=vanilla_direction.device)
        for index in block.param_indices:
            param = self._params[index]
            old = self.state.get(param, {})
            g = vanilla_direction[pointer : pointer + param.numel()].reshape_as(param).to(param)
            pointer += param.numel()
            old_m, old_v = old.get("exp_avg"), old.get("exp_avg_sq")
            m = (1 - mu) * g if old_m is None else mu * old_m + (1 - mu) * g
            v = (1 - beta) * g.square() if old_v is None else beta * old_v + (1 - beta) * g.square()
            finite &= torch.isfinite(m).all() & torch.isfinite(v).all()
            mhat_parts.append((m / (1 - mu**update_step)).flatten())
            scale_parts.append(
                ((v / (1 - beta**update_step)).sqrt().sqrt() + group["eps"]).reciprocal().flatten()
            )
            pending[param] = dict(exp_avg=m, exp_avg_sq=v)
        if not finite.item():
            raise RuntimeError("AdamSR moment update is not finite")
        return (
            torch.cat(mhat_parts).to(vanilla_direction),
            torch.cat(scale_parts).to(vanilla_direction),
            pending,
        )

    @torch.no_grad()
    def solve(
        self,
        model: Module,
        sample: Tensor,
        eloc: Tensor,
        eloc_mean: Tensor,
        prob: Tensor,
        batch_size: int,
        store_O_on_cpu: bool = False,
    ) -> dict[str, SolveInfo]:
        """Assign a proposed direction; committed optimizer state stays unchanged."""
        self._pending_step = None
        if store_O_on_cpu:
            raise NotImplementedError("AdamSR does not support store_O_on_cpu=True")
        self._validate_configs()
        module, prob, rhs, layout = prepare_sr_inputs(model, sample, eloc, eloc_mean, prob)
        if module is not self._model:
            model_params = [p for p in module.parameters() if p.requires_grad]
            if len(self._params) != len(model_params) or any(
                p is not q for p, q in zip(self._params, model_params, strict=True)
            ):
                raise ValueError("AdamSR parameters must match the model's trainable parameters in order")
            complex_output = torch.zeros((), dtype=torch.int64, device=sample.device)
            if sample.size(0):
                complex_output.fill_(module(sample[:1]).is_complex())
            dist.all_reduce(complex_output, op=dist.ReduceOp.MAX)
            if complex_output.item():
                raise NotImplementedError("AdamSR requires real wavefunctions")
            self._model = module
        vanilla, correction = self.vanilla, self.correction
        blocks = build_parameter_blocks(module, vanilla.layer_sr, vanilla.layer_groups)
        vanilla_state = self._solve_states["vanilla"].proposal()
        correction_state = self._solve_states["correction"].proposal()
        for state in (vanilla_state, correction_state):
            state.prune(blocks)
        vanilla_damping = vanilla.damping_at(self._update_step)
        correction_damping = correction.damping_at(self._update_step)
        update_step = self._update_step + 1
        moments: dict[Tensor, MomentState] = {}
        direction = rhs.new_zeros(sum(block.numel for block in blocks))
        vanilla_infos, correction_infos = {}, {}
        for block in blocks:
            with make_sr_jacobian(
                module,
                sample,
                prob,
                block,
                (vanilla, correction),
                batch_size,
                layout,
            ) as jacobian:
                g, vanilla_infos[block.name] = solve_sr_block(
                    jacobian,
                    rhs,
                    vanilla,
                    *vanilla_state.for_block(block.key),
                    self._update_step,
                    label=f"AdamSR vanilla {block.name}",
                    damping_value=vanilla_damping,
                )
                mhat, column_scale, block_moments = self._propose_block_moments(block, g, update_step)
                moments.update(block_moments)
                z, correction_infos[block.name] = solve_sr_block(
                    jacobian,
                    rhs,
                    correction,
                    *correction_state.for_block(block.key),
                    self._update_step,
                    column_scale,
                    f"AdamSR correction {block.name}",
                    damping_value=correction_damping,
                    reference=mhat,
                )
                block.put(direction, mhat + column_scale * z)
        result_info = {
            "vanilla": summarize_block_info(vanilla_infos, vanilla),
            "correction": summarize_block_info(correction_infos, correction),
        }
        if not torch.isfinite(direction).all():
            raise RuntimeError("AdamSR corrected direction is not finite")
        assign_flat_grad(module, direction)
        self._pending_step = PendingStep(
            update_step, moments, {"vanilla": vanilla_state, "correction": correction_state}
        )
        return result_info

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> None:
        if closure is not None:
            raise ValueError("AdamSR uses its SR direction, not an optimizer closure")
        pending = self._pending_step
        if pending is None:
            raise RuntimeError("AdamSR.step requires a fresh solve")
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in self._params])).item()
        if not math.isfinite(norm):
            raise RuntimeError("AdamSR update norm is not finite")
        group = self.param_groups[0]
        bound = group["max_norm"]
        if group["norm_decay_steps"] is not None:
            bound /= 1 + max(pending.update_step - group["norm_delay"], 0) / group["norm_decay_steps"]
        step_scale = group["lr"] * min(1.0, bound / norm) if norm > 0 else group["lr"]
        for param in self._params:
            param.add_(param.grad, alpha=-step_scale)
            self.state[param].update(pending.moments[param])
        self._update_step = pending.update_step
        self._solve_states = pending.solve_states
        self._pending_step = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        self._pending_step = None

    def reset_runtime_state(self) -> None:
        self._pending_step = None
        for state in self._solve_states.values():
            state.reset_runtime()

    def state_dict(self) -> dict[str, Any]:
        result = super().state_dict()
        result["sr_state"] = dict(
            update_step=self._update_step,
            trace_states={name: deepcopy(state.trace_states) for name, state in self._solve_states.items()},
        )
        return result

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.reset_runtime_state()
        data = dict(state_dict)
        sr_state = data.pop("sr_state")
        update_step = sr_state["update_step"]
        if not isinstance(update_step, int) or update_step < 0:
            raise ValueError("Invalid AdamSR update_step")
        super().load_state_dict(data)
        self._update_step = update_step
        self._solve_states = {
            name: SRState(trace_states=deepcopy(sr_state["trace_states"][name]))
            for name in ("vanilla", "correction")
        }
