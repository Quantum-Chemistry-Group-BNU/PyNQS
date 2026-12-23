from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Literal

import torch
from loguru import logger
from torch import Tensor

from .muon import muon_update

DenomNorm = Literal["nuclear", "fro"]


def _iter_named_parameters(
    model_or_params: torch.nn.Module | Iterable[Tensor],
) -> Iterator[tuple[str, Tensor]]:
    if isinstance(model_or_params, torch.nn.Module):
        yield from model_or_params.named_parameters()
        return

    for idx, param in enumerate(model_or_params):
        if not isinstance(param, torch.Tensor):
            raise TypeError(
                "ProdigyMuon expects a torch.nn.Module or an iterable of Tensor parameters; "
                f"got item {idx} with type {type(param).__name__}"
            )
        yield str(idx), param


def _is_rank0() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def _format_prodigy_muon_log_lines(*, step: int, log_items: list[tuple[str, str]]) -> list[str]:
    labels = {
        "muon": "ProdigyMuon",
        "prodigy_adam": "ProdigyAdam",
    }
    return [f"{labels.get(name, name)} step={step}: {item}" for name, item in log_items]


def _format_prodigy_muon_init_log_line(param_groups: list[dict[str, Any]]) -> str:
    stats = {
        "muon": {"tensors": 0, "params": 0},
        "prodigy_adam": {"tensors": 0, "params": 0},
    }
    for group in param_groups:
        name = group["name"]
        group_stats = stats.setdefault(name, {"tensors": 0, "params": 0})
        params = [p for p in group["params"] if p.requires_grad]
        group_stats["tensors"] += len(params)
        group_stats["params"] += sum(p.numel() for p in params)

    total_params = sum(item["params"] for item in stats.values())
    return (
        "ProdigyMuon init: "
        f"muon tensors={stats['muon']['tensors']}, params={stats['muon']['params']}; "
        f"ProdigyAdam tensors={stats['prodigy_adam']['tensors']}, "
        f"params={stats['prodigy_adam']['params']}; "
        f"total params={total_params}"
    )


def _matrix_denom(matrix: Tensor, denom_norm: DenomNorm) -> Tensor:
    matrix_2d = matrix.reshape(matrix.shape[0], -1) if matrix.ndim > 2 else matrix
    if denom_norm == "nuclear":
        return torch.linalg.matrix_norm(matrix_2d, ord="nuc")
    if denom_norm == "fro":
        return torch.linalg.matrix_norm(matrix_2d, ord="fro")
    raise ValueError(f"denom_norm must be 'nuclear' or 'fro', got {denom_norm!r}")


def _muon_scale(tensor: Tensor) -> float:
    matrix = tensor.reshape(tensor.shape[0], -1) if tensor.ndim > 2 else tensor
    return max(1.0, matrix.size(-2) / matrix.size(-1)) ** 0.5


def build_prodigy_muon_param_groups(
    model_or_params: torch.nn.Module | Iterable[Tensor],
    *,
    lr: float = 1.0e-3,
    momentum: float = 0.95,
    weight_decay: float = 0.0,
    aux_lr: float = 1.0,
    aux_betas: tuple[float, float] = (0.9, 0.999),
    aux_eps: float = 1.0e-8,
    aux_weight_decay: float = 0.0,
    use_muon: Callable[[str, Tensor], bool] | None = None,
) -> list[dict[str, Any]]:
    """Split trainable parameters into Prodigy-Muon and Prodigy-Adam groups."""
    muon_params: list[Tensor] = []
    aux_params: list[Tensor] = []

    for name, param in _iter_named_parameters(model_or_params):
        if not param.requires_grad:
            continue
        use_muon_param = (
            param.ndim == 2 and not torch.is_complex(param) if use_muon is None else use_muon(name, param)
        )
        if use_muon_param:
            muon_params.append(param)
        else:
            aux_params.append(param)

    if len(muon_params) == 0:
        raise ValueError("ProdigyMuon selected, but no real 2-D trainable parameters were found for Muon.")

    param_groups: list[dict[str, Any]] = [
        dict(
            params=sorted(muon_params, key=lambda x: x.size(), reverse=True),
            name="muon",
            use_muon=True,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    ]
    if aux_params:
        param_groups.append(
            dict(
                params=aux_params,
                name="prodigy_adam",
                use_muon=False,
                lr=aux_lr,
                betas=aux_betas,
                eps=aux_eps,
                weight_decay=aux_weight_decay,
            )
        )

    return param_groups


class ProdigyMuon(torch.optim.Optimizer):
    """
    Prodigy step-size adaptation for original Muon plus Prodigy-Adam auxiliary parameters.

    Real 2-D trainable parameters are updated by the current PyNQS/KellerJordan Muon rule with a
    Muon-specific Prodigy distance estimate. Remaining trainable parameters are updated by a separate
    Prodigy Adam-version distance estimate.
    """

    def __init__(
        self,
        model_or_params: torch.nn.Module | Iterable[Tensor],
        *,
        lr: float = 1.0,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        aux_lr: float = 1.0,
        aux_betas: tuple[float, float] = (0.9, 0.999),
        aux_eps: float = 1.0e-8,
        aux_weight_decay: float = 0.0,
        denom_norm: DenomNorm = "nuclear",
        d0: float = 1.0e-6,
        d_coef: float = 1.0,
        growth_rate: float = float("inf"),
        muon_beta3: float | None = None,
        aux_beta3: float | None = None,
        aux_decouple: bool = True,
        aux_use_bias_correction: bool = False,
        safeguard_warmup: bool = False,
        log_d: bool = True,
        use_muon: Callable[[str, Tensor], bool] | None = None,
    ):
        if denom_norm not in ("nuclear", "fro"):
            raise ValueError(f"denom_norm must be 'nuclear' or 'fro', got {denom_norm!r}")
        if d0 <= 0:
            raise ValueError(f"d0 must be positive, got {d0}")
        if lr <= 0:
            raise ValueError(f"lr must be positive, got {lr}")
        if aux_lr <= 0:
            raise ValueError(f"aux_lr must be positive, got {aux_lr}")
        if not 0 <= momentum < 1:
            raise ValueError(f"momentum must satisfy 0 <= momentum < 1, got {momentum}")
        if not 0 <= aux_betas[0] < 1:
            raise ValueError(f"aux_betas[0] must satisfy 0 <= beta < 1, got {aux_betas[0]}")
        if not 0 <= aux_betas[1] < 1:
            raise ValueError(f"aux_betas[1] must satisfy 0 <= beta < 1, got {aux_betas[1]}")
        if aux_eps <= 0:
            raise ValueError(f"aux_eps must be positive, got {aux_eps}")

        param_groups = build_prodigy_muon_param_groups(
            model_or_params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            aux_lr=aux_lr,
            aux_betas=aux_betas,
            aux_eps=aux_eps,
            aux_weight_decay=aux_weight_decay,
            use_muon=use_muon,
        )

        for group in param_groups:
            group.update(
                d=d0,
                d0=d0,
                d_max=d0,
                d_hat=d0,
                d_numerator=0.0,
                d_denom=0.0,
                eta=d0 * group["lr"],
                d_coef=d_coef,
                k=0,
                growth_rate=growth_rate,
                safeguard_warmup=safeguard_warmup,
            )
            if group["use_muon"]:
                group["beta3"] = muon_beta3
                group["denom_norm"] = denom_norm
            else:
                group["beta3"] = aux_beta3
                group["decouple"] = aux_decouple
                group["use_bias_correction"] = aux_use_bias_correction

        self.d0 = d0
        self.log_d = log_d
        super().__init__(param_groups, {})
        if self.log_d and _is_rank0():
            logger.info(_format_prodigy_muon_init_log_line(self.param_groups))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        log_items: list[tuple[str, str]] = []
        for group in self.param_groups:
            if group["use_muon"]:
                self._step_muon_group(group)
            else:
                self._step_prodigy_adam_group(group)
            log_items.append(
                (
                    group["name"],
                    f"d={group['d']:.6E}, eta_k={group['eta']:.6E}, "
                    f"d_hat={group['d_hat']:.6E}, denom={group['d_denom']:.6E}",
                )
            )

        if self.log_d and _is_rank0():
            step = max(group["k"] for group in self.param_groups) if self.param_groups else 0
            for line in _format_prodigy_muon_log_lines(step=step, log_items=log_items):
                logger.info(line)

        return loss

    def _update_group_d(
        self, group: dict[str, Any], delta_numerator: float, d_denom: float, beta3: float
    ) -> None:
        d = group["d"]
        d_numerator = group["d_numerator"] * beta3
        d_hat = d
        global_d_numerator = d_numerator + delta_numerator
        global_d_denom = d_denom

        if group["lr"] > 0.0 and d_denom > 0.0:
            d_hat = group["d_coef"] * global_d_numerator / global_d_denom
            if d == group["d0"]:
                d = max(d, d_hat)
            d_max = max(group["d_max"], d_hat)
            d = min(d_max, d * group["growth_rate"])
        else:
            d_max = group["d_max"]

        group["d_numerator"] = global_d_numerator
        group["d_denom"] = global_d_denom
        group["d_hat"] = d_hat
        group["d"] = d
        group["d_max"] = d_max

    def _step_muon_group(self, group: dict[str, Any]) -> None:
        d = group["d"]
        d0 = group["d0"]
        lr = group["lr"]
        dlr = d * lr
        beta3 = group["beta3"] if group["beta3"] is not None else math.sqrt(0.999)
        delta_numerator = 0.0
        d_denom = 0.0

        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad.detach()
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["momentum_buffer"] = torch.zeros_like(p)
                state["s"] = torch.zeros_like(p)
                state["p0"] = p.detach().clone()

            if lr > 0.0:
                alpha = (d / d0) * (d if group["safeguard_warmup"] else dlr)
                delta_numerator += alpha * torch.sum(grad * (state["p0"] - p.detach())).item()
                state["s"].mul_(beta3).add_(grad, alpha=alpha)
                d_denom += (_muon_scale(p) * _matrix_denom(state["s"], group["denom_norm"])).item()

        self._update_group_d(group, delta_numerator, d_denom, beta3)

        d = group["d"]
        dlr = d * lr
        group["eta"] = dlr
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            state["step"] += 1
            update = muon_update(p.grad, state["momentum_buffer"], beta=group["momentum"])
            decay = group["weight_decay"]
            if decay != 0:
                p.mul_(1 - dlr * decay)
            p.add_(update.reshape(p.shape), alpha=-dlr)

        group["k"] += 1

    def _step_prodigy_adam_group(self, group: dict[str, Any]) -> None:
        beta1, beta2 = group["betas"]
        beta3 = group["beta3"] if group["beta3"] is not None else math.sqrt(beta2)
        d = group["d"]
        d0 = group["d0"]
        lr = group["lr"]
        k = group["k"]
        if group["use_bias_correction"]:
            bias_correction = ((1 - beta2 ** (k + 1)) ** 0.5) / (1 - beta1 ** (k + 1))
        else:
            bias_correction = 1.0
        dlr = d * lr * bias_correction
        delta_numerator = 0.0
        d_denom = 0.0

        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad.detach()
            if group["weight_decay"] != 0 and not group["decouple"]:
                grad = grad.add(p.detach(), alpha=group["weight_decay"])

            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["s"] = torch.zeros_like(p)
                state["p0"] = p.detach().clone()
                if beta1 > 0:
                    state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)

            if lr > 0.0:
                alpha = (d / d0) * (d if group["safeguard_warmup"] else dlr)
                delta_numerator += alpha * torch.sum(grad * (state["p0"] - p.detach())).item()
                if beta1 > 0:
                    state["exp_avg"].mul_(beta1).add_(grad, alpha=d * (1 - beta1))
                state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=d * d * (1 - beta2))
                state["s"].mul_(beta3).add_(grad, alpha=alpha)
                d_denom += state["s"].abs().sum().item()

        self._update_group_d(group, delta_numerator, d_denom, beta3)

        d = group["d"]
        dlr = d * lr * bias_correction
        group["eta"] = dlr
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            state["step"] += 1
            denom = state["exp_avg_sq"].sqrt().add_(d * group["eps"])
            if group["weight_decay"] != 0 and group["decouple"]:
                p.add_(p, alpha=-group["weight_decay"] * dlr)
            if beta1 > 0:
                p.addcdiv_(state["exp_avg"], denom, value=-dlr)
            else:
                p.addcdiv_(p.grad, denom, value=-dlr * d)

        group["k"] += 1


__all__ = ["ProdigyMuon", "build_prodigy_muon_param_groups"]
