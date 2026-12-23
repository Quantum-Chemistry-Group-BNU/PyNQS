from __future__ import annotations

import math

import torch
from loguru import logger
from torch import Tensor

MARCH_DEFAULT_MOMENTUM = 0.95
MARCH_DEFAULT_BETA = 0.995
MARCH_DEFAULT_EPS = 1.0e-8
MARCH_DEFAULT_CLIP_EPS = 1.0e8


def validate_march_eps(eps: float, clip_eps: float) -> tuple[float, float]:
    eps = float(eps)
    clip_eps = float(clip_eps)
    if not math.isfinite(eps) or eps < 0:
        raise ValueError(f"march_eps must be finite and non-negative, got {eps}")
    if not math.isfinite(clip_eps) or clip_eps <= 0:
        raise ValueError(f"march_clip_eps must be finite and positive, got {clip_eps}")
    return eps, clip_eps


def select_march_state(
    old_update: Tensor | None,
    variance: Tensor | None,
    *,
    expected_numel: int,
    device: torch.device,
    dtype: torch.dtype,
    history_kind: str,
    log_prefix: str,
) -> tuple[Tensor | None, Tensor]:
    if old_update is not None and old_update.numel() != expected_numel:
        logger.info(
            f"{log_prefix} resets MARCH history because {history_kind} changed "
            f"from {old_update.numel()} to {expected_numel}",
            master=True,
        )
        old_update = None
        variance = None
    if variance is not None and variance.numel() != expected_numel:
        logger.info(
            f"{log_prefix} resets MARCH variance because {history_kind} changed "
            f"from {variance.numel()} to {expected_numel}",
            master=True,
        )
        old_update = None
        variance = None
    if variance is None:
        variance = torch.ones(expected_numel, device=device, dtype=dtype)
    else:
        variance = variance.reshape(-1).to(device=device, dtype=dtype)
    if old_update is not None:
        old_update = old_update.reshape(-1).to(device=device, dtype=dtype)
    return old_update, variance


def march_scale(
    variance: Tensor,
    *,
    eps: float = MARCH_DEFAULT_EPS,
    clip_eps: float = MARCH_DEFAULT_CLIP_EPS,
) -> Tensor:
    eps, clip_eps = validate_march_eps(eps, clip_eps)
    clipped = torch.clamp(variance, min=1.0 / clip_eps, max=clip_eps)
    return torch.rsqrt(clipped + eps)


def march_history_shift(
    old_update: Tensor | None,
    *,
    momentum: float | None,
    expected_numel: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor | None:
    if momentum is None or old_update is None:
        return None
    if old_update.numel() != expected_numel:
        raise ValueError(f"old_update has {old_update.numel()} entries but expected {expected_numel}")
    return old_update.reshape(-1).to(device=device, dtype=dtype) * float(momentum)


def finalize_march_update(
    update: Tensor,
    *,
    old_update: Tensor | None,
    variance: Tensor,
    beta: float,
    clip_eps: float = MARCH_DEFAULT_CLIP_EPS,
) -> tuple[Tensor, Tensor]:
    _, clip_eps = validate_march_eps(MARCH_DEFAULT_EPS, clip_eps)
    previous = (
        torch.zeros_like(update)
        if old_update is None
        else old_update.reshape(-1).to(device=update.device, dtype=update.dtype)
    )
    new_variance = variance.reshape(-1).to(device=update.device, dtype=update.dtype).clone()
    new_variance.mul_(float(beta))
    diff = update.detach() - previous
    new_variance.addcmul_(diff, diff)
    new_variance.clamp_(min=1.0 / clip_eps, max=clip_eps)
    return update.detach().clone(), new_variance.detach().clone()
