"""Gradient assignment, derivative layout helpers and dense solver utilities."""

import math
import torch
from loguru import logger
from torch import Tensor
from torch.nn import Module
from torch.nn.parallel import DistributedDataParallel as DDP

from pynqs.distributed import all_to_all_tensor, get_rank, get_world_size
from collections.abc import Iterable
from .derivatives import LogDerivative

__all__ = ["assign_flat_grad", "_l2", "safe_cholesky_solve", "compute_O", "compute_O_local"]


def _l2(x: Tensor) -> Tensor:
    return torch.linalg.vector_norm(x)


def _solve_dtype_for(*tensors: Tensor) -> torch.dtype:
    return torch.complex128 if any(tensor.is_complex() for tensor in tensors) else torch.float64


def _effective_damping_from_diag(damping_lambda: float, damping_mode: str, diag_mean: Tensor) -> float:
    value = float(damping_lambda)
    if damping_mode == "relative":
        value *= max(diag_mean.item(), torch.finfo(diag_mean.dtype).tiny)
    return value


@torch.no_grad()
def make_weighted_minsr_rhs(rhs: Tensor, state_prob: Tensor, dtype: torch.dtype) -> Tensor:
    """Weight a sample-space RHS by the square root of its probabilities."""
    rhs = rhs.reshape(-1)
    prob_sqrt = state_prob.real.reshape(-1).to(device=rhs.device, dtype=dtype).sqrt()
    return rhs.to(device=rhs.device, dtype=dtype) * prob_sqrt


def assign_flat_grad(model: DDP | Module | Iterable[Tensor], dtheta: Tensor) -> None:
    if isinstance(model, (DDP, Module)):
        module = model.module if isinstance(model, DDP) else model
        params = [param for param in module.parameters() if param.requires_grad]
    else:
        params = list(model)
    total_params = sum(param.numel() for param in params)
    if dtheta.numel() != total_params:
        raise ValueError(
            f"Gradient size mismatch: dtheta has {dtheta.numel()} elements, model has {total_params}"
        )

    pointer = 0
    for param in params:
        num_param = param.numel()
        grad_view = dtheta[pointer : pointer + num_param].to(param).reshape(param.shape)
        if param.grad is None:
            param.grad = grad_view.detach().clone()
        else:
            param.grad.copy_(grad_view)
        pointer += num_param


def allocate_O_rank_by_group(
    n_samples: int,
    n_params: int,
    world_size: int,
    device="cuda",
    dtype=torch.float64,
    store_O_on_cpu=False,
):
    params_rank = math.ceil(n_params / world_size)
    n_params_padded = params_rank * world_size
    size_diff = n_params_padded - n_params

    if store_O_on_cpu:
        O_storage = torch.empty((world_size, n_samples, params_rank), device="cpu", dtype=dtype)
    else:
        O_storage = torch.empty((world_size, n_samples, params_rank), device=device, dtype=dtype)

    O_rank_list = [O_storage[r] for r in range(world_size)]
    return O_storage, O_rank_list, size_diff, params_rank


def compute_O_rank_grouped(
    model,
    sample_state,
    batchsize=-1,
    dtype=torch.float64,
    device="cuda",
    store_O_on_cpu=False,
    log_derivative: bool = True,
):
    engine = LogDerivative(
        model, sample_state, dtype, allow_complex_parameters=True, log_derivative=log_derivative
    )
    world = get_world_size()
    storage, groups, padding, width = allocate_O_rank_by_group(
        len(sample_state),
        engine.num_params,
        world,
        device=sample_state.device,
        dtype=dtype,
        store_O_on_cpu=store_O_on_cpu,
    )
    batchsize = max(1, len(sample_state) if batchsize <= 0 else batchsize)
    for start, rows in engine.iter_rows(batchsize):
        for rank, group in enumerate(groups):
            begin, end = rank * width, min((rank + 1) * width, engine.num_params)
            if end > begin:
                group[start : start + len(rows), : end - begin].copy_(rows[:, begin:end])
    for rank, group in enumerate(groups):
        valid = max(0, min(width, engine.num_params - rank * width))
        group[:, valid:] = 0
    return groups, padding


@torch.no_grad()
def compute_O(model, sample_state, batchsize, dtype, device, store_O_on_cpu, log_derivative: bool = True):
    groups, _ = compute_O_rank_grouped(
        model, sample_state, batchsize, dtype, sample_state.device, store_O_on_cpu, log_derivative
    )
    matrix = all_to_all_tensor(groups, get_world_size(), return_storage=True)
    size = sum(p.numel() for p in model.parameters() if p.requires_grad)
    width = (size + get_world_size() - 1) // get_world_size()
    valid = max(0, min(width, size - get_rank() * width))
    return matrix[:, :valid]


@torch.no_grad()
def compute_O_local(
    model, sample_state, batchsize, dtype, device, store_O_on_cpu, log_derivative: bool = True
):
    engine = LogDerivative(
        model, sample_state, dtype, allow_complex_parameters=True, log_derivative=log_derivative
    )
    batchsize = max(1, len(sample_state) if batchsize <= 0 else batchsize)
    return engine.rows(batchsize, store_O_on_cpu)


@torch.no_grad
def safe_cholesky_solve(
    A: Tensor,
    rhs: Tensor,
    damping_lambda: float,
    *,
    return_damping: bool = False,
) -> Tensor | tuple[Tensor, float]:
    n_dim = A.shape[0]
    reg = float(damping_lambda)
    if not math.isfinite(reg) or reg < 0:
        raise ValueError("damping_lambda must be non-negative and finite")
    last_error: RuntimeError | None = None

    # Relative shifts may legitimately exceed 2. Bound attempts, not the
    # dimensional value of the shift, and always attempt the requested value.
    for _ in range(8):
        try:
            A_reg = A + reg * torch.eye(n_dim, device=A.device, dtype=A.dtype)
            solution = torch.linalg.solve(A_reg, rhs)
            return (solution, reg) if return_damping else solution
        except RuntimeError as exc:
            error_msg = str(exc).lower()
            if any(key in error_msg for key in ("cholesky", "solve", "singular", "invert")):
                next_reg = reg * 10.0 if reg > 0 else torch.finfo(A.real.dtype).eps
                logger.info(
                    f"WARNING: linalg.solve failed, increasing lambda from {reg:.1e} to {next_reg:.1e}"
                )
                last_error = exc
                reg = next_reg
                continue
            raise exc

    if last_error is not None:
        raise RuntimeError(
            f"Failed to solve linear system after increasing lambda from {damping_lambda:.1e}"
        ) from last_error
    raise RuntimeError("Failed to solve linear system with the provided damping lambda")
