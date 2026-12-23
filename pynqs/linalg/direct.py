"""Dense linear solves."""

from collections.abc import Callable

import torch
import torch.distributed as dist
from torch import Tensor

from pynqs.distributed import get_rank


@torch.no_grad()
def solve_dense(
    matrix: Tensor | None | Callable[[], Tensor | None],
    rhs: Tensor,
    *,
    damping: float = 0.0,
    dtype: torch.dtype | None = None,
    dense_rank: int | None = 0,
) -> tuple[Tensor, dict]:
    """Solve a dense square system with a replicated RHS and solution.

    Rank zero solves by default. Only dense_rank needs the complete matrix;
    passing None solves independently on every rank.
    A factory runs on every rank. Casting and scalar damping use a private copy
    on the dense owner. PyTorch exceptions propagate without wrapping or retry.
    """
    root = dense_rank
    matrix = matrix() if callable(matrix) else matrix
    solution = None
    info = None
    if root is None or get_rank() == root:
        if matrix is None:
            raise ValueError("The dense owner did not provide a matrix")
        if dtype is not None or damping != 0:
            matrix = matrix.to(dtype=matrix.dtype if dtype is None else dtype, copy=True)
            matrix.diagonal().add_(damping)
        solve_dtype = torch.promote_types(matrix.dtype, rhs.dtype)
        matrix = matrix.to(solve_dtype)
        target = rhs.to(solve_dtype)
        # Broadcast requires matching storage order on all ranks.
        solution = torch.linalg.solve(matrix, target).contiguous()
        if not torch.isfinite(solution).all():
            raise RuntimeError("Direct solver returned non-finite values")
        residual = torch.linalg.vector_norm(matrix @ solution - target)
        norm = torch.linalg.vector_norm(rhs).clamp_min(torch.finfo(rhs.real.dtype).tiny)
        info = dict(
            num_iter=1,
            rel_res=float((residual / norm).item()),
            converged=True,
            breakdown=False,
            warm_start=False,
            preconditioned=False,
            residual_kind="linear",
        )
    if root is not None:
        metadata = [info, None if solution is None else solution.dtype]
        dist.broadcast_object_list(metadata, src=root)
        info, result_dtype = metadata
        if solution is None:
            solution = torch.empty(rhs.shape, dtype=result_dtype, device=rhs.device)
        dist.broadcast(solution, src=root)
    return solution, info
