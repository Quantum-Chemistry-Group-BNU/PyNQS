"""Linear operators and direct/iterative solvers."""

from collections.abc import Callable

import torch
from torch import Tensor

from .cg import CGSolver
from .direct import solve_dense
from .linear_operator import (
    IterativeInfo,
    LinearOperator,
    NormalEquations,
    SolveSpace,
    TensorAction,
    VectorLayout,
)
from .lsmr import LSMRSolver, solve_least_squares

__all__ = [
    "LinearOperator",
    "NormalEquations",
    "VectorLayout",
    "SolveSpace",
    "TensorAction",
    "IterativeInfo",
    "CGSolver",
    "LSMRSolver",
    "solve_dense",
    "solve_linear",
    "solve_least_squares",
]


@torch.no_grad()
def solve_linear(
    operator: LinearOperator | Tensor,
    rhs: Tensor,
    *,
    solver: str | Callable = "cg",
    x0: Tensor | None = None,
    tol: float = 1e-5,
    max_iter: int = 500,
    preconditioner: Callable | None = None,
    use_fp64: bool = True,
) -> tuple[Tensor, dict]:
    """Solve Ax=b without changing A, an optimizer, or an external cache.

    Matrices are replicated by default. Matrix-free callers provide layouts
    through LinearOperator. Custom solvers receive the same operator contract.
    """
    if isinstance(operator, Tensor):
        dtype = torch.promote_types(operator.dtype, rhs.dtype)
        matrix, rhs = operator.to(dtype), rhs.to(dtype)
        operator = LinearOperator(
            tuple(matrix.shape),
            lambda x: matrix @ x,
            lambda y: matrix.mH @ y,
            lambda: matrix,
        )
    if operator.shape[0] != operator.shape[1]:
        raise ValueError("solve_linear requires a square operator; use solve_least_squares")
    if callable(solver):
        return solver(operator, rhs, x0=x0)
    if solver == "direct":
        if operator.to_dense is None:
            raise ValueError("Direct solving requires an explicit matrix factory")
        target = operator.range.gather(rhs)
        solution, info = solve_dense(
            operator.to_dense,
            target,
            dense_rank=operator.dense_rank,
        )
        return operator.domain.local(solution), info
    if solver != "cg":
        raise ValueError(f"Unknown linear solver: {solver!r}")
    if rhs.ndim != 1:
        raise ValueError("CG expects a vector RHS; direct solving also supports multiple columns")
    solution, info = CGSolver(
        operator.matvec,
        tol,
        max_iter,
        preconditioner,
        use_fp64=use_fp64,
        layout=operator.domain,
    ).solve(rhs, x0)
    return solution, dict(info, residual_kind="linear")
