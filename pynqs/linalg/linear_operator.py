"""Small matrix-free operators and explicit vector distribution contracts."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, TypeAlias, TypedDict

import torch
import torch.distributed as dist
from torch import Tensor

from pynqs.distributed import all_gather_tensor, get_rank

TensorAction: TypeAlias = Callable[[Tensor], Tensor]
SolveSpace: TypeAlias = Literal["sample", "parameter"]


class IterativeInfo(TypedDict):
    num_iter: int
    rel_res: float
    converged: bool
    breakdown: bool
    warm_start: bool
    preconditioned: bool


@dataclass(frozen=True)
class VectorLayout:
    """None means replicated; counts describe disjoint rank-local slices."""

    counts: tuple[int, ...] | None = None

    @classmethod
    def from_local_size(cls, size: int, device: torch.device) -> "VectorLayout":
        shards = all_gather_tensor(torch.tensor([size], device=device), device)
        return cls(tuple(int(shard.item()) for shard in shards))

    def dot(self, x: Tensor, y: Tensor, use_fp64: bool = True) -> Tensor:
        if use_fp64:
            dtype = torch.complex128 if x.is_complex() or y.is_complex() else torch.float64
            same = x is y
            x = x.to(dtype)
            y = x if same else y.to(dtype)
        # Avoid materializing a vector-sized product in CG and LSMR norms.
        paired = x.ndim == 1 and x.shape == y.shape and x.dtype == y.dtype
        if paired and x.dtype in (torch.float32, torch.float64):
            value = torch.dot(x, y)
        elif paired and x.dtype in (torch.complex64, torch.complex128):
            value = torch.vdot(x, y).real
        else:
            value = (x.conj() * y).sum().real
        if self.counts is not None and dist.is_initialized():
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        return value

    def gather(self, vector: Tensor) -> Tensor:
        return vector if self.counts is None else torch.cat(all_gather_tensor(vector, vector.device))

    def local(self, vector: Tensor) -> Tensor:
        if self.counts is None:
            return vector
        rank = get_rank()
        start = sum(self.counts[:rank])
        return vector[start : start + self.counts[rank]].contiguous()


@dataclass
class LinearOperator:
    """An operator knows its actions and layouts, never the optimization algorithm.

    shape is global. A dense factory runs collectively; dense_rank identifies
    the rank holding its complete matrix, or None for a replicated matrix.
    A factory may return None on ranks that do not own the complete matrix.
    """

    shape: tuple[int, int]
    matvec: TensorAction
    rmatvec: TensorAction | None = None
    to_dense: Callable[[], Tensor | None] | None = None
    domain: VectorLayout = field(default_factory=VectorLayout)
    range: VectorLayout = field(default_factory=VectorLayout)
    dense_rank: int | None = None

    def __matmul__(self, vector: Tensor) -> Tensor:
        return self.matvec(vector)

    def adjoint(self, vector: Tensor) -> Tensor:
        if self.rmatvec is None:
            raise NotImplementedError("This operator does not provide an adjoint")
        return self.rmatvec(vector)

    def scaled_columns(self, scale: Tensor) -> "LinearOperator":
        def multiply(vector: Tensor, conjugate: bool = False) -> Tensor:
            factor = scale.conj() if conjugate else scale
            return factor.reshape(-1, *([1] * (vector.ndim - 1))) * vector

        return LinearOperator(
            self.shape,
            lambda x: self.matvec(multiply(x)),
            lambda y: multiply(self.adjoint(y), conjugate=True),
            domain=self.domain,
            range=self.range,
        )


class NormalEquations:
    """Primal/dual regularized least squares, including diagonal primal shifts.

    forward/transpose represent B/B*. The returned parameter variable is z;
    an outer coordinate transform belongs to the calling algorithm.

    Parameter Space: (O^TO + lambda I) z = O^T b

    Sample Space: (OO^T + lambda I) u = b, z = O^T u

    O: (N_s, N_p), b: (N_s)
    """

    def __init__(
        self,
        jvp: TensorAction,
        vjp: TensorAction,
        rhs: Tensor,
        damping: float | Tensor,
        space: SolveSpace = "sample",
    ) -> None:
        if space not in ("sample", "parameter"):
            raise ValueError("space must be 'sample' or 'parameter'")
        if space == "sample" and isinstance(damping, Tensor) and damping.numel() != 1:
            raise ValueError("A diagonal parameter regularizer requires parameter space")
        self.forward = jvp
        self.transpose = vjp
        self.damping = damping
        self.space = space
        self.rhs_sample = rhs
        self._rhs: Tensor | None = None

    def build_rhs(self) -> Tensor:
        """Collectively form the normal-equation RHS once and cache it."""
        if self.space == "sample":
            return self.rhs_sample
        if self._rhs is None:
            self._rhs = self.transpose(self.rhs_sample)
        return self._rhs

    def _product(self, vector: Tensor, forward: TensorAction, transpose: TensorAction) -> Tensor:
        if self.space == "sample":
            return forward(transpose(vector))
        return transpose(forward(vector))

    def matvec(self, vector: Tensor) -> Tensor:
        """Return an independent product, including when a caller retains several columns."""
        value = self._product(vector, self.forward, self.transpose)
        if isinstance(self.damping, Tensor):
            return torch.addcmul(value, self.damping, vector)
        return torch.add(value, vector, alpha=self.damping)

    def iteration_matvec(self, jvp: TensorAction, vjp: TensorAction) -> TensorAction:
        """Bind disposable derivative outputs for CG. The next action may overwrite the result.

        Both actions must return writable storage disjoint from their inputs and the CG vector.
        RHS construction, preconditioner columns and final directions use the owning actions.
        """

        def apply(vector: Tensor) -> Tensor:
            value = self._product(vector, jvp, vjp)
            if isinstance(self.damping, Tensor):
                return value.addcmul_(self.damping, vector)
            return value.add_(vector, alpha=self.damping)

        return apply

    def to_parameters(self, solution: Tensor) -> Tensor:
        return self.transpose(solution) if self.space == "sample" else solution
