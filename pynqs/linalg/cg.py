"""Conjugate gradient solver."""

import math
from collections.abc import Callable

import torch
from torch import Tensor

from .linear_operator import IterativeInfo, VectorLayout


class CGSolver:
    """CG with explicit vector distribution for inner products.

    VectorLayout(None) describes replicated vectors. A layout with counts
    describes rank-local shards whose dot products must be summed.
    """

    def __init__(
        self,
        matvec: Callable[[Tensor], Tensor],
        tol: float = 1.0e-5,
        max_iter: int = 500,
        preconditioner: Callable[[Tensor], Tensor] | None = None,
        eps: float = 1.0e-30,
        use_fp64: bool = True,
        layout: VectorLayout | None = None,
    ) -> None:
        if tol <= 0 or not math.isfinite(tol):
            raise ValueError(f"tol must be a positive finite value, got {tol}")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be positive, got {max_iter}")
        if eps <= 0 or not math.isfinite(eps):
            raise ValueError(f"eps must be a positive finite value, got {eps}")

        self.matvec = matvec
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.preconditioner = preconditioner
        self.eps = float(eps)
        self.use_fp64 = use_fp64
        self.layout = layout or VectorLayout()

    def dot(self, x: Tensor, y: Tensor) -> Tensor:
        return self.layout.dot(x, y, self.use_fp64)

    def _apply_preconditioner(self, r: Tensor) -> Tensor:
        if self.preconditioner is None:
            return r
        return self.preconditioner(r)

    @torch.no_grad()
    def solve(self, b: Tensor, x0: Tensor | None = None) -> tuple[Tensor, IterativeInfo]:
        if x0 is None:
            x = torch.zeros_like(b)
            warm_start = False
            zero_start = True
            r = b.clone()
        else:
            x = x0.to(b).clone()
            warm_start = True
            zero_start = False
            r = b - self.matvec(x)

        z = self._apply_preconditioner(r)
        p = z.clone()

        rr = self.dot(r, r)
        rz = self.dot(r, z) if self.preconditioner is not None else rr
        b_norm_sq = rr if zero_start else self.dot(b, b)
        info: IterativeInfo = {
            "num_iter": 0,
            "rel_res": 0.0,
            "converged": False,
            "breakdown": False,
            "warm_start": warm_start,
            "preconditioned": self.preconditioner is not None,
        }
        if b_norm_sq <= self.eps:
            info["converged"] = True
            return torch.zeros_like(b), info

        rel_res = torch.sqrt(rr / b_norm_sq)
        if rel_res <= self.tol:
            info.update(rel_res=float(rel_res.item()), converged=True)
            return x, info
        if torch.abs(rz) <= self.eps:
            info.update(rel_res=float(rel_res.item()), breakdown=True)
            return x, info

        converged = False
        breakdown = False
        num_iter = 0

        for k in range(self.max_iter):
            Ap = self.matvec(p)
            pAp = self.dot(p, Ap)  # p^TA > 0
            if torch.abs(pAp) <= self.eps or pAp < 0:
                breakdown = True
                break

            alpha = (rz / pAp).to(dtype=x.dtype)
            # In-place tensor-broadcast updates: one kernel, no temporaries, no host sync.
            x.addcmul_(p, alpha)
            r.addcmul_(Ap, -alpha)

            rr_new = self.dot(r, r)
            rel_res = torch.sqrt(rr_new / b_norm_sq)
            num_iter = k + 1
            if rel_res <= self.tol:
                rr = rr_new
                converged = True
                break

            z_new = self._apply_preconditioner(r)
            rz_new = self.dot(r, z_new) if self.preconditioner is not None else rr_new
            if torch.abs(rz_new) <= self.eps:
                rr = rr_new
                breakdown = True
                break

            beta = (rz_new / rz).to(dtype=p.dtype)
            p.mul_(beta).add_(z_new)
            rr = rr_new
            rz = rz_new

        info.update(
            num_iter=num_iter, rel_res=float(rel_res.item()), converged=converged, breakdown=breakdown
        )
        return x, info
