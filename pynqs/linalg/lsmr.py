"""Matrix-free LSMR and its least-squares entry point."""

import math
from collections.abc import Callable

import torch
from torch import Tensor

from pynqs.distributed import get_world_size

from .linear_operator import IterativeInfo, LinearOperator, VectorLayout


def _sym_ortho(a: float, b: float) -> tuple[float, float, float]:
    """Stable Givens rotation (Choi / SciPy's sym_ortho).

    Returns c, s, r with c^2 + s^2 = 1 and [c s; -s c] [a; b] = [r; 0].
    """
    if b == 0.0:
        return (math.copysign(1.0, a) if a != 0.0 else 0.0), 0.0, abs(a)
    if a == 0.0:
        return 0.0, (math.copysign(1.0, b) if b != 0.0 else 0.0), abs(b)
    if abs(b) > abs(a):
        tau = a / b
        s = math.copysign(1.0, b) / math.sqrt(1.0 + tau * tau)
        c = s * tau
        r = b / s
    else:
        tau = b / a
        c = math.copysign(1.0, a) / math.sqrt(1.0 + tau * tau)
        s = c * tau
        r = a / c
    return c, s, r


class LSMRSolver:
    """Matrix-free LSMR for the damped least-squares problem

        min ||B x - b||^2 + damp^2 ||x||^2,

    whose normal equations are (B^T B + damp^2 I) x = B^T b.  For a caller
    that works with (B^T B + lambda I), pass damp = sqrt(lambda).

    The unknown x and the Krylov vectors v/h/hbar/x live in parameter space
    and are replicated on every rank.  b, u and the residual live in sample
    space and are sharded; their inner products are all-reduced.

    ``matvec`` maps a parameter vector to a sample vector (B v), ``rmatvec``
    maps a sample vector to a parameter vector (B^T u).  No normal-equation
    matrix is formed.

    Stopping uses SciPy-style compatible-system and least-squares tests.
    They use running scalar estimates ``||r_k||`` and ``||B||`` rather than
    new matvecs:

        test1 = ||r_k|| / ||b||                        (compatible-system test)
        test2 = ||B^T r_k|| / (||B|| * ||r_k||)        (least-squares test)
        rtol  = tol + tol * ||B|| * ||x_k|| / ||b||

    and the solve stops once ``test2 <= tol`` or ``test1 <= rtol``, with ``tol``
    standing in for both of SciPy's tolerances (``atol`` and ``btol``).  So
    ``tol`` is neither SciPy's ``atol`` alone nor ``atol * btol``: it also
    drives the residual test, and a solve may stop on ``test1`` while ``test2``
    is still above ``tol`` -- in that case the reported ``rel_res`` exceeds
    ``tol`` and ``converged`` is the authoritative flag.

    For an undamped warm start, ``||b||`` is the original RHS norm. A damped
    warm start solves an augmented correction problem: its RHS and iterate
    norms refer to that problem, and the iterate is the correction delta.
    ``rel_res`` reports ``test2`` for the supplied problem, not a reduction
    ratio from ``x0`` or a direction-error bound.
    """

    def __init__(
        self,
        matvec: Callable[[Tensor], Tensor],
        rmatvec: Callable[[Tensor], Tensor],
        damp: float = 0.0,
        tol: float = 1.0e-5,
        max_iter: int = 500,
        conlim: float = 1.0e12,
        eps: float = 1.0e-30,
        use_fp64: bool = True,
        domain_layout: VectorLayout | None = None,
        range_layout: VectorLayout | None = None,
    ) -> None:
        if tol <= 0 or not math.isfinite(tol):
            raise ValueError(f"tol must be a positive finite value, got {tol}")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be positive, got {max_iter}")
        if damp < 0 or not math.isfinite(damp):
            raise ValueError(f"damp must be a non-negative finite value, got {damp}")
        if conlim <= 0 or not math.isfinite(conlim):
            raise ValueError(f"conlim must be a positive finite value, got {conlim}")
        if eps <= 0 or not math.isfinite(eps):
            raise ValueError(f"eps must be a positive finite value, got {eps}")

        self.matvec = matvec
        self.rmatvec = rmatvec
        self.damp = float(damp)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.conlim = float(conlim)
        self.eps = float(eps)
        self.use_fp64 = use_fp64
        self.domain_layout = VectorLayout() if domain_layout is None else domain_layout
        self.range_layout = VectorLayout(()) if range_layout is None else range_layout

    def _dot(self, vector: Tensor, sample_space: bool) -> Tensor:
        layout = self.range_layout if sample_space else self.domain_layout
        return layout.dot(vector, vector, self.use_fp64)

    def _norm(self, vector: Tensor, sample_space: bool) -> float:
        return float(torch.sqrt(self._dot(vector, sample_space)).item())

    @torch.no_grad()
    def solve(self, b: Tensor, x0: Tensor | None = None) -> tuple[Tensor, IterativeInfo]:
        if x0 is not None and self.damp > 0:
            # Keep damping centered at zero when solving for the correction.
            if self.domain_layout.counts is not None:
                raise NotImplementedError("Damped LSMR warm starts require replicated parameter vectors")
            sharded = self.range_layout.counts is not None
            world = get_world_size() if sharded else 1
            # Normalize the regularizer copies carried by different ranks.
            shift = self.damp / math.sqrt(world)
            n_local = b.numel()

            def forward(v):
                return torch.cat((self.matvec(v), shift * v))

            def transpose(u):
                # Every rank holds a bit-identical copy of the parameter block, so
                # summing that block over ranks is exactly world * copy and needs
                # no collective. The adjoint scales the sum by shift, giving
                # world * shift = damp * sqrt(world); composed with the shift in
                # forward it reproduces damp**2 in the normal operator.
                return self.rmatvec(u[:n_local]) + (shift * world) * u[n_local:]

            residual = torch.cat((b - self.matvec(x0), -shift * x0))
            delta, info = self._iterate(residual, forward, transpose, 0.0)
            info["warm_start"] = True
            return x0.to(delta) + delta, info
        return self._iterate(b, self.matvec, self.rmatvec, self.damp, x0)

    def _iterate(
        self,
        b: Tensor,
        matvec: Callable[[Tensor], Tensor],
        rmatvec: Callable[[Tensor], Tensor],
        damp: float,
        x0: Tensor | None = None,
    ) -> tuple[Tensor, IterativeInfo]:
        """Shared LSMR iteration for the original or augmented operator."""
        normb = self._norm(b, True)

        if x0 is None:
            x = None
            u = b.clone()
            beta = normb
            warm_start = False
        else:
            x = x0.clone()
            u = b - matvec(x)
            beta = self._norm(u, True)
            warm_start = True

        if beta > 0:
            u = u / beta
            v = rmatvec(u)
            alpha = self._norm(v, False)
        else:
            v = None
            alpha = 0.0
        if alpha > 0:
            v = v / alpha
        if x is None:
            if v is None:
                v = rmatvec(b)
            x = torch.zeros_like(v)
        elif v is not None:
            x = x.to(v)

        info: IterativeInfo = {
            "num_iter": 0,
            "rel_res": 0.0,
            "converged": False,
            "breakdown": False,
            "warm_start": warm_start,
            "preconditioned": False,
        }
        if normb == 0:
            info["converged"] = True
            return torch.zeros_like(x), info
        if beta == 0 or alpha == 0:
            info["converged"] = True
            return x, info

        # Stop if the initial normal residual is negligible.
        initial_normar = alpha * beta
        if initial_normar <= self.eps:
            info["converged"] = True
            return x, info

        h = v.clone()
        hbar = torch.zeros_like(v)

        itn = 0
        zetabar = alpha * beta
        alphabar = alpha
        rho = 1.0
        rhobar = 1.0
        cbar = 1.0
        sbar = 0.0

        maxrbar = 0.0
        minrbar = 1.0e100
        condA = 1.0

        # SciPy estimates ||r_k|| and ||B|| with scalar recurrences and uses both
        # in its stopping tests.  Single-tolerance API: SciPy's atol (the
        # least-squares test) and btol (the compatible-system test) both map to
        # self.tol.
        atol = self.tol
        btol = self.tol
        betadd = beta
        betad = 0.0
        rhodold = 1.0
        tautildeold = 0.0
        thetatilde = 0.0
        zeta = 0.0
        tail_sq = 0.0
        normA_sq = alpha * alpha
        normA = math.sqrt(normA_sq)
        normr = beta

        converged = False
        breakdown = False
        rel_res = 1.0

        for itn in range(1, self.max_iter + 1):
            # Golub-Kahan bidiagonalization: beta_{k+1} u_{k+1} = B v_k - alpha_k u_k.
            u.mul_(-alpha).add_(matvec(v))
            beta = self._norm(u, True)
            if beta > 0:
                u.div_(beta)
                v.mul_(-beta).add_(rmatvec(u))
                alpha = self._norm(v, False)
                if alpha > 0:
                    v.div_(alpha)

            # Qhat_{k,2k+1}: damped rotation.
            chat, shat, alphahat = _sym_ortho(alphabar, damp)

            # Q_k: turn the bidiagonal into R.
            rhoold = rho
            c, s, rho = _sym_ortho(alphahat, beta)
            thetanew = s * alpha
            alphabar = c * alpha

            # Qbar_k: turn R^T into Rbar.
            rhobarold = rhobar
            thetabar = sbar * rho
            rhotemp = cbar * rho
            cbar, sbar, rhobar = _sym_ortho(cbar * rho, thetanew)
            zetaold = zeta
            zeta = cbar * zetabar
            zetabar = -sbar * zetabar

            if rho == 0.0 or rhobar == 0.0 or rhoold == 0.0 or rhobarold == 0.0:
                breakdown = True
                break

            hbar.mul_(-(thetabar * rho / (rhoold * rhobarold))).add_(h)
            x.add_(hbar, alpha=zeta / (rho * rhobar))
            h.mul_(-(thetanew / rho)).add_(v)

            # SciPy's estimate of ||r_k||: rotate the residual representation.
            betaacute = chat * betadd
            betacheck = -shat * betadd
            betahat = c * betaacute
            betadd = -s * betaacute

            thetatildeold = thetatilde
            ctildeold, stildeold, rhotildeold = _sym_ortho(rhodold, thetabar)
            thetatilde = stildeold * rhobar
            rhodold = ctildeold * rhobar
            if rhodold == 0.0 or rhotildeold == 0.0:
                breakdown = True
                break
            betad = -stildeold * betad + ctildeold * betahat

            tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold
            taud = (zeta - thetatilde * tautildeold) / rhodold
            tail_sq = tail_sq + betacheck * betacheck
            normr = math.sqrt(tail_sq + (betad - taud) ** 2 + betadd * betadd)

            normA_sq = normA_sq + beta * beta
            normA = math.sqrt(normA_sq)
            normA_sq = normA_sq + alpha * alpha

            maxrbar = max(maxrbar, rhobarold)
            if itn > 1:
                minrbar = min(minrbar, rhobarold)
            denom = min(minrbar, rhotemp)
            if denom > 0:
                condA = max(maxrbar, rhotemp) / denom

            # SciPy's lsmr stopping tests (Fong & Saunders): test1 compares the
            # residual with ||b|| (its btol test), test2 the normal residual with
            # ||B|| * ||r_k|| (its atol least-squares test), and rtol folds btol
            # and a norm(x) correction together.  normr and normA are SciPy's
            # running scalar estimates, not fresh matvecs.
            normar = abs(zetabar)
            normx = self._norm(x, False)
            test1 = normr / normb
            test2 = normar / (normA * normr) if normA * normr > 0 else math.inf
            rtol = btol + atol * normA * normx / normb
            rel_res = test2

            if test2 <= atol or test1 <= rtol:
                converged = True
                break
            if self.conlim > 0 and condA > self.conlim:
                breakdown = True
                break

        info.update(
            num_iter=itn,
            rel_res=float(rel_res),
            converged=converged,
            breakdown=breakdown,
        )
        return x, info


@torch.no_grad()
def solve_least_squares(
    operator: LinearOperator,
    rhs: Tensor,
    *,
    damping: float = 0.0,
    x0: Tensor | None = None,
    tol: float = 1e-5,
    max_iter: int = 500,
    use_fp64: bool = True,
) -> tuple[Tensor, dict]:
    """LSMR on the original operator: min ||Bx-rhs||² + damping² ||x||²."""
    solution, info = LSMRSolver(
        operator.matvec,
        operator.adjoint,
        damping,
        tol,
        max_iter,
        use_fp64=use_fp64,
        domain_layout=operator.domain,
        range_layout=operator.range,
    ).solve(rhs, x0)
    return solution, dict(info, residual_kind="normal_relative")
