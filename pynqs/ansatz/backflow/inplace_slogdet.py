"""FP32 batched LU and determinant reductions for disposable NNBF matrices.

The fast path overwrites the input with LU factors of its transpose. Pass a
fresh [B, D, N, N] buffer, or clone first if another consumer needs it. The
fallback uses torch.linalg.slogdet and does not modify the input.

Adapted from PyNQS-LeanNQS 542f436, occ_lu_det.py and occ_lu_cuda.cu
(Apache-2.0). The CUDA pointer table is built with PyTorch, so no separate
extension or source tree is required.
"""

import ctypes
from collections.abc import Callable

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

__all__ = ["inplace_slogdet", "lu_det_psi", "lu_det_psi_terms", "lu_det_psi_grouped", "ludet_eligible"]


def _load_getrf() -> Callable[..., int] | None:
    if triton is None or not torch.version.cuda or not hasattr(torch.library, "custom_op"):
        return None
    try:
        major = torch.version.cuda.split(".")[0]
        getrf = ctypes.CDLL(f"libcublas.so.{major}").cublasSgetrfBatched
    except (OSError, AttributeError):
        return None
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    getrf.argtypes = [ptr, integer, ptr, integer, ptr, ptr, integer]
    getrf.restype = integer
    return getrf


_getrf = _load_getrf()
_PSI, _TERMS, _SLOGDET = range(3)


def ludet_eligible(mat: Tensor) -> bool:
    """Check the fast path without reading device data. The caller owns all aliases."""
    if _getrf is None or mat.ndim != 4:
        return False
    b, d, n, m = mat.shape
    return (
        mat.is_cuda
        and mat.dtype == torch.float32
        and mat.is_contiguous()
        and not mat.requires_grad
        and b > 0
        and d in (1, 2, 4, 8)
        and 0 < n == m <= 64
        and mat.numel() < 2**31
    )


if triton is not None:

    @triton.jit
    def _lu_psi_kernel(
        lu_ptr: Tensor,
        ipiv_ptr: Tensor,
        out_ptr: Tensor,
        extra_ptr: Tensor,
        N: tl.constexpr,
        TN: tl.constexpr,
        DD: tl.constexpr,
        STORE_TERMS: tl.constexpr,
        SLOGDET: tl.constexpr,
    ) -> None:
        # One program per configuration. Both reductions use the same
        # one-based pivot parity, diagonal signs and zero-pivot convention.
        pid = tl.program_id(0)
        rows = tl.arange(0, DD)
        cols = tl.arange(0, TN)
        cm = cols < N
        dg = tl.load(
            lu_ptr + pid * DD * N * N + rows[:, None] * (N * N) + cols[None, :] * (N + 1),
            mask=cm[None, :],
            other=0.0,
        )
        piv = tl.load(
            ipiv_ptr + pid * DD * N + rows[:, None] * N + cols[None, :],
            mask=cm[None, :],
            other=0,
        )
        singular = tl.sum(tl.where((dg == 0) & cm[None, :], 1, 0), axis=1) > 0
        logabs = tl.sum(tl.log(tl.abs(dg) + tl.where(cm[None, :], 0.0, 1.0)), axis=1)
        parity = (
            tl.sum(tl.where((piv != (cols + 1)) & cm[None, :], 1, 0), axis=1)
            + tl.sum(tl.where((dg < 0) & cm[None, :], 1, 0), axis=1)
        ) % 2
        logabs = tl.where(singular, float("-inf"), logabs)
        sign = tl.where(parity == 0, 1.0, -1.0)
        sign = tl.where(singular, 0.0, sign)
        if SLOGDET:
            tl.store(out_ptr + pid * DD + rows, sign)
            tl.store(extra_ptr + pid * DD + rows, logabs)
        else:
            terms = sign * tl.exp(logabs)
            tl.store(out_ptr + pid, tl.sum(terms, axis=0))
            if STORE_TERMS:
                tl.store(extra_ptr + pid * DD + rows, terms)


def _outputs(mat: Tensor, output_kind: int) -> tuple[Tensor, Tensor]:
    b, d = mat.shape[:2]
    first = mat.new_empty((b, d) if output_kind == _SLOGDET else (b,))
    second = mat.new_empty((0,) if output_kind == _PSI else (b, d))
    return first, second


def _lu_reduce(mat: Tensor, output_kind: int) -> tuple[Tensor, Tensor]:
    if not ludet_eligible(mat) or output_kind not in (_PSI, _TERMS, _SLOGDET):
        raise ValueError("Invalid in-place LU input or reduction mode")
    # A raw pointer cannot encode a negative view. Resolve it inside the
    # opaque op, keeping the non-tensor is_neg() query out of Dynamo.
    mat = mat.resolve_neg()
    b, d, n, _ = mat.shape
    with torch.cuda.device(mat.device):
        # The current PyTorch handle is bound to the current CUDA stream.
        # cuBLAS reads a contiguous row-major square matrix as its transpose.
        base = mat.data_ptr()
        addresses = torch.arange(
            base, base + mat.nbytes, n * n * mat.element_size(), dtype=torch.int64, device=mat.device
        )
        pivots = torch.empty((b * d, n), dtype=torch.int32, device=mat.device)
        info = pivots.new_empty(b * d)
        out, extra = _outputs(mat, output_kind)
        status = _getrf(
            torch.cuda.current_blas_handle(),
            n,
            addresses.data_ptr(),
            n,
            pivots.data_ptr(),
            info.data_ptr(),
            b * d,
        )
        if status:
            # The input may already have been overwritten. Never retry on it.
            raise RuntimeError(f"cublasSgetrfBatched failed with status {status}")
        _lu_psi_kernel[(b,)](
            mat,
            pivots,
            out,
            extra if output_kind != _PSI else out,
            N=n,
            TN=triton.next_power_of_2(n),
            DD=d,
            STORE_TERMS=output_kind == _TERMS,
            SLOGDET=output_kind == _SLOGDET,
            num_warps=4,
            num_stages=1,
        )
    return out, extra


if _getrf is not None:
    _lu_reduce = torch.library.custom_op("pynqs::inplace_lu_reduce", mutates_args={"mat"})(_lu_reduce)
    _lu_reduce.register_fake(_outputs)


def _native(mat: Tensor) -> tuple[Tensor, Tensor]:
    if mat.dtype in (torch.float16, torch.bfloat16):
        mat = mat.float()
    return torch.linalg.slogdet(mat)


def inplace_slogdet(mat: Tensor) -> tuple[Tensor, Tensor]:
    """Return per-matrix (sign, logabsdet). Eligible inputs are destroyed, including aliases."""
    if ludet_eligible(mat):
        return _lu_reduce(mat, _SLOGDET)
    return _native(mat)


def _amplitudes(mat: Tensor, output_kind: int) -> tuple[Tensor, Tensor]:
    if mat.ndim != 4 or mat.size(-1) != mat.size(-2):
        raise ValueError("Expected [batch, determinants, n, n]")
    if ludet_eligible(mat):
        return _lu_reduce(mat, output_kind)
    sign, logabs = _native(mat)
    terms = sign * logabs.exp()
    return terms.sum(dim=1), terms


def lu_det_psi(mat: Tensor) -> Tensor:
    """Consume [B,D,N,N] and return the signed sum [B] without storing individual terms."""
    return _amplitudes(mat, _PSI)[0]


def lu_det_psi_terms(mat: Tensor) -> tuple[Tensor, Tensor]:
    """Consume [B,D,N,N] and return (psi[B], terms[B,D]) from one factorization."""
    return _amplitudes(mat, _TERMS)


def lu_det_psi_grouped(mat: Tensor, k: int) -> Tensor:
    """Sum a group of k determinants, including non-power-of-two groups as in LeanNQS R2."""
    if mat.ndim != 4 or k < 1 or mat.size(1) != k:
        raise ValueError("Expected [batch, k, n, n] with k > 0")
    if k in (1, 2, 4, 8) or not mat.is_contiguous():
        return lu_det_psi(mat)
    b, _, n, m = mat.shape
    return lu_det_psi(mat.view(b * k, 1, n, m)).view(b, k).sum(dim=1)
