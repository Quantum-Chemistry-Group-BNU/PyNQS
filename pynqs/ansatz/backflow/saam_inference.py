"""SAAM spin-tree assembly and signed determinant contraction."""

import torch
from torch import Tensor

from .inplace_slogdet import lu_det_psi, ludet_eligible

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _tree_kernel(
        orbital: Tensor,
        spin: Tensor,
        chi: Tensor,
        norm: Tensor,
        out: Tensor,
        N: tl.constexpr,
        D: tl.constexpr,
        J: tl.constexpr,
        TILE: tl.constexpr,
        TILES: tl.constexpr,
    ) -> None:
        # Specialize to the actual tree fragment, including its shorter final block.
        pid = tl.program_id(0)
        bd = pid // TILES
        ij = (pid % TILES) * TILE + tl.arange(0, TILE)
        valid = ij < N * N
        s = tl.load(spin + (bd // D) * N + ij // N, mask=valid, other=0).to(tl.int32)
        val = tl.load(orbital + bd * N * N + ij, mask=valid, other=0.0)
        scale = tl.load(norm)
        for j in tl.static_range(J):
            c = tl.load(chi + (j * N + ij % N) * 2 + s, mask=valid, other=0.0)
            tl.store(out + (bd * J + j) * N * N + ij, (val * c) * scale, mask=valid)


def _assemble(orbital: Tensor, spin: Tensor, chi: Tensor, norm: Tensor) -> Tensor:
    b, d, n, _ = orbital.shape
    j = chi.size(0)
    out = orbital.new_empty((b, d, j, n, n))
    tile = 128 if n <= 12 else 256
    tiles = triton.cdiv(n * n, tile)
    with torch.cuda.device(orbital.device):
        _tree_kernel[(b * d * tiles,)](
            orbital.contiguous(),
            spin.contiguous(),
            chi.contiguous(),
            norm,
            out,
            n,
            d,
            j,
            tile,
            tiles,
            num_warps=tile // 64,
        )
    return out


if triton is not None and hasattr(torch.library, "custom_op"):
    _assemble = torch.library.custom_op("pynqs::saam_tree_matrix", mutates_args=())(_assemble)

    @_assemble.register_fake
    def _assemble_fake(orbital: Tensor, spin: Tensor, chi: Tensor, norm: Tensor) -> Tensor:
        b, d, n, _ = orbital.shape
        return orbital.new_empty((b, d, chi.size(0), n, n))


def tree_eligible(orbital: Tensor, chi: Tensor) -> bool:
    return (
        triton is not None
        and orbital.is_cuda
        and orbital.device == chi.device
        and orbital.dtype == chi.dtype == torch.float32
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled()
        and 0 < chi.size(0) <= 16
        and chi.shape[1:] == (orbital.size(-1), 2)
        and 0 < orbital.numel() * chi.size(0) < 2**31
    )


def tree_matrix(
    orbital: Tensor, index: Tensor, chi: Tensor, normalization: float | Tensor, use_triton: bool
) -> Tensor:
    """Output [B,D,J,N,N]. Input index is a spin bit for selected rows, a full orbital ID for AD."""
    if torch.is_grad_enabled():
        full = torch.einsum("bdoe, jes -> bdjose", orbital, chi).flatten(3, 4)
        rows = index[:, None, None, :, None].expand(-1, full.size(1), full.size(2), -1, full.size(-1))
        return full.gather(3, rows) * normalization
    if use_triton and tree_eligible(orbital, chi):
        if isinstance(normalization, Tensor):
            scale = normalization.to(orbital).reshape(())
        else:
            scale = orbital.new_full((), normalization)
        return _assemble(orbital, index, chi, scale)
    coeff = chi.transpose(1, 2).unsqueeze(0).expand(index.size(0), -1, -1, -1)
    spin = index[:, None, :, None].expand(-1, chi.size(0), -1, chi.size(1))
    return orbital.unsqueeze(2) * coeff.gather(2, spin).unsqueeze(1) * normalization


def contract_tree(mat: Tensor, weights: Tensor, use_lu: bool) -> Tensor:
    """Consume a fresh matrix block. Sum over D first, then weight and sum over tree terms."""
    b, d, j, n, _ = mat.shape
    if use_lu and not torch.is_grad_enabled() and mat.is_contiguous():
        # A term is not a determinant. Keep D and J separate in the reduction,
        # including for non-power-of-two D or a final partial tree chunk.
        flat = mat.view(b * d * j, 1, n, n)
        if ludet_eligible(flat):
            terms = lu_det_psi(flat).view(b, d, j)
            return (terms.sum(dim=1) * weights).sum(dim=1)
    sign, logabs = torch.linalg.slogdet(mat)
    terms = sign * logabs.exp()
    return (terms.sum(dim=1) * weights).sum(dim=1)
