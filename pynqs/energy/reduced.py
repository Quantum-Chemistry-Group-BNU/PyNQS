"""Selected-ket REDUCE for a real wavefunction and the standard S- S+ operator."""

from collections.abc import Callable
from time import perf_counter

import torch
from torch import Tensor

from pynqs.ansatz import Excitedwavefunctions
from pynqs.config import cuda_synchronize
from pynqs.libs import C_extension as ext
from pynqs.utils.compile import _unwrap_compiled_module
from pynqs.utils.lut import WavefunctionLUT

from .flip import Func


def supports_reduced(
    model: Callable[..., Tensor], dtype: torch.dtype, use_multi_psi: bool, use_spin_flip: bool
) -> bool:
    model = _unwrap_compiled_module(model)
    return not (dtype.is_complex or use_multi_psi or use_spin_flip or isinstance(model, Excitedwavefunctions))


def exchange_pairs(bra: Tensor, sorb: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Group the Cartesian product of alpha-only and beta-only sites by parent."""
    norb = sorb // 2
    orbital = torch.arange(norb, device=bra.device)
    pair = (bra[:, orbital // 4] >> (2 * (orbital % 4)).byte()) & 3
    a, b = pair == 1, pair == 2
    na, nb = a.sum(1), b.sum(1)
    lengths = na * nb

    # Concatenated lists of singly occupied spatial orbitals. Empty parents
    # produce no entries, so the selected divisors below are always positive.
    pa, qb = a.nonzero(as_tuple=True)[1], b.nonzero(as_tuple=True)[1]
    parent = torch.repeat_interleave(lengths)
    k = torch.arange(parent.numel(), device=bra.device) - (lengths.cumsum(0) - lengths)[parent]
    p = pa[(na.cumsum(0) - na)[parent] + k // nb[parent]]
    q = qb[(nb.cumsum(0) - nb)[parent] + k % nb[parent]]

    return pair, nb, lengths, parent, p, q


def spin_exchange_slots(
    bra: Tensor, sorb: int, noa: int, nob: int, ncomb: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Map the exchanges onto the last block of mixed-spin SD slots."""
    norb = sorb // 2
    pair, nb, lengths, parent, p, q = exchange_pairs(bra, sorb)
    # Occupied ranks at p(alpha), q(beta). Virtual ranks at q(alpha), p(beta).
    oa, ob = (pair & 1).cumsum(1), (pair >> 1).cumsum(1)
    ia = oa[parent, p] - 1 + noa * (q - oa[parent, q])
    jb = ob[parent, q] - 1 + nob * (p - ob[parent, p])
    singles_a = noa * (norb - noa)
    singles_b = nob * (norb - nob)
    first_ab = ncomb - singles_a * singles_b
    slots = parent * ncomb + first_ab + jb * singles_a + ia
    return nb, lengths, slots


def select_hij(hij: Tensor, eps: float, samples: int) -> tuple[Tensor, Tensor]:
    """Keep the original sampling law. Return sorted flat slots and corrected Hij."""
    magnitude = hij.abs()
    if not samples:
        keep = magnitude >= eps
        keep[:, 0] = True
        slots = keep.flatten().nonzero().flatten()
        return slots, hij.flatten()[slots]

    if eps > 0:
        keep = magnitude >= eps
        fixed = keep.flatten().nonzero().flatten()
        magnitude.masked_fill_(keep, 0)
        del keep

    mass = magnitude.sum(1, keepdim=True)
    # A row with no residual weight must not contribute any sampled slots.
    empty = mass[:, 0] == 0
    magnitude[:, 0].masked_fill_(empty, 1)
    prob = magnitude.div_(mass.masked_fill(empty[:, None], 1))
    draw = torch.multinomial(prob, samples, replacement=True)
    draw += torch.arange(len(hij), device=hij.device)[:, None] * hij.size(1)
    slots, counts = draw[~empty].unique(sorted=True, return_counts=True)
    weights = (counts / samples) * hij.flatten()[slots] / prob.flatten()[slots]
    if eps > 0:
        slots, order = torch.cat((fixed, slots)).sort()
        weights = torch.cat((hij.flatten()[fixed], weights))[order]
    return slots, weights


def _merge_slots(slots: Tensor, required: Tensor) -> tuple[Tensor, Tensor]:
    """Reuse raw amplitudes only. Extra slots never contribute to H."""
    if not slots.numel():
        return required, torch.arange(len(required), device=required.device)
    pos = torch.searchsorted(slots, required)
    missing = slots[pos.clamp_max(len(slots) - 1)] != required
    extra = required[missing]
    if not extra.numel():
        return slots, pos
    pos[missing] = len(slots) + torch.arange(len(extra), device=slots.device)
    return torch.cat((slots, extra)), pos


def reduced_energy(
    bra: Tensor,
    h1e: Tensor,
    h2e: Tensor,
    sector: tuple[int, int, int, int],
    evaluate: Callable[[Tensor], Tensor],
    dtype: torch.dtype,
    lut: WavefunctionLUT | None,
    use_unique: bool,
    eps: float,
    samples: int,
    delayed_kets: bool,
    sparse_spin: bool,
    return_hpsi: bool,
) -> tuple[Tensor, Tensor, Tensor, tuple[float, float, float]]:
    """Compute H and optional S- S+ with a single lookup and batched evaluation."""
    sorb, nele, noa, nob = sector
    cuda_synchronize()
    start = perf_counter()
    delayed = delayed_kets and bra.is_cuda
    if delayed:
        hij, merged = ext.get_hij_only(bra, h1e, h2e, *sector)
    elif hasattr(ext, "get_comb_hij_fused"):
        full, hij = ext.get_comb_hij_fused(bra, h1e, h2e, *sector)
    else:
        full = ext.get_comb_tensor(bra, *sector, False)[0]
        hij = ext.get_hij_torch(bra, full, h1e, h2e, sorb, nele)
    cuda_synchronize()
    enumerated = perf_counter()

    batch, ncomb = hij.shape
    slots, weights = select_hij(hij, eps, samples)
    del hij
    boundaries = torch.arange(batch + 1, device=bra.device) * ncomb
    offsets = torch.searchsorted(slots, boundaries)
    # Stochastic selection may omit the parent itself, even for nonzero Hii.
    required = boundaries[:-1]
    if sparse_spin:
        diag, lengths, exchange = spin_exchange_slots(bra, sorb, noa, nob, ncomb)
        required = torch.cat((required, exchange))
    all_slots, pos = _merge_slots(slots, required)
    if delayed:
        kets = ext.reconstruct_kets(bra, merged, all_slots, sorb, noa, nob)
    else:
        kets = full.flatten(0, 1)[all_slots]
        del full
    cuda_synchronize()
    selected = perf_counter()

    psi = Func(evaluate, kets, lut, use_unique).flatten().to(dtype)
    psi0 = psi[pos[:batch]]
    values = psi[: len(slots)]
    if not return_hpsi:
        values = values / psi0[slots // ncomb]
    eloc = torch.zeros_like(psi0)
    if slots.numel():
        eloc = torch.segment_reduce(values * weights.to(dtype), "sum", offsets=offsets)

    sloc = torch.zeros_like(psi0)
    if sparse_spin:
        sloc = diag.to(dtype) * psi0 if return_hpsi else diag.to(dtype)
        if exchange.numel():
            off = psi[pos[batch:]]
            if not return_hpsi:
                off = off / psi0[exchange // ncomb]
            sloc = sloc + torch.segment_reduce(off, "sum", lengths=lengths)

    cuda_synchronize()
    end = perf_counter()
    times = ((enumerated - start) * 1000, (selected - enumerated) * 1000, (end - selected) * 1000)
    return eloc, sloc, psi0, times
