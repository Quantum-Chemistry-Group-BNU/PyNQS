from __future__ import annotations

import time
import torch

from dataclasses import dataclass
from functools import partial
from typing import Tuple, List, Union, Optional
from collections.abc import Callable
from loguru import logger
from torch import Tensor

from pynqs.libs.C_extension import get_hij_torch, get_comb_tensor, unpackbits, packbits
from pynqs.stats.mc_stats import operator_statistics
from pynqs.utils.compile import _unwrap_compiled_module
from pynqs.utils.enums import ElocMethod
from pynqs.utils.lut import NESWavefunctionLUT, WavefunctionLUT
from pynqs.utils.public_function import get_Num_SinglesDoubles, check_para
from pynqs.config import cuda_synchronize
from pynqs.ansatz import AdaptiveAlpha, Excitedwavefunctions
from pynqs.utils.public_function import ansatz_batch as ab
from pynqs.distributed import all_reduce_tensor, get_rank

from .reduced import reduced_energy, supports_reduced
from .flip import Func, _reduce_psi_flip, _simple_flip, _only_sample_space_flip

# from torch.profiler import profile, record_function, ProfilerActivity

FUSED_HIJ = True
try:
    from pynqs.libs.C_extension import get_comb_hij_fused
except ImportError:
    FUSED_HIJ = False


def local_energy(
    x: Tensor,
    h1e: Tensor,
    h2e: Tensor,
    ansatz: Callable[[Tensor], Tensor],
    ansatz_batch: Callable[..., Tensor],
    sorb: int,
    nele: int,
    noa: int,
    nob: int,
    dtype=torch.double,
    fp_batch=-1,
    use_spin_raising: bool = False,
    h1e_spin: Optional[Tensor] = None,
    h2e_spin: Optional[Tensor] = None,
    WF_LUT: Optional[WavefunctionLUT | NESWavefunctionLUT] = None,
    use_unique: bool = True,
    reduce_psi: bool = False,
    eps: float = 1e-12,
    eps_sample: int = 0,
    use_sample_space: bool = False,
    index: Optional[Tuple[int, int]] = None,
    alpha: float = 2,
    use_multi_psi: bool = False,
    use_spin_flip: bool = False,
    extra_norm: Optional[Tensor] = None,
    return_hpsi: bool = False,
    delayed_kets: bool = False,
    sparse_spin: bool = False,
) -> tuple[Tensor, Tensor, Tensor, tuple[float, float, float]]:
    r"""
    Calculate the local energy for given state.
    E_loc(x) = \sum_x' psi(x')/psi(x) * <x|H|x'>
    1. the all Singles and Doubles excitation about given state:
        x: (1, sorb)/(batch, sorb) -> comb_x: (batch, ncomb, sorb)/(ncomb, sorb)
    2. Compute matrix element <x|H|x'> (1, ncomb)/(batch, ncomb)
    3. psi(x), psi(comb_x)[ncomb] using NAQS,
       meanwhile use WaveFunction LookUp-Table coming from sampling.
    4. calculate the local energy

    WF_LUT(WavefunctionLUT): WaveFunction lookup-table to seep-up calculations, default: None
    use_unique(bool): remove duplicate state and this may be time-consuming. default: True
    reduce_psi(bool): ignore x' when <x|H|x'>/psi(x) < eps, default: False
    eps(float): default: 1e-12
    use_sample_space(bool): use unique sample as x' not SD. default: False
    return_hpsi(bool): return Hpsi and S^-S^+psi without dividing by psi, for ordinary NQS.

    delayed_kets: select Hij before ket reconstruction in ordinary REDUCE.
    sparse_spin: compute the standard unit S- S+ with the selected Hamiltonian amplitudes.

    Notice:
    'reduce_psi' only applies when psi(x)^2 is normalization in FCI-space

    Return:
        eloc[Tensor]: local energy(nbatch)
        psi[Tensor]: psi(x1) 1D(nbatch)
        times:[List[Float]]:
            t1: Singles-Doubles excitation and uint8 -> double
            t2: matrix element <x|H|x'>
            t3: psi(x)
    """
    with torch.no_grad():
        if return_hpsi and (
            use_multi_psi
            or use_spin_flip
            or isinstance(_unwrap_compiled_module(ansatz), Excitedwavefunctions)
        ):
            raise NotImplementedError("return_hpsi=True supports ordinary NQS kernels only")
        if use_sample_space:
            assert WF_LUT is not None, "WF_ULT must be used if use_sample"
            # if use_multi_psi:
            #     raise NotImplementedError
            if use_spin_flip:
                func = _only_sample_space_flip
            else:
                func = _only_sample_space
            func = partial(
                func,
                index=index,
                alpha=alpha,
            )
        else:
            if reduce_psi:
                assert eps >= 0.0 and eps_sample >= 0
                if (
                    (delayed_kets or sparse_spin)
                    and supports_reduced(ansatz, dtype, use_multi_psi, use_spin_flip)
                    and (not use_spin_raising or sparse_spin)
                ):
                    check_para(x)
                    return reduced_energy(
                        x,
                        h1e,
                        h2e,
                        (sorb, nele, noa, nob),
                        partial(ansatz_batch, func=ansatz),
                        dtype,
                        WF_LUT,
                        use_unique,
                        eps,
                        eps_sample,
                        delayed_kets,
                        sparse_spin and use_spin_raising,
                        return_hpsi,
                    )
                if use_spin_flip:
                    func = _reduce_psi_flip
                else:
                    func = _reduce_psi
                func = partial(
                    func,
                    eps=eps,
                    eps_sample=eps_sample,
                )
            else:
                if use_spin_flip:
                    func = _simple_flip
                else:
                    func = _simple
        if return_hpsi:
            func = partial(func, return_hpsi=True)
        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        #              record_shapes=True, profile_memory=True) as prof:
        #     value = func(x, h1e, h2e, ansatz, sorb, nele, noa, nob, dtype, WF_LUT, use_unique, eps)
        # print(prof.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=20))
        # print(prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=20))
        # return value
        if isinstance(_unwrap_compiled_module(ansatz), Excitedwavefunctions):  # NES
            return excited_eloc(
                x,
                h1e,
                h2e,
                ansatz,
                ansatz_batch,
                sorb,
                nele,
                noa,
                nob,
                dtype,
                use_spin_raising,
                h1e_spin,
                h2e_spin,
                WF_LUT,
                use_unique,
                use_multi_psi,
                extra_norm,
                fp_batch,
                func,
            )
        else:  # Ground NQS
            return func(
                x,
                h1e,
                h2e,
                ansatz,
                ansatz_batch,
                sorb,
                nele,
                noa,
                nob,
                dtype,
                use_spin_raising,
                h1e_spin,
                h2e_spin,
                WF_LUT,
                use_unique,
                use_multi_psi,
                extra_norm,
            )


def _simple(
    x: Tensor,
    h1e: Tensor,
    h2e: Tensor,
    ansatz: Callable[..., Tensor],
    ansatz_batch: Callable[[Callable], Tensor],
    sorb: int,
    nele: int,
    noa: int,
    nob: int,
    dtype=torch.double,
    use_spin_raising: bool = False,
    h1e_spin: Optional[Tensor] = None,
    h2e_spin: Optional[Tensor] = None,
    WF_LUT: Optional[WavefunctionLUT] = None,
    use_unique: bool = True,
    use_multi_psi: bool = False,
    extra_norm: Optional[Tensor] = None,
    return_hpsi: bool = False,
) -> tuple[Tensor, Tensor, Tensor, tuple[float, float, float]]:
    check_para(x)

    dim: int = x.dim()
    assert dim == 2
    batch: int = x.shape[0]
    cuda_synchronize()
    t0 = time.time_ns()

    if use_multi_psi:
        ansatz_extra = partial(ansatz_batch, func=ansatz.extra)
        ansatz = partial(ansatz_batch, func=ansatz.sample)
    else:
        ansatz = partial(ansatz_batch, func=ansatz)

    if FUSED_HIJ:
        comb_x, comb_hij = get_comb_hij_fused(x, h1e, h2e, sorb, nele, noa, nob)
    else:
        # x1: [batch * comb, sorb], comb_x: [batch, comb, bra_len]
        comb_x, _ = get_comb_tensor(x, sorb, nele, noa, nob, False)
    bra_len = comb_x.shape[2]

    cuda_synchronize()
    t1 = time.time_ns()
    if not FUSED_HIJ:
        # calculate matrix <x|H|x'>, [batch, comb]
        comb_hij = get_hij_torch(x, comb_x, h1e, h2e, sorb, nele)
    if use_spin_raising:
        hij_spin = get_hij_torch(x, comb_x, h1e_spin, h2e_spin, sorb, nele)

    cuda_synchronize()
    t2 = time.time_ns()

    psi_x1 = Func(ansatz, comb_x.reshape(-1, bra_len), WF_LUT, use_unique).reshape(batch, -1)
    if use_multi_psi:
        f = Func(ansatz_extra, comb_x.reshape(-1, bra_len), None, use_unique).reshape(batch, -1)
        f_psi = psi_x1 * f * f[..., 0].reshape(-1, 1).conj() / extra_norm**2  # [nbatch, nSD]
    else:
        f_psi = psi_x1

    ratio = f_psi if return_hpsi else (f_psi.T / psi_x1[..., 0]).T
    eloc = (ratio * comb_hij).sum(-1)
    if use_spin_raising:
        hij_spin = hij_spin.to(dtype.to_real())
        sloc = (ratio * hij_spin).sum(-1)
    else:
        sloc = torch.zeros_like(eloc)

    cuda_synchronize()
    t3 = time.time_ns()

    delta0 = (t1 - t0) / 1.0e06
    delta1 = (t2 - t1) / 1.0e06
    delta2 = (t3 - t2) / 1.0e06
    logger.debug(
        f"comb_x/uint8_to_bit time: {delta0:.3E} ms, <i|H|j> time: {delta1:.3E} ms, "
        + f"nqs time: {delta2:.3E} ms"
    )

    return eloc.to(dtype), sloc.to(dtype), psi_x1[..., 0].to(dtype), (delta0, delta1, delta2)


def _reduce_psi(
    x: Tensor,
    h1e: Tensor,
    h2e: Tensor,
    ansatz: Callable[..., Tensor],
    ansatz_batch: Callable[[Callable], Tensor],
    sorb: int,
    nele: int,
    noa: int,
    nob: int,
    dtype=torch.double,
    use_spin_raising: bool = False,
    h1e_spin: Optional[Tensor] = None,
    h2e_spin: Optional[Tensor] = None,
    WF_LUT: Optional[WavefunctionLUT] = None,
    use_unique: bool = True,
    use_multi_psi: bool = False,
    extra_norm: Optional[Tensor] = None,
    eps: float = 1.0e-12,
    eps_sample: int = 0,
    return_hpsi: bool = False,
) -> tuple[Tensor, Tensor, Tensor, tuple[float, float, float]]:
    r"""
    E_loc(x) = \sum_x' psi(x')/psi(x) * <x|H|x'>
    ignore x' when <x|H|x'>/psi(x) < 1e-12
    """
    check_para(x)
    dim: int = x.dim()
    assert dim == 2

    cuda_synchronize()
    t0 = time.time_ns()
    device = h1e.device

    if use_multi_psi:
        ansatz_extra = partial(ansatz_batch, func=ansatz.extra)
        ansatz = partial(ansatz_batch, func=ansatz.sample)
    else:
        ansatz = partial(ansatz_batch, func=ansatz)

    if FUSED_HIJ:
        # comb_x: (batch, comb, bra_len)
        comb_x, comb_hij = get_comb_hij_fused(x, h1e, h2e, sorb, nele, noa, nob)
    else:
        comb_x = get_comb_tensor(x, sorb, nele, noa, nob, False)[0]
    batch, n_comb, bra_len = tuple(comb_x.size())

    cuda_synchronize()
    # calculate matrix <x|H|x'>
    t1 = time.time_ns()
    if not FUSED_HIJ:
        comb_hij = get_hij_torch(x, comb_x, h1e, h2e, sorb, nele)
    if use_spin_raising:
        hij_spin = get_hij_torch(x, comb_x, h1e_spin, h2e_spin, sorb, nele)

    cuda_synchronize()
    t2 = time.time_ns()

    # n_sample = 1000
    stochastic = True if eps_sample > 0 else False
    semi_stochastic = True if eps > 0.0 else False
    if stochastic:
        if semi_stochastic:
            hij_abs = comb_hij.abs()
            _mask = hij_abs >= eps
            _index = torch.where(_mask.flatten())[0]
            hij = torch.where(_mask, 0, hij_abs)
        else:
            hij = comb_hij.abs()
        # sampling from p(m) , p(m) \propto |Hnm|
        # 1/N \sum_m' H[n,m'] psi[m'] / p[m']
        _prob = hij / hij.sum(1, keepdim=True)
        # (batch, n_Sample)
        _counts = torch.multinomial(_prob, eps_sample, replacement=True)
        # add index
        _counts += torch.arange(batch, device=device).reshape(-1, 1) * n_comb
        # unique counts
        _index1, _count = _counts.unique(sorted=True, return_counts=True)
        # H[n, m]/p[m'] N_m/N_sample
        _prob = _prob.flatten()
        comb_hij.view(-1)[_index1] = (_count / eps_sample) * comb_hij.flatten()[_index1] / _prob[_index1]
        # if use_spin_raising:
        #     hij_spin.view(-1)[_index1] = (_count / N_SAMPLE) * hij_spin.flatten()[_index1] / _prob[_index1]
        gt_eps_idx = _index1
        if semi_stochastic:
            gt_eps_idx = torch.cat([_index, _index1])
        del hij, _prob, _count, _counts
    else:
        # ignore x' when |<x|H|x'>| < eps
        comb_hij[..., 0] += eps  # ensure x is always selected when using S-S+
        gt_eps_idx = torch.where(comb_hij.reshape(-1).abs() >= eps)[0]
        comb_hij[..., 0] -= eps

    rate = gt_eps_idx.size(0) / comb_hij.reshape(-1).size(0) * 100
    s = f"N-sample: {eps_sample}, STOCHASTIC: {stochastic}, SEMI_STOCHASTIC: {semi_stochastic}, "
    s += f"reduce rate: {comb_hij.reshape(-1).size(0)} -> {gt_eps_idx.size(0)}, {rate:.2f} %"
    logger.debug(s)

    x = comb_x.reshape(-1, bra_len)[gt_eps_idx]
    psi_x1 = torch.zeros(batch * n_comb, dtype=dtype, device=device)
    psi_x1[gt_eps_idx] = Func(ansatz, x, WF_LUT, use_unique)
    psi_x1 = psi_x1.reshape(batch, n_comb)
    if use_multi_psi:
        f = torch.zeros(batch * n_comb, dtype=dtype, device=device)
        f[gt_eps_idx] = Func(ansatz_extra, x, None, use_unique).to(dtype)
        f = f.reshape(batch, n_comb)
        f_psi = psi_x1 * f * f[..., 0].reshape(-1, 1).conj() / extra_norm**2  # [nbatch, nSD]
    else:
        f_psi = psi_x1

    comb_hij = comb_hij.to(dtype.to_real())
    ratio = f_psi if return_hpsi else (f_psi.T / psi_x1[..., 0]).T
    eloc = (ratio * comb_hij).sum(-1)
    if use_spin_raising:
        hij_spin = hij_spin.to(dtype.to_real())
        sloc = (ratio * hij_spin).sum(-1)
    else:
        sloc = torch.zeros_like(eloc)

    cuda_synchronize()
    t3 = time.time_ns()
    delta0 = (t1 - t0) / 1.0e06
    delta1 = (t2 - t1) / 1.0e06
    delta2 = (t3 - t2) / 1.0e06
    logger.debug(
        f"comb_x/uint8_to_bit time: {delta0:.3E} ms, <i|H|j> time: {delta1:.3E} ms, "
        + f"nqs time: {delta2:.3E} ms"
    )
    del comb_hij, comb_x, gt_eps_idx

    return eloc.to(dtype), sloc.to(dtype), psi_x1[..., 0].to(dtype), (delta0, delta1, delta2)


def _only_sample_space(
    x: Tensor,
    h1e: Tensor,
    h2e: Tensor,
    ansatz: Callable[[Tensor], Tensor],
    ansatz_batch: Callable[[Callable], Tensor],
    sorb: int,
    nele: int,
    noa: int,
    nob: int,
    dtype=torch.double,
    use_spin_raising: bool = False,
    h1e_spin: Optional[Tensor] = None,
    h2e_spin: Optional[Tensor] = None,
    WF_LUT: Optional[WavefunctionLUT] = None,
    use_unique: bool = True,
    # eps: float = 1.0e-12,
    use_multi_psi: bool = False,
    extra_norm: Optional[Tensor] = None,
    index: tuple[int, int] = None,
    alpha: float = 2,
    return_hpsi: bool = False,
) -> tuple[Tensor, Tensor, Tensor, tuple[float, float, float]]:
    check_para(x)

    device = x.device
    dim: int = x.dim()
    assert dim == 2
    t0 = time.time_ns()

    batch = x.size(0)
    nSD = get_Num_SinglesDoubles(sorb, noa, nob) + 1
    n_sample = WF_LUT.bra_key.size(0)

    # XXX: reduce memory usage
    # memory usage: batch * n_comb_sd * (sorb - 1/64 + 1) / 8 / 2**20 MiB
    # maybe n_comb_sd * batch <= n_sample maybe be better
    is_complex: bool = dtype.is_complex
    _len = (sorb - 1) // 64 + 1
    alpha = max(alpha, 1)
    sd_le_sample = nSD * (2 + is_complex + _len) * alpha <= n_sample
    # sd_le_sample = False
    cuda_synchronize()
    t0 = time.time_ns()
    if FUSED_HIJ:
        comb_x, comb_hij = get_comb_hij_fused(x, h1e, h2e, sorb, nele, noa, nob)
    else:
        comb_x = get_comb_tensor(x, sorb, nele, noa, nob, False)[0]

    cuda_synchronize()
    t1 = time.time_ns()
    if not FUSED_HIJ:
        comb_hij = get_hij_torch(x, comb_x, h1e, h2e, sorb, nele)
    if use_spin_raising:
        hij_spin = get_hij_torch(x, comb_x, h1e_spin, h2e_spin, sorb, nele)

    cuda_synchronize()
    t2 = time.time_ns()

    bra_len = comb_x.size(2)
    x1 = comb_x.reshape(-1, bra_len)
    psi_x1 = torch.zeros(batch, nSD, device=device, dtype=WF_LUT.dtype)
    idx, _, value = WF_LUT.lookup(x1)
    psi_x1.view(-1)[idx] = value

    if use_multi_psi:
        ansatz_extra = partial(ansatz_batch, func=ansatz.extra)
        f = torch.zeros_like(psi_x1)
        f.view(-1)[idx] = Func(ansatz_extra, x1[idx], None, True)
        f_psi = psi_x1 * f * f[..., 0].reshape(-1, 1).conj() / extra_norm**2  # [nbatch, nSD]
    else:
        # <x|H|x'>psi(x')/psi(x)
        f_psi = psi_x1

    comb_hij = comb_hij.to(dtype.to_real())
    ratio = f_psi if return_hpsi else (f_psi.T / psi_x1[..., 0]).T
    eloc = (ratio * comb_hij).sum(-1)
    if use_spin_raising:
        hij_spin = hij_spin.to(dtype.to_real())
        sloc = (ratio * hij_spin).sum(-1)
    else:
        sloc = torch.zeros_like(eloc)
    # eloc = ((f_psi.T / psi_x1[..., 0]).T * comb_hij).sum(-1)
    # if use_spin_raising:
    #     sloc = ((f_psi.T / psi_x1[..., 0]).T * hij_spin).sum(-1)
    # else:

    # if use_multi_psi:
    #     raise NotImplementedError(f"Not implement in multi-psi")
    #     ansatz_extra = partial(ansatz_batch, func=ansatz.extra)

    # if sd_le_sample:
    #     # (batch, n_comb_sd, bra_len)
    #     comb_x = get_comb_tensor(x, sorb, nele, noa, nob, False)[0]
    # else:
    #     # (n_sample, bra_len)
    #     comb_x = WF_LUT.bra_key

    # t1 = time.time_ns()
    # # (batch, n_comb_sd) or (batch, n_sample)

    # if use_spin_raising:
    #     hij_spin = get_hij_torch(x, comb_x, h1e_spin, h2e_spin, sorb, nele)
    # comb_hij = get_hij_torch(x, comb_x, h1e, h2e, sorb, nele)

    # t2 = time.time_ns()
    # if sd_le_sample:
    #     bra_len = comb_x.size(2)
    #     psi_x1 = torch.zeros(batch * n_comb_sd, device=device, dtype=WF_LUT.dtype)
    #     lut_idx, lut_not_idx, lut_value = WF_LUT.lookup(comb_x.reshape(-1, bra_len))
    #     psi_x1[lut_idx] = lut_value
    #     psi_x1 = psi_x1.reshape(batch, n_comb_sd)

    #     # <x|H|x'>psi(x')/psi(x)
    #     # T1 = time.time_ns()
    #     # psi_x = psi_x1[..., 0].view(-1)
    #     # eloc1 = torch.sum(torch.div(psi_x1.T, psi_x).T * comb_hij, -1)  # (batch)
    #     # torch.cuda.synchronize()
    #     # T2 = time.time_ns()

    #     psi_x = psi_x1[..., 0].view(-1).clone()

    #     if use_multi_psi:
    #         x1 = unpackbits(comb_x.reshape(-1, bra_len), sorb)
    #         _psi = ansatz_extra(x1)
    #         # f(n).conj() Hnm * f(m) / extra_norm**2
    #         _psi = _psi.reshape(batch, -1)
    #         value = _psi * (_psi[:, 0].reshape(-1, 1).conj() / extra_norm**2)
    #         comb_hij = comb_hij * value
    #         if use_spin_raising:
    #             hij_spin = hij_spin * value

    #     if use_spin_raising:
    #         sloc = psi_x1.mul(hij_spin).sum(-1).divide(psi_x)
    #     eloc = psi_x1.mul_(comb_hij).sum(-1).divide_(psi_x)  # (nbatch)

    #     # torch.cuda.synchronize()
    #     # T3 = time.time_ns()
    #     # print(f"{(T2-T1)/1.0e6:.5f} ms, {(T3-T2)/1.0e6:.5f} ms")
    #     # print(torch.allclose(eloc, eloc1))

    #     # breakpoint()
    # else:
    #     sample_value = WF_LUT.wf_value
    #     psi_x = WF_LUT.index_value(*index)
    #     # not_idx, psi_x1 = WF_LUT.lookup(x)[1:]
    #     # assert torch.allclose(psi_x1, psi_x1)
    #     # WF_LUT coming from sampling x must been found in WF_LUT.
    #     # assert not_idx.size(0) == 0

    #     if WF_LUT.dtype == torch.complex128:
    #         value = torch.empty(batch * 2, device=device, dtype=torch.double)
    #         value[0::2] = torch.matmul(comb_hij, sample_value.real)  # Real-part
    #         value[1::2] = torch.matmul(comb_hij, sample_value.imag)  # Imag-part
    #         eloc = torch.view_as_complex(value.view(-1, 2)).div(psi_x)

    #         if use_spin_raising:
    #             value_spin = torch.empty(batch * 2, device=device, dtype=torch.double)
    #             value_spin[0::2] = torch.matmul(hij_spin, sample_value.real)  # Real-part
    #             value_spin[1::2] = torch.matmul(hij_spin, sample_value.imag)  # Imag-part
    #             sloc = torch.view_as_complex(value_spin.view(-1, 2)).div(psi_x)

    #     elif WF_LUT.dtype == torch.double:
    #         eloc = torch.matmul(comb_hij, sample_value).div(psi_x)
    #         # eloc = torch.einsum("ij, j, i ->i", comb_hij, sample_value, 1 / psi_x)

    #         if use_spin_raising:
    #             sloc = torch.matmul(hij_spin, sample_value).div(psi_x)
    #     else:
    #         raise NotImplementedError(f"Single/Complex-Single does not been supported")

    cuda_synchronize()
    t3 = time.time_ns()
    delta0 = (t1 - t0) / 1.0e06
    delta1 = (t2 - t1) / 1.0e06
    delta2 = (t3 - t2) / 1.0e06
    logger.debug(
        f"comb_x/uint8_to_bit time: {delta0:.3E} ms, <i|H|j> time: {delta1:.3E} ms, "
        + f"nqs time: {delta2:.3E} ms"
    )

    del comb_hij

    if use_spin_raising:
        del hij_spin

    if not use_spin_raising:
        sloc = torch.zeros_like(eloc)

    return eloc.to(dtype), sloc.to(dtype), psi_x1[..., 0].to(dtype), (delta0, delta1, delta2)


# Excited NQS
def excited_eloc(
    x: Tensor,
    h1e: Tensor,
    h2e: Tensor,
    ansatz: Callable[..., Tensor],
    ansatz_batch: Callable[[Callable], Tensor],
    sorb: int,
    nele: int,
    noa: int,
    nob: int,
    dtype=torch.double,
    use_spin_raising: bool = False,
    h1e_spin: Optional[Tensor] = None,
    h2e_spin: Optional[Tensor] = None,
    WF_LUT: Optional[WavefunctionLUT] = None,
    use_unique: bool = True,
    use_multi_psi: bool = False,
    extra_norm: Optional[Tensor] = None,
    fp_batch: int = None,
    func: Callable = None,
) -> tuple[Tensor, Tensor, Tensor, tuple[float, float, float]]:
    check_para(x)

    nbatch: int = x.shape[0]

    cuda_synchronize()
    t0 = time.time_ns()

    if WF_LUT is not None and not isinstance(WF_LUT, NESWavefunctionLUT):
        raise TypeError(
            "Excitedwavefunctions local energy expects NESWavefunctionLUT or None, "
            f"got {type(WF_LUT).__name__}"
        )

    def cal_Eloc(ansatz_, ansatz_batch_, x_: Tensor, single_wf_lut: WavefunctionLUT | None):
        return func(
            x_,
            h1e,
            h2e,
            ansatz_,
            ansatz_batch_,
            sorb,
            nele,
            noa,
            nob,
            dtype,
            use_spin_raising,
            h1e_spin,
            h2e_spin,
            single_wf_lut,
            use_unique,
            use_multi_psi,
            extra_norm,
        )

    def cal_HPsi(single_ansatz, x: Tensor, fp_batch: int):
        """
        Returns
        -------
            Matrices
            Psi = ⟨S1|𝜓1⟩ ⟨S1|𝜓2⟩ ... ⟨S1|𝜓K⟩
                  ⟨S2|𝜓1⟩ ⟨S2|𝜓2⟩ ... ⟨S2|𝜓K⟩
                  ...
                  ⟨SK|𝜓1⟩ ⟨SK|𝜓2⟩ ... ⟨SK|𝜓K⟩

            HPsi = ⟨S1|H|𝜓1⟩ ⟨S1|H|𝜓2⟩ ... ⟨S1|H|𝜓K⟩
                   ⟨S2|H|𝜓1⟩ ⟨S2|H|𝜓2⟩ ... ⟨S2|H|𝜓K⟩
                   ...
                   ⟨SK|H|𝜓1⟩ ⟨SK|H|𝜓2⟩ ... ⟨SK|H|𝜓K⟩

            And the matrix (S-S+)Psi is computed in the same way (replace H by S-S+).
        """
        K = len(single_ansatz)
        x = unpackbits(x, sorb).view(-1, K, sorb)
        Scols, Hcols, cols = [], [], []
        for j in range(0, K, 1):
            ansatz_ = single_ansatz[j]
            device = ansatz_.device
            dtype = ansatz_.dtype
            single_wf_lut = WF_LUT.single_lut(j) if WF_LUT is not None else None

            def _ansatz_batch(x: Tensor, func: Callable[[Tensor], Tensor]) -> Tensor:
                return ab(func, x, fp_batch, sorb, device, dtype)

            Scols_, Hcols_, cols_ = [], [], []
            for k in range(0, K, 1):
                eloc_single, sloc_single, psi_single = cal_Eloc(
                    ansatz_,
                    _ansatz_batch,
                    packbits(x[:, k, :].to(torch.uint8), sorb),
                    single_wf_lut,
                )[:3]
                cols_.append(psi_single)
                Hcols_.append(eloc_single * psi_single)
                Scols_.append(sloc_single * psi_single)
            cols.append(torch.stack(cols_, dim=1))
            Hcols.append(torch.stack(Hcols_, dim=1))
            Scols.append(torch.stack(Scols_, dim=1))
        Psi = torch.stack(cols, dim=2)  # (nbatch, K, K)
        HPsi = torch.stack(Hcols, dim=2)  # (nbatch, K, K)
        SPsi = torch.stack(Scols, dim=2)  # (nbatch, K, K)
        return Psi, HPsi, SPsi

    ansatz_single = ansatz.single_ansatz
    # K = len(ansatz_single)
    # Psi = cal_Psi(ansatz_single, x, fp_batch) # (nbatch, K, K)
    Psi, HPsi, SPsi = cal_HPsi(ansatz_single, x, fp_batch)  # (nbatch, K, K)
    # wf = torch.det(Psi)
    sign, vals = torch.linalg.slogdet(Psi)
    wf = sign * torch.exp(vals)
    cuda_synchronize()
    t1 = time.time_ns()

    # X(n) = Psi^{-1}HPsi
    Psi_inv = torch.linalg.inv(Psi)
    eloc = torch.einsum("nij,njk->nik", Psi_inv, HPsi)
    sloc = torch.einsum("nij,njk->nik", Psi_inv, SPsi)

    # or Solve Psi X(n) = H Psi
    # eloc = torch.linalg.solve(Psi, HPsi).to(ansatz.device)
    # sloc = torch.linalg.solve(Psi, SPsi).to(ansatz.device)

    return eloc.to(dtype), sloc.to(dtype), wf.to(dtype), (0.0, 0.0, (t1 - t0) / 1.0e06)


@dataclass
class PenaltyResult:
    samples: tuple[Tensor, ...]
    probs: tuple[Tensor, ...]
    n_samples: tuple[int | float, ...]
    eloc: tuple[Tensor, ...]
    qloc: tuple[Tensor, ...]
    Sloc: tuple[tuple[Tensor, ...], ...]
    S2loc: tuple[Tensor, ...]
    alpha_S2loc: tuple[Tensor, ...]
    e_mean: Tensor
    q_mean: Tensor
    S2_mean: Tensor
    alpha_S2_mean: Tensor
    S: Tensor
    S2: Tensor
    energy_weights: Tensor
    beta: Tensor
    loss: Tensor
    H: Tensor | None = None
    S_norm: Tensor | None = None
    e_diag: Tensor | None = None
    V: Tensor | None = None
    c: Tensor | None = None
    energy_loc: tuple[Tensor, ...] | None = None
    energy_sum: Tensor | None = None
    subspace_grad_loc: tuple[Tensor, ...] | None = None
    shared_weight: Tensor | None = None
    shared_psi: Tensor | None = None
    shared_hpsi: Tensor | None = None
    shared_qpsi: Tensor | None = None
    shared_norm: Tensor | None = None


@torch.no_grad()
def penalty_subspace(result: PenaltyResult, hpsi_ratio: tuple[Tensor, ...]) -> None:
    r"""Evaluate Tr(S^{-1} H) using the normalized matrix elements in the derivation.

    Sloc[k][:, l] = S_loc,kl(n) = Psi_l(n) / Psi_k(n).
    hpsi_ratio[k][:, l] = E_loc,l(n) S_loc,kl(n) = (H Psi_l)(n) / Psi_k(n).
    C[k, l] = sqrt(<Psi_k|Psi_k> / <Psi_l|Psi_l>).
    H_kl = C_kl <E_loc,l S_loc,kl>_k; S_kl = C_kl <S_loc,kl>_k.

    d Tr(S^{-1} H) = Tr(S^{-1} dH - S^{-1} H S^{-1} dS).
    After contracting matrix indices, the normalization terms cancel:
    -sum_l (S^{-1})_lk H_kl + sum_l (S^{-1} H S^{-1})_lk S_kl = 0.
    trace_grad_loc_k(n) = sum_l C_kl S_loc,kl(n)
        * [(S^{-1})_lk E_loc,l(n) - (S^{-1} H S^{-1})_lk].
    The energy gradient is 2 Re <O_kmu^* trace_grad_loc_k>_k, including both sides.
    Multiplication by O_kmu is performed later in Penalty_grad or Penalty_SR.
    """
    dtype = torch.complex128 if result.S.is_complex() else torch.float64
    Sloc = [torch.stack(row, dim=1).to(dtype) for row in result.Sloc]
    # norm_ratio[l] = <|Psi_l/Psi_0|^2>_0 = <Psi_l|Psi_l>/<Psi_0|Psi_0>.
    # Estimate all C_kl from this common reference rather than separately for each pair.
    if result.shared_norm is not None:
        norm_ratio = result.shared_norm / result.shared_norm[0]
    else:
        norm_ratio = (result.probs[0][:, None] * Sloc[0].abs().square()).sum(0)
        all_reduce_tensor(norm_ratio)
    if not torch.isfinite(norm_ratio).all() or (norm_ratio <= 0).any():
        raise ValueError("Subspace normalization is unresolved; increase samples or improve support")
    C_0 = norm_ratio.rsqrt()  # C_0l = sqrt(<Psi_0|Psi_0>/<Psi_l|Psi_l>)
    C = C_0[None, :] / C_0[:, None]  # C_kl = C_0l / C_0k
    S = result.S.to(dtype) * C
    if result.shared_weight is not None:
        scale = result.shared_norm.rsqrt()
        H = result.shared_psi.mH @ (result.shared_weight[:, None] * result.shared_hpsi)
        H = H * scale[:, None] * scale[None, :]
    else:
        H = (
            torch.stack([(p[:, None] * value.to(dtype)).sum(0) for p, value in zip(result.probs, hpsi_ratio)])
            * C
        )
    all_reduce_tensor(H)
    S, H = (S + S.mH) / 2, (H + H.mH) / 2
    if not torch.isfinite(S).all() or not torch.isfinite(H).all():
        raise ValueError("Nonfinite subspace H or S")
    S_eigenvalues = torch.linalg.eigvalsh(S)
    if S_eigenvalues[0] <= 1e-10 * S_eigenvalues[-1]:
        raise ValueError(f"Subspace S is singular/unresolved: eigenvalues={S_eigenvalues.tolist()}")
    L = torch.linalg.cholesky(S)  # S = L L^dagger
    eye = torch.eye(len(S), device=S.device, dtype=dtype)
    S_inv = torch.cholesky_solve(eye, L)
    S_inv_H_S_inv = S_inv @ H @ S_inv
    energy_loc, trace_grad_loc = [], []
    for k, (Sloc_kl, Eloc_l_Sloc_kl) in enumerate(zip(Sloc, hpsi_ratio)):
        # Column k gives the trace coefficients (S^{-1})_lk and (S^{-1} H S^{-1})_lk.
        trace_Eloc_k = (Eloc_l_Sloc_kl.to(dtype) * C[k] * S_inv[:, k]).sum(1)
        trace_grad_loc_k = trace_Eloc_k - (Sloc_kl * C[k] * S_inv_H_S_inv[:, k]).sum(1)
        # Zero in exact integration; remove the finite-sample normalization direction.
        mean_trace_grad_loc_k = (result.probs[k] * trace_grad_loc_k).sum()
        all_reduce_tensor(mean_trace_grad_loc_k)
        energy_loc.append(trace_Eloc_k.real)
        trace_grad_loc.append(trace_grad_loc_k - mean_trace_grad_loc_k)
    orthogonalizer = torch.linalg.solve_triangular(L.mH, eye, upper=True)
    H_orthogonal = orthogonalizer.mH @ H @ orthogonalizer
    e_diag, V_orthogonal = torch.linalg.eigh((H_orthogonal + H_orthogonal.mH) / 2)
    result.H, result.S_norm = H, S
    result.e_diag = e_diag.to(torch.complex128)
    result.V = (orthogonalizer @ V_orthogonal).to(torch.complex128)
    result.c = C_0[:, None] * result.V
    result.energy_sum = torch.linalg.solve(S, H).diagonal().sum().real
    result.energy_loc = tuple(energy_loc)
    result.subspace_grad_loc = tuple(trace_grad_loc)
    result.loss = result.energy_sum + result.beta * result.q_mean.real.sum() + result.alpha_S2_mean.sum()


def _sum_stats(
    values: tuple[Tensor, ...],
    result: PenaltyResult,
    shift: Tensor | float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    stats = [
        operator_statistics(value.real, prob, n_sample)
        for value, prob, n_sample in zip(values, result.probs, result.n_samples)
    ]
    mean = torch.stack([stat["mean"].real for stat in stats]).sum() + shift
    var = torch.stack([stat["var"].real for stat in stats]).sum()
    error = torch.sqrt(torch.stack([stat["se"].real.square() for stat in stats]).sum())
    return mean, error, var


@torch.no_grad()
def penalty_diagonalize(
    result: PenaltyResult,
    ecore: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:

    K = result.S.shape[0]  # number of states
    dtype = torch.complex128 if result.S.is_complex() else torch.float64

    H = torch.zeros_like(result.S, dtype=dtype)  # (K, K)
    Sloc2_mean = torch.zeros_like(result.S, dtype=torch.float64)  # (K, K)
    if getattr(result, "shared_weight", None) is not None:
        norm = result.shared_norm
        H = result.shared_psi.mH @ (result.shared_weight[:, None] * result.shared_hpsi)
        all_reduce_tensor(H)
        H = H / norm[:, None]
        C = (norm[:, None] / norm[None, :]).sqrt()
    else:
        for k in range(K):
            prob = result.probs[k].to(torch.float64)  # (Ns,)
            eloc = result.eloc[k].to(dtype)  # (Ns,) Eloc_k(n)
            Sloc = torch.stack(result.Sloc[k], dim=1).to(dtype)  # (Ns, K) Sloc_{kl}(n)
            H[k] = torch.einsum("n,nl->l", prob * eloc.conj(), Sloc)  # (K,)
            Sloc2_mean[k] = torch.einsum("n,nl->l", prob, Sloc.abs().square())  # (K,)

        # Rank-local probabilities already sum to one globally: do not average ranks.
        all_reduce_tensor([H, Sloc2_mean])
        C = Sloc2_mean.T.sqrt()  # (K, K)
    S = C * result.S.to(dtype)  # (K, K)
    H = C * H + ecore * S  # (K, K)
    energy, V = torch.linalg.eig(torch.linalg.solve(S, H))  # (K,), (K, K)
    order = torch.argsort(energy.real)  # (K,)
    energy, V = energy[order], V[:, order]  # (K,), (K, K)
    result.V = V  # (K, K), eigenvectors in the normalized-state basis
    # H and S use normalized states; convert eigenvectors back to raw amplitudes.
    # C[0, k] = sqrt(<Psi_0|Psi_0>/<Psi_k|Psi_k>); a common scale is immaterial.
    result.c = C[0, :, None] * V  # (K, K), current raw states -> eigenstates
    return H, S, energy


def log_penalty_result(
    result: PenaltyResult,
    prefix: str = "",
    ecore: float = 0.0,
) -> None:
    K = len(result.eloc)
    energy_loc = result.eloc if result.energy_loc is None else result.energy_loc
    e_stats = _sum_stats(energy_loc, result, K * ecore)
    q_stats = _sum_stats(result.qloc, result)
    S2_stats = _sum_stats(result.S2loc, result)
    loss_loc = tuple(
        weight * eloc.real + result.beta * qloc.real + alpha_S2loc.real
        for weight, eloc, qloc, alpha_S2loc in zip(
            result.energy_weights,
            energy_loc,
            result.qloc,
            result.alpha_S2loc,
        )
    )
    loss = _sum_stats(loss_loc, result, result.energy_weights.sum() * ecore)

    if get_rank() == 0:
        for i in range(K):
            logger.info(
                f"state {i} energy: {(result.e_mean[i] + ecore).real:.10f} Ha",
                master=True,
            )
        for i in range(K):
            logger.info(
                f"subspace root {i} eigenvalue: {(result.e_diag[i] + ecore).real:.10f} Ha",
                master=True,
            )
        if K > 1:
            pair_idx = torch.tril_indices(K, K, offset=-1, device=result.S2.device)
            pair_S2 = result.S2[pair_idx[0], pair_idx[1]].real
            max_flat = int(torch.argmax(pair_S2).item())
            max_i = int(pair_idx[0, max_flat].item())
            max_j = int(pair_idx[1, max_flat].item())
            S2_rows = ["[" + " ".join(f"{value.item():.6E}" for value in row) + "]" for row in result.S2.real]
            logger.info(
                "|S_ij|^2 matrix:\n" + "\n".join(S2_rows),
                master=True,
            )
            logger.info(
                "Penalty overlaps: "
                f"sum_(i>j) |S_ij|^2 = {pair_S2.sum().item():.6E}, "
                f"max |S_{max_i}{max_j}|^2 = {pair_S2[max_flat].item():.6E}, "
                f"sum alpha_ij|S_ij|^2 = {result.alpha_S2_mean.sum().item():.6E}",
                master=True,
            )
            if pair_S2.max() > 1.05 or pair_S2.min() < -0.05:
                logger.warning(
                    "Penalty overlap estimator is outside its physical [0, 1] range; "
                    "increase samples or improve mixing before increasing alpha further.",
                    master=True,
                )
        for name, stat in zip(("E", "Q", "S2", "L"), (e_stats, q_stats, S2_stats, loss)):
            mean, error, var = stat
            logger.info(
                f"<{prefix}{name}> = {mean.item():.9E} ± {error.item():.3E} " f"[σ² = {var.item():.3E}]",
                master=True,
            )

    if get_rank() == 0:
        S = result.S_norm
        H = result.H + ecore * S
        for name, matrix in (("H matrix (Ha)", H), ("S matrix", S)):
            rows = ["[" + " ".join(f"{value:.8E}" for value in row) + "]" for row in matrix.tolist()]
            logger.info(f"Penalty {name}:\n" + "\n".join(rows), master=True)
        for name, matrix in (("real", result.V.real), ("imag", result.V.imag)):
            rows = ["[" + " ".join(f"{value:.8E}" for value in row) + "]" for row in matrix.tolist()]
            logger.info(f"Penalty eigenvectors V {name}:\n" + "\n".join(rows), master=True)
        logger.info(f"Penalty eigenvectors max |Im(V)|: {result.V.imag.abs().max().item():.8E}", master=True)


@torch.no_grad()
def Penalty_loc(
    samples: tuple[Tensor, ...],
    probs: tuple[Tensor, ...],
    h1e: Tensor,
    h2e: Tensor,
    ansatz: Callable[..., Tensor],
    sorb: int,
    nele: int,
    noa: int,
    nob: int,
    eloc_param,
    n_samples: Optional[tuple[int | float, ...]] = None,
    WF_LUT: Optional[tuple[Optional[WavefunctionLUT], ...]] = None,
    use_spin_raising: bool = False,
    h1e_spin: Optional[Tensor] = None,
    h2e_spin: Optional[Tensor] = None,
    dtype: torch.dtype = torch.double,
    MM1: Tensor | float = 0.0,
) -> PenaltyResult:
    r"""
    Calculate:
        L = sum_i (E_i + beta Q_i) + sum_{i<j} alpha_ij |S_ij|^2,
        S_loc,ij(n) = Psi_j(n) / Psi_i(n),
        S_ij = sum_n p_i(n) S_loc,ij(n),
        |S_ij|^2 = S_ij S_ji.
    """
    model = _unwrap_compiled_module(ansatz)
    K = model.K
    use_1sample = getattr(model, "use_1sample", False)
    exact = n_samples is not None and all(count == float("inf") for count in n_samples)
    use_amplitude = use_1sample or exact
    if not (len(samples) == len(probs) == K):
        raise ValueError(f"Penalty_loc needs {K} sample and probability tensors")
    if use_amplitude and any(
        (sample is not samples[0] and not torch.equal(sample, samples[0]))
        or (use_1sample and prob is not probs[0] and not torch.equal(prob, probs[0]))
        for sample, prob in zip(samples, probs)
    ):
        raise ValueError(
            "Exact penalty needs common configurations; use_1sample also needs common probabilities"
        )

    if WF_LUT is None:
        WF_LUT = (None,) * K
    if n_samples is None:
        count = []
        for sample in samples:
            n = torch.tensor(sample.size(0), device=sample.device)
            all_reduce_tensor(n)
            count.append(int(n.item()))
        n_samples = tuple(count)

    device = samples[0].device
    real_dtype = torch.empty((), device=device, dtype=dtype).real.dtype
    alpha = model.alpha.to(device=device, dtype=real_dtype)
    beta = model.beta.to(device=device, dtype=real_dtype)
    energy_weights = model.energy_weights.to(device=device, dtype=real_dtype)
    MM1 = torch.as_tensor(MM1, device=device, dtype=real_dtype)
    if MM1.ndim == 0:
        MM1 = MM1.repeat(K)

    prob_sum = torch.stack([prob.sum().to(real_dtype) for prob in probs])
    all_reduce_tensor(prob_sum)
    if not torch.allclose(prob_sum, torch.ones_like(prob_sum)):
        raise ValueError(f"Penalty probabilities do not sum to one: {prob_sum.tolist()}")

    reduce_psi = eloc_param.method == ElocMethod.REDUCE
    sample_space = eloc_param.method == ElocMethod.SAMPLE_SPACE
    if eloc_param.method not in (ElocMethod.SIMPLE, ElocMethod.REDUCE, ElocMethod.SAMPLE_SPACE):
        raise NotImplementedError(f"Penalty local energy does not support {eloc_param.method}")
    use_subspace = getattr(model, "use_subspace", False)
    if use_subspace and eloc_param.method != ElocMethod.SIMPLE:
        raise NotImplementedError("use_subspace=True currently requires ElocMethod.SIMPLE for full Hpsi")

    def cal_eloc(wf, sample, lut):
        dim = sample.size(0)
        batch = dim if eloc_param.batch == -1 else eloc_param.batch
        spin = use_spin_raising and h1e_spin is not None and h2e_spin is not None

        def wf_batch(x, func):
            return ab(func, x, eloc_param.fp_batch, sorb, device, dtype)

        eloc_lst, qloc_lst, psi_lst = [], [], []
        for begin in range(0, dim, batch):
            end = min(begin + batch, dim)
            x = sample[begin:end]
            eloc, qloc, psi, _ = local_energy(
                x,
                h1e,
                h2e,
                wf,
                wf_batch,
                sorb,
                nele,
                noa,
                nob,
                dtype=dtype,
                fp_batch=eloc_param.fp_batch,
                use_spin_raising=False if reduce_psi else spin,
                h1e_spin=h1e_spin,
                h2e_spin=h2e_spin,
                WF_LUT=lut,
                use_unique=eloc_param.use_unique,
                reduce_psi=reduce_psi,
                eps=eloc_param.eps,
                eps_sample=eloc_param.eps_sample,
                use_sample_space=sample_space,
                index=(begin, end),
                alpha=1.5,
                return_hpsi=use_amplitude,
            )
            if reduce_psi and spin:
                qloc = local_energy(
                    x,
                    h1e_spin,
                    h2e_spin,
                    wf,
                    wf_batch,
                    sorb,
                    nele,
                    noa,
                    nob,
                    dtype=dtype,
                    fp_batch=eloc_param.fp_batch,
                    use_unique=eloc_param.use_unique,
                    reduce_psi=True,
                    eps=eloc_param.eps,
                    alpha=1.5,
                    return_hpsi=use_amplitude,
                )[0]
            eloc_lst.append(eloc)
            qloc_lst.append(qloc)
            psi_lst.append(psi)
        return torch.cat(eloc_lst), torch.cat(qloc_lst), torch.cat(psi_lst)

    states = (
        [model.get_state(k) for k in range(K)] if getattr(model, "use_diag", False) else model.single_ansatz
    )
    eloc, qloc, psi = [], [], []
    hpsi, qpsi = [], []
    for i in range(K):
        e, q, value = cal_eloc(states[i], samples[i], WF_LUT[i])
        if not use_amplitude and torch.any(value == 0):
            raise ZeroDivisionError(f"psi_{i} is zero on its own sample")
        if use_amplitude:
            hpsi.append(e)
            qpsi.append(q + MM1[i] * value)
            denominator = torch.where(value != 0, value, torch.ones_like(value))
            e = torch.where(value != 0, e / denominator, torch.zeros_like(e))
            q = torch.where(value != 0, q / denominator, torch.zeros_like(q))
        eloc.append(e)
        # local_energy returns S^-S^+; Q_loc,i is the local S^2 value.
        qloc.append(q + MM1[i])
        psi.append(value)

    shared_weight = shared_psi = shared_hpsi = shared_qpsi = shared_norm = None
    if use_amplitude:
        shared_psi = torch.stack(psi, dim=1)
        shared_hpsi = torch.stack(hpsi, dim=1)
        shared_qpsi = torch.stack(qpsi, dim=1)
        if exact:
            # Full enumeration has counting measure: q/rho is a constant that cancels.
            shared_weight = torch.ones_like(probs[0], dtype=real_dtype)
        else:
            density = shared_psi.abs().square().sum(1)
            if not torch.isfinite(density).all() or ((density == 0) & (probs[0] != 0)).any():
                raise ValueError("Nonfinite or zero penalty envelope on a configuration with nonzero weight")
            shared_weight = probs[0] / torch.where(density > 0, density, torch.ones_like(density))
        shared_norm = (shared_weight[:, None] * shared_psi.abs().square()).sum(0)
        all_reduce_tensor(shared_norm)
        if not torch.isfinite(shared_norm).all() or (shared_norm <= 0).any():
            raise ValueError(f"Unresolved common-envelope state norms: {shared_norm.tolist()}")
        state_probs = shared_weight[:, None] * shared_psi.abs().square() / shared_norm
        probs = tuple(state_probs[:, i] for i in range(K))

    if use_amplitude:
        e_mean = (shared_weight[:, None] * shared_psi.conj() * shared_hpsi).sum(0) / shared_norm
        q_mean = (shared_weight[:, None] * shared_psi.conj() * shared_qpsi).sum(0) / shared_norm
    else:
        e_mean = torch.stack([torch.sum(p.to(dtype) * e) for p, e in zip(probs, eloc)])
        q_mean = torch.stack([torch.sum(p.to(dtype) * q) for p, q in zip(probs, qloc)])
    all_reduce_tensor(e_mean)
    all_reduce_tensor(q_mean)

    # Current-step Eq. (17) coefficients, shared by the loss and both gradient modes.
    if isinstance(getattr(model, "alpha_schedule", None), AdaptiveAlpha):
        model.alpha.copy_(model.alpha_schedule.observe(e_mean, tuple(eloc), probs))
        alpha = model.alpha.to(device=device, dtype=real_dtype)
        logger.info(f"Penalty adaptive alpha (current batch): {alpha.tolist()}", master=True)

    # S_loc,ij(n) = Psi_j(n) / Psi_i(n).
    Sloc = [[None for _ in range(K)] for _ in range(K)]
    S = torch.zeros((K, K), device=device, dtype=dtype)
    for i in range(K):
        for j in range(K):
            if i == j:
                Sloc[i][j] = torch.ones_like(psi[i])
            else:
                value = (
                    psi[j]
                    if use_amplitude
                    else ab(states[j], samples[i], eloc_param.fp_batch, sorb, device, dtype).reshape(-1)
                )
                denominator = (
                    torch.where(psi[i] != 0, psi[i], torch.ones_like(psi[i])) if use_amplitude else psi[i]
                )
                Sloc[i][j] = torch.where(psi[i] != 0, value / denominator, torch.zeros_like(value))
            if use_amplitude:
                S[i, j] = (shared_weight * psi[i].conj() * psi[j]).sum() / shared_norm[i]
            else:
                S[i, j] = torch.sum(probs[i].to(dtype) * Sloc[i][j])
    all_reduce_tensor(S)
    S2 = (S * S.T).real

    # S2loc_i(n) = sum_{j<i} S_ji S_loc,ij(n).
    # Only the higher state Psi_i receives the overlap gradient.
    S2loc = []
    alpha_S2loc = []
    S2_mean = torch.zeros(K, device=device, dtype=real_dtype)
    alpha_S2_mean = torch.zeros(K, device=device, dtype=real_dtype)
    for i in range(K):
        value = torch.zeros_like(psi[i])
        alpha_value = torch.zeros_like(psi[i])
        for j in range(i):
            value += S[j, i] * Sloc[i][j]
            alpha_value += alpha[i, j] * S[j, i] * Sloc[i][j]
            S2_mean[i] += S2[i, j]
            alpha_S2_mean[i] += alpha[i, j] * S2[i, j]
        S2loc.append(value)
        alpha_S2loc.append(alpha_value)

    loss = torch.dot(energy_weights, e_mean.real) + beta * q_mean.real.sum() + alpha_S2_mean.sum()
    result = PenaltyResult(
        samples=tuple(unpackbits(sample, sorb) for sample in samples),
        probs=probs,
        n_samples=n_samples,
        eloc=tuple(eloc),
        qloc=tuple(qloc),
        Sloc=tuple(tuple(row) for row in Sloc),
        S2loc=tuple(S2loc),
        alpha_S2loc=tuple(alpha_S2loc),
        e_mean=e_mean,
        q_mean=q_mean,
        S2_mean=S2_mean,
        alpha_S2_mean=alpha_S2_mean,
        S=S,
        S2=S2,
        energy_weights=energy_weights,
        beta=beta,
        loss=loss,
        shared_weight=shared_weight,
        shared_psi=shared_psi,
        shared_hpsi=shared_hpsi,
        shared_qpsi=shared_qpsi,
        shared_norm=shared_norm,
    )
    if use_subspace:
        if use_amplitude:
            ratios = tuple(
                shared_hpsi / torch.where(psi[i] != 0, psi[i], torch.ones_like(psi[i]))[:, None]
                for i in range(K)
            )
            penalty_subspace(result, ratios)
            return result
        # Evaluate Hpsi directly, avoiding division by psi_j at its nodes on another state's samples.
        hpsi_ratio = []
        for i, sample in enumerate(samples):
            rows = []
            batch = sample.size(0) if eloc_param.batch == -1 else eloc_param.batch
            for begin in range(0, sample.size(0), batch):
                x = sample[begin : begin + batch]
                if FUSED_HIJ:
                    comb, hij = get_comb_hij_fused(x, h1e, h2e, sorb, nele, noa, nob)
                else:
                    comb, _ = get_comb_tensor(x, sorb, nele, noa, nob, False)
                    hij = get_hij_torch(x, comb, h1e, h2e, sorb, nele)
                columns = []
                for j, state in enumerate(states):
                    wf = partial(ab, state, batch=eloc_param.fp_batch, sorb=sorb, device=device, dtype=dtype)
                    values = Func(wf, comb.reshape(-1, comb.shape[-1]), WF_LUT[j], eloc_param.use_unique)
                    hp = (values.reshape_as(hij) * hij).sum(1)
                    columns.append(hp / psi[i][begin : begin + len(x)])
                rows.append(torch.stack(columns, dim=1))
            hpsi_ratio.append(torch.cat(rows))
        penalty_subspace(result, tuple(hpsi_ratio))
    else:
        result.H, result.S_norm, result.e_diag = penalty_diagonalize(result)
    return result
