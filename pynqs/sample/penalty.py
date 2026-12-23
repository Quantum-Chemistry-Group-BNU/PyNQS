"""Independent or common-envelope sampling for penalty excited-state VMC."""

from __future__ import annotations

import math
from copy import deepcopy

import torch
from loguru import logger
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP

from pynqs.ansatz import Penaltywavefunctions
from pynqs.distributed import all_reduce_tensor, get_rank
from pynqs.utils.enums import SampleMethod
from pynqs.utils.hamiltonian import ElectronInfo
from pynqs.utils.lut import WavefunctionLUT
from pynqs.utils.public_function import ansatz_batch, diff_rank_seed
from pynqs.utils.pyscf_helper.operator import spin_raising

from .base import ExactParams, MCMCParams
from .exact import ExactSampler
from .metropolis import MCMCSampler
from .sampler import SampleParams


class PenaltySampler:
    """Run ordinary samplers for the states, or one for their common envelope."""

    def __init__(
        self,
        nqs: DDP | Penaltywavefunctions,
        ele_info: ElectronInfo,
        sample_params: SampleParams,
        use_spin_raising: bool = False,
        only_sample: bool = False,
    ) -> None:
        if sample_params.use_pool_sampling:
            raise NotImplementedError("PenaltySampler does not support pool sampling")

        model = nqs.module if isinstance(nqs, DDP) else nqs
        if not isinstance(model, Penaltywavefunctions):
            raise TypeError("PenaltySampler requires Penaltywavefunctions")

        self.rank = get_rank()
        self.model = model
        self.K = model.K
        self.use_1sample = model.use_1sample
        self.ele_info = ele_info

        self.sorb = ele_info.sorb
        self.nele = ele_info.nele
        self.noa = ele_info.noa
        self.nob = ele_info.nob
        self.h1e = ele_info.h1e
        self.h2e = ele_info.h2e
        self.ecore = ele_info.ecore
        self.ci_space = ele_info.ci_space
        self.device = self.h1e.device
        self.fci_size = math.comb(self.sorb // 2, self.noa) * math.comb(self.sorb // 2, self.nob)

        if (model.nqubits, model.nele) != (self.sorb, self.nele):
            raise ValueError("Penaltywavefunctions does not match ElectronInfo")
        if model.alpha.device != self.device:
            raise ValueError("Penaltywavefunctions and ElectronInfo must use the same device")

        self.eloc_param = sample_params.eloc_params
        self.use_LUT = self.eloc_param.use_LUT
        self.use_multi_psi = False
        self.use_spin_raising = use_spin_raising
        self.exact = sample_params.method_sample in (SampleMethod.EXACT, "Exact")
        self.seed = sample_params.seed

        if sample_params.method_sample in (SampleMethod.MCMC, "MCMC"):
            if not isinstance(sample_params.params, MCMCParams):
                raise TypeError("MCMC sampling requires MCMCParams")
            sampler_type = MCMCSampler
        elif self.exact:
            if not isinstance(sample_params.params, ExactParams):
                raise TypeError("Exact sampling requires ExactParams")
            sampler_type = ExactSampler
        else:
            raise NotImplementedError("PenaltySampler supports only MCMC and Exact sampling")

        if self.use_1sample:
            if self.exact and sample_params.params.alpha != 2.0:
                raise ValueError("use_1sample=True requires ExactParams.alpha=2.0")
            if not self.exact and sample_params.params.gamma not in (None, 2.0 - sample_params.params.alpha):
                raise ValueError("use_1sample=True requires MCMC gamma=None or gamma=2-alpha")
        n_samplers = 1 if self.use_1sample else self.K
        self.seeds = tuple((self.seed + k * 1000003) % (1 << 32) for k in range(n_samplers))
        if not self.exact:
            self.seeds = tuple(diff_rank_seed(seed, rank=self.rank) for seed in self.seeds)

        self.SamplerState = tuple(
            sampler_type(
                model.sample if self.use_1sample else model.get_state(k),
                deepcopy(sample_params.params),
                self.fci_size,
                self.sorb,
                self.nele,
                self.noa,
                self.nob,
                self.use_LUT,
                self.device,
                NES_K=1,
            )
            for k in range(n_samplers)
        )

        self.h1e_spin = None
        self.h2e_spin = None
        if self.use_spin_raising:
            self.h1e_spin, self.h2e_spin = spin_raising(self.sorb, c1=1.0)
            self.h1e_spin = self.h1e_spin.to(self.device)
            self.h2e_spin = self.h2e_spin.to(self.device)

        self.WF_LUT = None
        if self.rank == 0:
            logger.info(f"Penalty sample-seeds: {self.seeds}", master=True)

    @torch.no_grad()
    def run(self, epoch: int) -> tuple[
        tuple[Tensor, ...],
        tuple[Tensor, ...],
        tuple[WavefunctionLUT | None, ...],
        tuple[int | float, ...],
    ]:
        states = []
        probs = []
        wf_luts = []
        n_samples = []

        for i, (sampler, seed) in enumerate(zip(self.SamplerState, self.seeds)):
            if self.rank == 0:
                label = "common penalty envelope" if self.use_1sample else f"state [{i}]"
                logger.info(f"===== Sampling {label} =====", master=True)
            state, count, prob, wf_lut = sampler.run(epoch, seed)

            states.append(state)
            probs.append(prob)
            wf_luts.append(wf_lut)
            if self.exact:
                n_samples.append(float("inf"))
            else:
                n_sample = count.sum()
                all_reduce_tensor(n_sample)
                n_samples.append(int(n_sample.item()))

        if self.use_1sample:
            # Penalty_loc converts the envelope probabilities to state-specific weights.
            states = states * self.K
            probs = probs * self.K
            n_samples = n_samples * self.K
            envelope_lut = wf_luts[0]
            wf_luts = [None] * self.K
            if envelope_lut is not None:
                for k in range(self.K):
                    value = ansatz_batch(
                        self.model.get_state(k),
                        envelope_lut.bra_key,
                        self.SamplerState[0].params.fp_batch,
                        self.sorb,
                        self.device,
                        self.SamplerState[0].dtype,
                    )
                    wf_luts[k] = WavefunctionLUT(
                        envelope_lut.bra_key, value, self.sorb, self.device, sort=False
                    )
        self.WF_LUT = tuple(wf_luts)
        return tuple(states), tuple(probs), self.WF_LUT, tuple(n_samples)

    def __repr__(self) -> str:
        name = "Exact" if self.exact else "MCMC"
        return (
            f"PenaltySampler(K={self.K}, method={name}, use_1sample={self.use_1sample}, seeds={self.seeds})"
        )
