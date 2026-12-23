from __future__ import annotations

import torch
from torch import Tensor

from pynqs.libs.C_extension import get_comb_hij_fused, unpackbits


class HamiltonianAwareProposal:
    returns_log_q_fix = True

    def __init__(
        self,
        h1e: Tensor,
        h2e: Tensor,
        *,
        sorb: int,
        nele: int,
        noa: int,
        nob: int,
        weight_floor: float = 0.0,
    ) -> None:
        self.h1e = h1e
        self.h2e = h2e
        self.sorb = sorb
        self.nele = nele
        self.noa = noa
        self.nob = nob
        self.weight_floor = weight_floor

    def _hamiltonian_on(self, device: torch.device) -> tuple[Tensor, Tensor]:
        if self.h1e.device != device:
            self.h1e = self.h1e.to(device)
            self.h2e = self.h2e.to(device)
        return self.h1e, self.h2e

    def _candidate_weights(self, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        h1e, h2e = self._hamiltonian_on(state.device)
        comb_x, hij = get_comb_hij_fused(state, h1e, h2e, self.sorb, self.nele, self.noa, self.nob)
        valid = ~(comb_x == state[:, None, :]).all(dim=-1)
        weights = hij.abs().to(torch.float64)
        if self.weight_floor > 0.0:
            weights = weights.clamp_min(self.weight_floor)
        weights = weights.masked_fill(~valid, 0.0)

        total = weights.sum(dim=1)
        zero = total <= 0
        if torch.any(zero):
            weights = torch.where(zero[:, None], valid.to(weights.dtype), weights)
            total = weights.sum(dim=1)
        if torch.any(total <= 0):
            raise ValueError("HamiltonianAwareProposal found no off-diagonal candidates")
        return comb_x, weights, total

    def __call__(self, state: Tensor, *, gen: torch.Generator = None) -> tuple[Tensor, Tensor, Tensor]:
        comb_x, weights, total = self._candidate_weights(state)
        idx = torch.multinomial(weights, 1, generator=gen).squeeze(1)
        batch_idx = torch.arange(state.shape[0], device=state.device)
        next_state = comb_x[batch_idx, idx]
        _, _, reverse_total = self._candidate_weights(next_state)
        log_q_fix = torch.log(total) - torch.log(reverse_total)
        return unpackbits(next_state, self.sorb), next_state, log_q_fix
