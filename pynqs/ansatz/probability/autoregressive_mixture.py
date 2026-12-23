from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from pynqs.ansatz.rnn.rnn import RNNWavefunction

from .base import AuxiliaryProbabilityModel


class AutoregressiveMixture(AuxiliaryProbabilityModel):
    """Fixed equal mixture of two normalized real-GRU distributions."""

    def __init__(
        self,
        sorb: int,
        nele: int,
        num_hiddens: int = 64,
        num_layers: int = 1,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if sorb <= 0 or sorb % 2 != 0:
            raise ValueError(f"sorb must be a positive even integer, got {sorb}")
        if nele <= 0 or nele % 2 != 0 or nele > sorb:
            raise ValueError(f"nele must be positive, even, and no larger than sorb, got {nele}")

        self.sorb = int(sorb)
        self.nele = int(nele)
        self.device = torch.device(device)
        self.experts = nn.ModuleList(
            [
                RNNWavefunction(
                    nqubits=self.sorb,
                    nele=self.nele,
                    num_hiddens=num_hiddens,
                    num_layers=num_layers,
                    num_labels=2,
                    rnn_type="real",
                    symmetry=True,
                    device=self.device,
                    use_unique=False,
                    nn_type="GRU",
                )
                for _ in range(2)
            ]
        )
        self.register_buffer(
            "_component_log_weights",
            torch.full((2,), -math.log(2.0), dtype=torch.float64, device=self.device),
        )
        self._last_component_counts = (0, 0)

    @property
    def n_components(self) -> int:
        return len(self.experts)

    @property
    def component_log_weights(self) -> Tensor:
        return self._component_log_weights

    @property
    def last_component_counts(self) -> tuple[int, ...]:
        return self._last_component_counts

    def component_log_prob(self, state_01: Tensor) -> Tensor:
        if state_01.dim() != 2 or state_01.size(1) != self.sorb:
            raise ValueError(f"state_01 must have shape (batch, {self.sorb}), got {tuple(state_01.shape)}")
        return torch.stack([2.0 * expert(state_01).abs().log() for expert in self.experts])

    @torch.no_grad()
    def sample(self, n_sample: int, seed: int | None = None) -> tuple[Tensor, Tensor]:
        if n_sample <= 0:
            raise ValueError(f"n_sample must be positive, got {n_sample}")

        cuda_devices: list[int] = []
        if self.device.type == "cuda":
            cuda_devices = [torch.cuda.current_device() if self.device.index is None else self.device.index]

        with torch.random.fork_rng(devices=cuda_devices):
            if seed is not None:
                torch.manual_seed(int(seed))
                if self.device.type == "cuda":
                    torch.cuda.manual_seed(int(seed))
            selected = torch.randint(self.n_components, (n_sample,), device=self.device)
            component_counts = torch.bincount(selected, minlength=self.n_components)
            sampled = [
                expert.ar_sampling(int(count.item()))[:2]
                for expert, count in zip(self.experts, component_counts)
                if count.item() > 0
            ]

        self._last_component_counts = tuple(int(value) for value in component_counts.tolist())
        state = torch.cat([item[0] for item in sampled], dim=0)
        counts = torch.cat([item[1] for item in sampled], dim=0)
        state, inverse = torch.unique(state, dim=0, return_inverse=True)
        merged_counts = torch.zeros(state.size(0), dtype=counts.dtype, device=counts.device)
        merged_counts.scatter_add_(0, inverse, counts)
        return state, merged_counts
