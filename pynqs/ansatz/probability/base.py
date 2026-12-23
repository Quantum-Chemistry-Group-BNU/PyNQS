from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class AuxiliaryProbabilityModel(nn.Module, ABC):
    """Normalized auxiliary density with a direct rank-local sampler."""

    sorb: int
    nele: int

    @property
    @abstractmethod
    def n_components(self) -> int:
        """Number of normalized components used by the marginal density."""

    @property
    @abstractmethod
    def component_log_weights(self) -> Tensor:
        """Normalized component log weights with shape ``(n_components,)``."""

    @property
    @abstractmethod
    def last_component_counts(self) -> tuple[int, ...]:
        """Raw component allocations from the most recent ``sample()`` call."""

    @abstractmethod
    def component_log_prob(self, state_01: Tensor) -> Tensor:
        """Return component log densities with shape ``(n_components, batch)``."""

    @abstractmethod
    def sample(self, n_sample: int, seed: int | None = None) -> tuple[Tensor, Tensor]:
        """Return rank-local unique 0/1 states and positive int64 multiplicities."""

    def marginal_log_prob(self, component_log_prob: Tensor) -> Tensor:
        log_weights = self.component_log_weights
        if component_log_prob.dim() != 2 or component_log_prob.size(0) != self.n_components:
            raise ValueError(
                "component_log_prob must have shape "
                f"({self.n_components}, batch), got {tuple(component_log_prob.shape)}"
            )
        if log_weights.shape != (self.n_components,):
            raise ValueError(
                f"component_log_weights must have shape ({self.n_components},), "
                f"got {tuple(log_weights.shape)}"
            )
        return torch.logsumexp(component_log_prob + log_weights[:, None], dim=0)

    def forward(self, state_01: Tensor) -> Tensor:
        return self.marginal_log_prob(self.component_log_prob(state_01))
