from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pynqs.ansatz.transformer.decoder import DecoderWaveFunction

from .base import AuxiliaryProbabilityModel


class _SingleComponentProbabilityModel(AuxiliaryProbabilityModel):
    def __init__(self, sorb: int, nele: int, device: torch.device | str) -> None:
        super().__init__()
        if sorb <= 0 or sorb % 2 != 0:
            raise ValueError(f"sorb must be a positive even integer, got {sorb}")
        if nele <= 0 or nele % 2 != 0 or nele > sorb:
            raise ValueError(f"nele must be positive, even, and no larger than sorb, got {nele}")

        self.sorb = int(sorb)
        self.nele = int(nele)
        self.device = torch.device(device)
        self.register_buffer(
            "_component_log_weights", torch.zeros(1, dtype=torch.float64, device=self.device)
        )
        self._last_component_counts = (0,)

    def _apply(self, fn):
        super()._apply(fn)
        self.device = self._component_log_weights.device
        decoder = getattr(self, "decoder", None)
        if decoder is not None:
            decoder.device = self.device
            decoder.dtype = self._component_log_weights.dtype
            decoder.factory_kwargs = {
                "device": self.device,
                "dtype": self._component_log_weights.dtype,
            }
        return self

    @property
    def n_components(self) -> int:
        return 1

    @property
    def component_log_weights(self) -> Tensor:
        return self._component_log_weights

    @property
    def last_component_counts(self) -> tuple[int, ...]:
        return self._last_component_counts

    def _validate_state(self, state_01: Tensor) -> None:
        if state_01.dim() != 2 or state_01.size(1) != self.sorb:
            raise ValueError(f"state_01 must have shape (batch, {self.sorb}), got {tuple(state_01.shape)}")
        if not bool(torch.logical_or(state_01 == 0, state_01 == 1).all().item()):
            raise ValueError("state_01 must contain only zero/one occupations")

    def _rng_devices(self) -> list[int]:
        if self.device.type != "cuda":
            return []
        return [torch.cuda.current_device() if self.device.index is None else self.device.index]

    def _seed_rng(self, seed: int | None) -> None:
        if seed is None:
            return
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed(int(seed))

    def _finish_sample(self, state: Tensor, counts: Tensor, n_sample: int) -> tuple[Tensor, Tensor]:
        self._last_component_counts = (n_sample,)
        return state.to(torch.int64), counts.to(torch.int64)


class AutoregressiveTransformer(_SingleComponentProbabilityModel):
    """Normalized causal-Transformer proposal in the fixed spin sector.

    The proposal architecture follows Neural Importance Resampling
    (arXiv:2507.20510). The implementation reuses PyNQS's four-state orbital
    decoder, whose GPT backbone is adapted from OpenAI GPT-2/HuggingFace and
    nanoGPT (https://github.com/karpathy/nanoGPT).
    """

    def __init__(
        self,
        sorb: int,
        nele: int,
        d_model: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.0,
        use_kv_cache: bool = True,
        min_batch: int = -1,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(sorb=sorb, nele=nele, device=device)
        if d_model <= 0 or n_layers <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(
                "d_model, n_layers, and n_heads must be positive and d_model must be divisible by n_heads"
            )
        if dropout != 0.0:
            raise ValueError("dropout must be zero so sample() and component_log_prob() define one density")
        if min_batch == 0 or min_batch < -1:
            raise ValueError(f"min_batch must be -1 or positive, got {min_batch}")

        self.min_batch = int(min_batch)
        self.decoder = DecoderWaveFunction(
            sorb=self.sorb,
            nele=self.nele,
            use_symmetry=True,
            wf_type="real",
            device=str(self.device),
            ar_sites=2,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            use_kv_cache=use_kv_cache,
            dtype=torch.float64,
            norm_method=0,
        )
        self.to(device=self.device, dtype=torch.float64)

    def component_log_prob(self, state_01: Tensor) -> Tensor:
        self._validate_state(state_01)
        return self.decoder.forward_log_prob(state_01).unsqueeze(0)

    @torch.no_grad()
    def sample(self, n_sample: int, seed: int | None = None) -> tuple[Tensor, Tensor]:
        if n_sample <= 0:
            raise ValueError(f"n_sample must be positive, got {n_sample}")
        with torch.random.fork_rng(devices=self._rng_devices()):
            self._seed_rng(seed)
            state, counts = self.decoder.ar_sampling(n_sample, min_batch=self.min_batch)[:2]
        return self._finish_sample(state, counts, n_sample)


class _MaskedLinear(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        mask: Tensor,
        device: torch.device,
    ) -> None:
        super().__init__(in_features, out_features, device=device, dtype=torch.float64)
        if mask.shape != self.weight.shape:
            raise ValueError(f"mask has shape {tuple(mask.shape)}, expected {tuple(self.weight.shape)}")
        self.register_buffer("mask", mask.to(device=device, dtype=torch.float64))

    def forward(self, inputs: Tensor) -> Tensor:
        return F.linear(inputs, self.weight * self.mask, self.bias)


class _MaskedResidualBlock(nn.Module):
    def __init__(self, features: int, mask: Tensor, device: torch.device) -> None:
        super().__init__()
        self.linear_1 = _MaskedLinear(features, features, mask, device)
        self.linear_2 = _MaskedLinear(features, features, mask, device)
        self.activation = nn.SiLU()

    def forward(self, inputs: Tensor) -> Tensor:
        residual = self.linear_1(self.activation(inputs))
        residual = self.linear_2(self.activation(residual))
        return inputs + residual


class AutoregressiveResNet(_SingleComponentProbabilityModel):
    """Normalized ResMADE proposal over four-state spatial-orbital tokens.

    The masked residual construction follows ``MaskedResidualBlock`` in
    bayesiains/nflows (https://github.com/bayesiains/nflows), while the fixed
    electron-number masking follows the public NAQS quantum-chemistry design
    (https://github.com/tomdbar/naqs-for-quantum-chemistry).
    """

    def __init__(
        self,
        sorb: int,
        nele: int,
        hidden_features: int = 256,
        n_blocks: int = 4,
        sample_batch_size: int = 1024,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(sorb=sorb, nele=nele, device=device)
        if hidden_features <= 0 or n_blocks <= 0:
            raise ValueError(
                f"hidden_features and n_blocks must be positive, got {hidden_features} and {n_blocks}"
            )
        if sample_batch_size <= 0:
            raise ValueError(f"sample_batch_size must be positive, got {sample_batch_size}")

        self.n_orbitals = self.sorb // 2
        self.target_alpha = self.nele // 2
        self.target_beta = self.nele // 2
        self.sample_batch_size = int(sample_batch_size)

        input_degrees = torch.arange(1, self.n_orbitals + 1).repeat_interleave(4)
        if self.n_orbitals == 1:
            hidden_degrees = torch.zeros(hidden_features, dtype=torch.int64)
        else:
            hidden_degrees = torch.arange(hidden_features) % (self.n_orbitals - 1) + 1
        output_degrees = torch.arange(1, self.n_orbitals + 1).repeat_interleave(4)

        input_mask = input_degrees.unsqueeze(0) <= hidden_degrees.unsqueeze(1)
        hidden_mask = hidden_degrees.unsqueeze(0) <= hidden_degrees.unsqueeze(1)
        output_mask = hidden_degrees.unsqueeze(0) < output_degrees.unsqueeze(1)

        self.input_layer = _MaskedLinear(4 * self.n_orbitals, hidden_features, input_mask, self.device)
        self.blocks = nn.ModuleList(
            [_MaskedResidualBlock(hidden_features, hidden_mask, self.device) for _ in range(n_blocks)]
        )
        self.output_layer = _MaskedLinear(
            hidden_features,
            4 * self.n_orbitals,
            output_mask,
            self.device,
        )
        self.activation = nn.SiLU()
        self.to(device=self.device, dtype=torch.float64)

    @staticmethod
    def _state_to_tokens(state_01: Tensor) -> Tensor:
        state = state_01.to(torch.int64)
        return state[:, ::2] + 2 * state[:, 1::2]

    @staticmethod
    def _tokens_to_state(tokens: Tensor) -> Tensor:
        state = torch.empty(
            tokens.size(0),
            2 * tokens.size(1),
            dtype=torch.int64,
            device=tokens.device,
        )
        state[:, ::2] = tokens.remainder(2)
        state[:, 1::2] = torch.div(tokens, 2, rounding_mode="floor")
        return state

    def _logits(self, tokens: Tensor) -> Tensor:
        inputs = F.one_hot(tokens, num_classes=4).reshape(tokens.size(0), -1).to(torch.float64)
        hidden = self.activation(self.input_layer(inputs))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output_layer(self.activation(hidden)).reshape(tokens.size(0), self.n_orbitals, 4)

    def _valid_token_mask(self, tokens: Tensor) -> Tensor:
        alpha = tokens.remainder(2)
        beta = torch.div(tokens, 2, rounding_mode="floor")
        alpha_before = alpha.cumsum(dim=1) - alpha
        beta_before = beta.cumsum(dim=1) - beta

        candidate_alpha = torch.tensor([0, 1, 0, 1], device=tokens.device)
        candidate_beta = torch.tensor([0, 0, 1, 1], device=tokens.device)
        remaining = self.n_orbitals - torch.arange(self.n_orbitals, device=tokens.device) - 1
        next_alpha = alpha_before.unsqueeze(-1) + candidate_alpha
        next_beta = beta_before.unsqueeze(-1) + candidate_beta
        return (
            (next_alpha <= self.target_alpha)
            & (next_beta <= self.target_beta)
            & (next_alpha + remaining[:, None] >= self.target_alpha)
            & (next_beta + remaining[:, None] >= self.target_beta)
        )

    def component_log_prob(self, state_01: Tensor) -> Tensor:
        self._validate_state(state_01)
        tokens = self._state_to_tokens(state_01)
        valid = self._valid_token_mask(tokens)
        no_valid_token = ~valid.any(dim=-1)
        safe_valid = valid.clone()
        safe_valid[..., 0] |= no_valid_token
        conditional = F.log_softmax(self._logits(tokens).masked_fill(~safe_valid, -torch.inf), dim=-1)
        selected = conditional.gather(2, tokens.unsqueeze(-1)).squeeze(-1)
        selected_is_valid = valid.gather(2, tokens.unsqueeze(-1)).squeeze(-1).all(dim=1)
        log_prob = selected.sum(dim=1)
        log_prob = torch.where(selected_is_valid, log_prob, torch.full_like(log_prob, -torch.inf))
        return log_prob.unsqueeze(0)

    @torch.no_grad()
    def _sample_batch(self, n_sample: int) -> Tensor:
        tokens = torch.zeros(n_sample, self.n_orbitals, dtype=torch.int64, device=self.device)
        candidate_alpha = torch.tensor([0, 1, 0, 1], device=self.device)
        candidate_beta = torch.tensor([0, 0, 1, 1], device=self.device)
        alpha_count = torch.zeros(n_sample, dtype=torch.int64, device=self.device)
        beta_count = torch.zeros(n_sample, dtype=torch.int64, device=self.device)
        for orbital in range(self.n_orbitals):
            remaining = self.n_orbitals - orbital - 1
            next_alpha = alpha_count[:, None] + candidate_alpha
            next_beta = beta_count[:, None] + candidate_beta
            valid = (
                (next_alpha <= self.target_alpha)
                & (next_beta <= self.target_beta)
                & (next_alpha + remaining >= self.target_alpha)
                & (next_beta + remaining >= self.target_beta)
            )
            logits = self._logits(tokens)[:, orbital].masked_fill(~valid, -torch.inf)
            selected = torch.multinomial(logits.softmax(dim=-1), num_samples=1).squeeze(1)
            tokens[:, orbital] = selected
            alpha_count += selected.remainder(2)
            beta_count += torch.div(selected, 2, rounding_mode="floor")
        return self._tokens_to_state(tokens)

    @torch.no_grad()
    def sample(self, n_sample: int, seed: int | None = None) -> tuple[Tensor, Tensor]:
        if n_sample <= 0:
            raise ValueError(f"n_sample must be positive, got {n_sample}")

        with torch.random.fork_rng(devices=self._rng_devices()):
            self._seed_rng(seed)
            batches = [
                self._sample_batch(min(self.sample_batch_size, n_sample - begin))
                for begin in range(0, n_sample, self.sample_batch_size)
            ]
            state, counts = torch.unique(torch.cat(batches), dim=0, return_counts=True)
        return self._finish_sample(state, counts, n_sample)


__all__ = ["AutoregressiveTransformer", "AutoregressiveResNet"]
