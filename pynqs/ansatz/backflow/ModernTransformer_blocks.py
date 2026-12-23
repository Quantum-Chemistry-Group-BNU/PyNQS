from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .NN_blocks import ActivationName, activation_dict, onv_to_matrix
from .Transformer_blocks import _PositionwiseLinear as _LegacyPositionwiseLinear

__all__ = ["ModernTransformer"]

_NormName = Literal["rmsnorm", "layernorm"]
_FFNName = Literal["swiglu", "geglu"]
_PositionEncodingName = Literal["learned", "learned_rope"]


class _PositionwiseLinear(_LegacyPositionwiseLinear):
    def reset_parameters(self) -> None:
        bound = 1 / math.sqrt(self.weight.shape[1])
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)


def _make_norm(
    name: _NormName,
    size: int,
    eps: float,
    dtype: torch.dtype,
    device: torch.device | str,
) -> nn.Module:
    factory_kwargs = {"dtype": dtype, "device": device}
    if name == "rmsnorm":
        return nn.RMSNorm(size, eps=eps, **factory_kwargs)
    return nn.LayerNorm(size, eps=eps, bias=False, **factory_kwargs)


class _GatedFeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_size: int,
        kind: _FFNName,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        super().__init__()
        factory_kwargs = {"dtype": dtype, "device": device}
        self.gate_proj = nn.Linear(d_model, hidden_size, bias=False, **factory_kwargs)
        self.up_proj = nn.Linear(d_model, hidden_size, bias=False, **factory_kwargs)
        self.down_proj = nn.Linear(hidden_size, d_model, bias=False, **factory_kwargs)
        self.kind = kind

    def forward(self, x: Tensor) -> Tensor:
        gate = self.gate_proj(x)
        gate = F.silu(gate) if self.kind == "swiglu" else F.gelu(gate, approximate="tanh")
        return self.down_proj(gate * self.up_proj(x))


class _ModernSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        block_size: int,
        qk_norm: bool,
        use_rope: bool,
        norm_eps: float,
        rope_base: float,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if use_rope and self.head_dim % 2:
            raise ValueError(f"RoPE requires an even head dimension, got {self.head_dim}")

        factory_kwargs = {"dtype": dtype, "device": device}
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False, **factory_kwargs)
        self.out_proj = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps, **factory_kwargs) if qk_norm else None
        self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps, **factory_kwargs) if qk_norm else None

        if use_rope:
            rope_dtype = torch.float64 if dtype == torch.float64 else torch.float32
            positions = torch.arange(block_size, dtype=rope_dtype, device=device)
            frequencies = 1.0 / (
                rope_base
                ** (torch.arange(0, self.head_dim, 2, dtype=rope_dtype, device=device) / self.head_dim)
            )
            angles = torch.outer(positions, frequencies)
            self.register_buffer("rope_cos", angles.cos().to(dtype), persistent=False)
            self.register_buffer("rope_sin", angles.sin().to(dtype), persistent=False)
        else:
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)

    @staticmethod
    def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        cos = cos.view(1, 1, cos.shape[0], cos.shape[1])
        sin = sin.view(1, 1, sin.shape[0], sin.shape[1])
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, x: Tensor) -> Tensor:
        batch, sequence, d_model = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.rope_cos is not None:
            q = self._apply_rope(q, self.rope_cos[:sequence], self.rope_sin[:sequence])
            k = self._apply_rope(k, self.rope_cos[:sequence], self.rope_sin[:sequence])

        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(batch, sequence, d_model)
        return self.out_proj(y)


class _ModernTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        block_size: int,
        hidden_size: int,
        norm: _NormName,
        ffn: _FFNName,
        qk_norm: bool,
        use_rope: bool,
        norm_eps: float,
        rope_base: float,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        super().__init__()
        self.attn_norm = _make_norm(norm, d_model, norm_eps, dtype, device)
        self.attn = _ModernSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            block_size=block_size,
            qk_norm=qk_norm,
            use_rope=use_rope,
            norm_eps=norm_eps,
            rope_base=rope_base,
            dtype=dtype,
            device=device,
        )
        self.ffn_norm = _make_norm(norm, d_model, norm_eps, dtype, device)
        self.ffn = _GatedFeedForward(d_model, hidden_size, ffn, dtype, device)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class _ModernTransformerEncoder(nn.Module):
    def __init__(
        self,
        block_size: int,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        hidden_size: int,
        norm: _NormName,
        ffn: _FFNName,
        qk_norm: bool,
        use_rope: bool,
        norm_eps: float,
        rope_base: float,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size
        factory_kwargs = {"dtype": dtype, "device": device}
        self.embedding = nn.Embedding(vocab_size * block_size, d_model, **factory_kwargs)
        self.blocks = nn.ModuleList(
            [
                _ModernTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    block_size=block_size,
                    hidden_size=hidden_size,
                    norm=norm,
                    ffn=ffn,
                    qk_norm=qk_norm,
                    use_rope=use_rope,
                    norm_eps=norm_eps,
                    rope_base=rope_base,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = _make_norm(norm, d_model, norm_eps, dtype, device)
        self.apply(self._init_weights)

        residual_std = 0.02 / math.sqrt(2 * n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: Tensor) -> Tensor:
        _, sequence = idx.shape
        if sequence > self.block_size:
            raise ValueError(f"Cannot forward sequence of length {sequence}, block size is {self.block_size}")
        positions = torch.arange(sequence, dtype=torch.long, device=idx.device)
        x = self.embedding(idx + positions * self.vocab_size)
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)

    def get_num_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class ModernTransformer(onv_to_matrix):
    """Modern bidirectional Transformer NN block for NNBF.

    The default encoder combines Pre-RMSNorm, SwiGLU, a final RMSNorm, fused
    QKV projections, depth-scaled residual initialization, and PyTorch SDPA.
    It intentionally remains non-causal: NNBF orbitals depend on the complete
    occupation vector. Learned orbital/state identity is retained in every
    positional mode; ``position_encoding="learned_rope"`` additionally rotates
    Q/K. ``qk_norm=True`` applies per-head RMSNorm and retains SDPA's standard
    attention scaling.

    ``norm``, ``ffn``, ``position_encoding``, and ``qk_norm`` expose the small
    set of credible alternatives. Decoder arguments retain the existing
    :class:`Transformer` NN-block contract. ``spin_adapted=True`` expects the
    spatial occupations produced by ``SAAM_NNBF`` or ``SP_NNBF``; it is not a
    drop-in mode for ordinary ``NNBF``.
    """

    def __init__(
        self,
        nqubits: int,
        nele: int,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        decode_layers: int = 2,
        hidden_activation: ActivationName = "silu",
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
        n_det: int = 2,
        positionwise_decoder_hidden: bool = False,
        positionwise_decoder_output: bool = True,
        spin_adapted: bool = False,
        *,
        norm: _NormName = "rmsnorm",
        ffn: _FFNName = "swiglu",
        ffn_multiplier: float = 8 / 3,
        position_encoding: _PositionEncodingName = "learned",
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
        rope_base: float = 10_000.0,
    ) -> None:
        if not dtype.is_floating_point or dtype.is_complex:
            raise TypeError(f"ModernTransformer requires a real floating dtype, got {dtype}")
        if nqubits <= 0 or nele <= 0 or n_det <= 0:
            raise ValueError(f"nqubits, nele, and n_det must be positive, got {nqubits}, {nele}, {n_det}")
        max_nele = 2 * nqubits if spin_adapted else nqubits
        if nele > max_nele:
            raise ValueError(f"nele={nele} exceeds the maximum {max_nele} for nqubits={nqubits}")
        if not spin_adapted and nqubits % 2:
            raise ValueError(f"ModernTransformer requires even nqubits for spin pairs, got {nqubits}")
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be positive and divisible by n_heads={n_heads}")
        if n_layers <= 0 or decode_layers < 0:
            raise ValueError(
                f"n_layers must be positive and decode_layers non-negative, got {n_layers}, {decode_layers}"
            )
        if norm not in ("rmsnorm", "layernorm"):
            raise ValueError(f"Unknown norm={norm!r}; expected 'rmsnorm' or 'layernorm'")
        if ffn not in ("swiglu", "geglu"):
            raise ValueError(f"Unknown ffn={ffn!r}; expected 'swiglu' or 'geglu'")
        if position_encoding not in ("learned", "learned_rope"):
            raise ValueError(
                f"Unknown position_encoding={position_encoding!r}; expected 'learned' or 'learned_rope'"
            )
        hidden_activation = hidden_activation.lower()
        if hidden_activation not in activation_dict or hidden_activation == "glu":
            raise ValueError(
                f"Unsupported decoder activation={hidden_activation!r}; use relu, silu, gelu, sigmoid, or tanh"
            )
        if (
            not all(math.isfinite(value) for value in (ffn_multiplier, norm_eps, rope_base))
            or ffn_multiplier <= 0
            or norm_eps <= 0
            or rope_base <= 0
        ):
            raise ValueError("ffn_multiplier, norm_eps, and rope_base must be finite and positive")

        super().__init__(
            nqubits=nqubits,
            shape_output=(n_det, nqubits, nele),
            dtype=dtype,
            device=device,
        )

        block_size = nqubits if spin_adapted else nqubits // 2
        vocab_size = 3 if spin_adapted else 4
        output_size = nele * n_det if spin_adapted else 2 * nele * n_det
        hidden_size = max(1, round(d_model * ffn_multiplier))

        self.nele = nele
        self.n_det = n_det
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.decode_layers = decode_layers
        self.hidden_activation_name = hidden_activation
        self.positionwise_decoder_hidden = positionwise_decoder_hidden
        self.positionwise_decoder_output = positionwise_decoder_output
        self.spin_adapted = spin_adapted
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.norm_name = norm
        self.ffn_name = ffn
        self.ffn_multiplier = ffn_multiplier
        self.ffn_hidden_size = hidden_size
        self.position_encoding = position_encoding
        self.qk_norm = qk_norm
        self.norm_eps = norm_eps
        self.rope_base = rope_base

        self.amp_layers = _ModernTransformerEncoder(
            block_size=block_size,
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            hidden_size=hidden_size,
            norm=norm,
            ffn=ffn,
            qk_norm=qk_norm,
            use_rope=position_encoding == "learned_rope",
            norm_eps=norm_eps,
            rope_base=rope_base,
            dtype=dtype,
            device=device,
        )

        linear = _PositionwiseLinear if positionwise_decoder_hidden else nn.Linear
        self.decoder = nn.ModuleList(
            [linear(d_model, d_model, block_size, **self.factory_kwargs) for _ in range(decode_layers)]
            if positionwise_decoder_hidden
            else [linear(d_model, d_model, **self.factory_kwargs) for _ in range(decode_layers)]
        )
        self.to_orb = (
            _PositionwiseLinear(d_model, output_size, block_size, **self.factory_kwargs)
            if positionwise_decoder_output
            else nn.Linear(d_model, output_size, **self.factory_kwargs)
        )
        self.hidden_activation = activation_dict[hidden_activation]()

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() == 1:
            x = x.view(1, x.shape[-1])
        if x.dim() != 2 or x.shape[-1] != self.nqubits:
            raise ValueError(f"Expected input shape (batch, {self.nqubits}), got {tuple(x.shape)}")

        n_batch = x.shape[0]
        x = x.to(self.dtype)
        encoded = self.amp_layers(self.state_to_int(x).long())
        for linear in self.decoder:
            encoded = self.hidden_activation(linear(encoded))

        orbitals = self.to_orb(encoded)
        return orbitals.view(n_batch, self.nqubits, self.n_det, self.nele).transpose(1, 2)

    @torch.no_grad()
    def state_to_int(self, x: Tensor, value: int = -1) -> Tensor:
        """Map spin-orbital pairs to four tokens, or spin-adapted occupations to three."""
        x = x.masked_fill(x == value, 0).long()
        if self.spin_adapted:
            return (x + 2) // 2
        return x[:, ::2] + 2 * x[:, 1::2]

    def extra_repr(self) -> str:
        return (
            f"nqubits={self.nqubits}, nele={self.nele}, n_det={self.n_det}, "
            f"d_model={self.d_model}, n_layers={self.n_layers}, n_heads={self.n_heads}, "
            f"decode_layers={self.decode_layers}, norm={self.norm_name}, ffn={self.ffn_name}, "
            f"ffn_hidden_size={self.ffn_hidden_size}, position_encoding={self.position_encoding}, "
            f"qk_norm={self.qk_norm}, hidden_activation={self.hidden_activation_name}, "
            f"positionwise_decoder_hidden={self.positionwise_decoder_hidden}, "
            f"positionwise_decoder_output={self.positionwise_decoder_output}, "
            f"spin_adapted={self.spin_adapted}, vocab_size={self.vocab_size}\n"
            f"params: amplitude={self.amp_layers.get_num_params()}"
        )

    def get_num_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _self_check() -> None:
    torch.manual_seed(0)
    cases = (
        ({}, torch.tensor([[0, 1, 1, 0, 1, 1]], dtype=torch.float64), (1, 1, 6, 2)),
        (
            {
                "norm": "layernorm",
                "ffn": "geglu",
                "position_encoding": "learned_rope",
                "qk_norm": True,
            },
            torch.tensor([[0, 1, 1, 0, 1, 1]], dtype=torch.float64),
            (1, 1, 6, 2),
        ),
        (
            {"nqubits": 3, "spin_adapted": True},
            torch.tensor([[-2, 0, 2]], dtype=torch.float64),
            (1, 1, 3, 2),
        ),
    )
    for options, x, expected_shape in cases:
        model_options = dict(
            nqubits=6,
            nele=2,
            d_model=8,
            n_layers=1,
            n_heads=2,
            decode_layers=1,
            n_det=1,
        )
        model_options.update(options)
        model = ModernTransformer(**model_options)
        y = model(x)
        assert y.shape == expected_shape and torch.isfinite(y).all()
        y.square().mean().backward()
        assert all(
            parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters()
        )


if __name__ == "__main__":
    _self_check()
