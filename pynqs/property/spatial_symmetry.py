"""Exact and sampled spatial fractions of frozen NQS models (CPU)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from math import comb
from pathlib import Path

import torch
from torch import Tensor, nn

from pynqs.energy.flip import Func
from pynqs.libs.C_extension import packbits, unpackbits
from pynqs.distributed import get_world_size
from pynqs.sample.base import MCMCParams, default_reweight_func
from pynqs.sample.metropolis import MCMCSampler
from pynqs.sample.rule import SD_flip_no_compile
from pynqs.utils.lut import WavefunctionLUT
from pynqs.utils.public_function import ansatz_batch, get_special_space, sign_IaIb2ONV
from pynqs.utils.spatial_projector import (
    spatial_group_data,
    project_ci,
    projection_fractions,
    spatial_permutation_preimage,
    validate_spatial_rotations,
)


@dataclass(frozen=True)
class SpatialWeights:
    labels: tuple[str, ...]
    fractions: Tensor
    expectation_residual: float
    completeness_residual: float
    column_sum_residual: float


@dataclass(frozen=True)
class NQSSpatialAnalysis:
    epoch: int | None
    ci: Tensor
    norm_squared: Tensor
    groups: dict[str, SpatialWeights]


@dataclass(frozen=True)
class SampledSpatialWeights:
    labels: tuple[str, ...]
    fractions: Tensor
    stderr: Tensor
    block_estimates: Tensor
    n_samples: int


def _basis_map(ci_space: Tensor, norb: int, n_alpha: int, n_beta: int) -> tuple[Tensor, Tensor, Tensor]:
    if norb <= 0 or not (0 <= n_alpha <= norb and 0 <= n_beta <= norb):
        raise ValueError(f"Invalid orbital/electron counts: {norb}, {n_alpha}, {n_beta}")
    size = comb(norb, n_alpha) * comb(norb, n_beta)
    packed_len = ((2 * norb + 63) // 64) * 8
    if ci_space.dtype != torch.uint8 or ci_space.device.type != "cpu":
        raise ValueError("ci_space must be a packed torch.uint8 CPU tensor")
    if tuple(ci_space.shape) != (size, packed_len):
        raise ValueError(f"Expected complete packed space {(size, packed_len)}, got {tuple(ci_space.shape)}")
    bits = unpackbits(ci_space.contiguous(), 2 * norb)
    alpha, beta = bits[:, ::2], bits[:, 1::2]
    if not torch.all((bits == 0) | (bits == 1)):
        raise ValueError("unpackbits must return 0/1 occupations")
    if not torch.all(alpha.sum(1) == n_alpha) or not torch.all(beta.sum(1) == n_beta):
        raise ValueError(f"Every configuration must contain {n_alpha} alpha and {n_beta} beta electrons")
    # Existing generator follows PySCF alpha/beta CI order; LUT maps input ONVs to it.
    canonical = get_special_space(2 * norb, 2 * norb, n_alpha, n_beta, device="cpu")
    lut = WavefunctionLUT(ci_space, torch.arange(size), 2 * norb, device="cpu")
    _, missing, order = lut.lookup(canonical)
    if missing.numel():
        raise ValueError("ci_space has duplicate configurations or is not complete")
    phase = torch.from_numpy(sign_IaIb2ONV(bits[order], 2 * norb)).to(torch.long)
    return bits, order, phase


def _nqs_amplitudes(model: nn.Module, packed: Tensor, sorb: int, fp_batch: int) -> Tensor:
    """Keep NQS boundary checks; delegate unpacking and batching to ansatz_batch."""

    def forward(bits: Tensor) -> Tensor:
        values = model(bits)
        if not isinstance(values, Tensor) or values.shape not in ((len(bits),), (len(bits), 1)):
            raise ValueError("Model must return one raw amplitude per ONV")
        if values.device.type != "cpu" or not (values.is_floating_point() or values.is_complex()):
            raise ValueError("Model amplitudes must be floating-point or complex CPU tensors")
        if not torch.isfinite(values).all():
            raise ValueError("NQS returned nonfinite amplitudes")
        return values.reshape(-1)

    return ansatz_batch(forward, packed, fp_batch, sorb, torch.device("cpu"), dtype=None)


def interleaved_to_ci(amplitudes: Tensor, ci_space: Tensor, norb: int, n_alpha: int, n_beta: int) -> Tensor:
    """Reorder arbitrary complete packed ONVs and include the fermionic sign.

    amplitudes ends in the incoming configuration axis; leading axes are kept.
    The result ends in PySCF's alpha-first/beta-second CI axes.
    """
    _, order, phase = _basis_map(ci_space, norb, n_alpha, n_beta)
    if amplitudes.device.type != "cpu" or amplitudes.ndim < 1 or amplitudes.shape[-1] != len(order):
        raise ValueError("amplitudes must be on CPU and end in the complete configuration axis")
    if (
        not (amplitudes.is_floating_point() or amplitudes.is_complex())
        or not torch.isfinite(amplitudes).all()
    ):
        raise ValueError("amplitudes must contain finite floating-point or complex values")
    return (amplitudes[..., order] * phase).reshape(
        *amplitudes.shape[:-1], comb(norb, n_alpha), comb(norb, n_beta)
    )


@torch.no_grad()
def evaluate_nqs_ci(
    models: Sequence[nn.Module],
    ci_space: Tensor,
    norb: int,
    n_alpha: int,
    n_beta: int,
    *,
    fp_batch: int = 256,
) -> Tensor:
    """Evaluate raw NQS amplitudes; no sampler, spin projection or rediag."""
    if not models or fp_batch <= 0:
        raise ValueError("Provide at least one model and a positive fp_batch")
    _, order, phase = _basis_map(ci_space, norb, n_alpha, n_beta)
    waves = []
    for model in models:
        if any(t.device.type != "cpu" for t in (*model.parameters(), *model.buffers())):
            raise ValueError("Complete-CI NQS analysis currently requires CPU models")
        model.eval().requires_grad_(False)
        waves.append(_nqs_amplitudes(model, ci_space, 2 * norb, fp_batch))
    amplitudes = torch.stack(waves)
    ci = (amplitudes[:, order] * phase).reshape(len(models), comb(norb, n_alpha), comb(norb, n_beta))
    norm = ci.abs().square().sum((-2, -1))
    if not torch.isfinite(norm).all() or torch.any(norm <= 0):
        raise ValueError("NQS branch has zero or nonfinite complete-CI norm")
    return ci


def load_nqs_models(
    checkpoint: str | Path, model_factory: Callable[[], nn.Module], state_prefixes: tuple[str, ...]
) -> tuple[list[nn.Module], int | None]:
    """Strictly restore all branches, including buffers, without optimizer state."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or not isinstance(saved.get("model"), dict):
        raise ValueError("Expected a PyNQS Torch checkpoint with a 'model' state_dict")
    state = {key.removeprefix("module."): value for key, value in saved["model"].items()}
    if len(state) != len(saved["model"]):
        raise ValueError("Checkpoint has colliding DDP/non-DDP parameter names")
    prefixes = tuple(prefix.removeprefix("module.") for prefix in state_prefixes)
    if not prefixes or any(
        a.startswith(b) or b.startswith(a) for i, a in enumerate(prefixes) for b in prefixes[:i]
    ):
        raise ValueError("state_prefixes must be nonempty, distinct and non-overlapping")
    models, consumed = [], set()
    for prefix in prefixes:
        selected = {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}
        if not selected:
            raise ValueError(f"No checkpoint parameters matched prefix {prefix!r}")
        model = model_factory()
        model.load_state_dict(selected, strict=True)
        model.eval().requires_grad_(False)
        models.append(model)
        consumed.update(key for key in state if key.startswith(prefix))
    if consumed != set(state):
        raise ValueError(f"Unmatched checkpoint model keys: {sorted(set(state) - consumed)}")
    epoch = saved.get("epoch")
    if epoch is not None and not isinstance(epoch, int):
        raise ValueError(f"Checkpoint epoch must be an integer, got {epoch!r}")
    return models, epoch


@torch.no_grad()
def spatial_weights(ci: Tensor, rotations: Tensor, n_alpha: int, n_beta: int, group: str) -> SpatialWeights:
    """Use the existing CI projector, with diagnostics evaluated at unit norm."""
    norm = ci.abs().square().sum((-2, -1))
    if not torch.isfinite(norm).all() or torch.any(norm <= 0):
        raise ValueError("Cannot project a zero-norm or nonfinite branch")
    normalized = ci / norm.sqrt()[..., None, None]
    projected = project_ci(normalized, rotations, n_alpha, n_beta, group)
    fractions = projection_fractions(normalized, projected)
    expectations = (normalized.conj()[None] * projected).sum((-2, -1))
    residuals = (
        (expectations - fractions).abs().max().item(),
        (projected.sum(0) - normalized).abs().max().item(),
        (fractions.sum(0) - 1).abs().max().item(),
    )
    tolerance = max(1.0e-10, 100 * torch.finfo(ci.real.dtype).eps)
    if max(residuals) > tolerance or fractions.min() < -tolerance or fractions.max() > 1 + tolerance:
        raise ValueError(f"{group} projection failed norm/completeness checks: {residuals}")
    return SpatialWeights(spatial_group_data(group)[1], fractions, *residuals)


@torch.no_grad()
def spatial_projector_ratios(
    model: nn.Module,
    occupations: Tensor,
    rotations: Tensor,
    group: str,
    *,
    fp_batch: int = 256,
    WF_LUT: WavefunctionLUT | None = None,
) -> Tensor:
    r"""(P_Gamma psi)(n)/psi(n), using occupied spin-orbital subdeterminants.

    shortcut: sampled projection supports monomial orbital rotations; dense
    rotations need a determinant-minor contraction and are supported by exact.
    """
    if fp_batch <= 0 or rotations.device.type != "cpu" or occupations.device.type != "cpu":
        raise ValueError("Provide CPU occupations/rotations and a positive fp_batch")
    _, _, weights = spatial_group_data(group)
    if rotations.ndim != 3 or len(rotations) != weights.shape[1]:
        raise ValueError(f"{group}: expected {weights.shape[1]} orbital rotations")
    model.eval().requires_grad_(False)
    transformed, overlaps = zip(*(spatial_permutation_preimage(occupations, r) for r in rotations))
    sorb = 2 * rotations.shape[-1]
    packed = packbits(torch.cat((occupations, *transformed)).to(torch.uint8), sorb)
    forward = partial(_nqs_amplitudes, model, sorb=sorb, fp_batch=fp_batch)
    # Reuse sampled amplitudes; evaluate only unique ONVs missing from the LUT.
    values = Func(forward, packed, WF_LUT, use_unique=True)
    nodes = values.reshape(len(rotations) + 1, len(occupations))
    if torch.any(nodes[0] == 0):
        raise ValueError("Projector ratios are undefined at zero-amplitude sampled occupations")
    rotated = torch.stack(overlaps) * nodes[1:]
    dtype = torch.promote_types(rotated.dtype, torch.as_tensor(weights).dtype)
    return torch.as_tensor(weights, dtype=dtype) @ rotated.to(dtype) / nodes[0]


@torch.no_grad()
def sample_spatial_weights(
    model: nn.Module,
    rotations: Tensor,
    n_alpha: int,
    n_beta: int,
    group: str,
    *,
    mcmc_params: MCMCParams,
    n_blocks: int = 16,
    seed: int = 365,
    fp_batch: int = 256,
) -> SampledSpatialWeights:
    """Estimate <P_Gamma> from genuine |psi|^2 MCMC samples, without CI enumeration.

    Each block uses freshly initialized, separately thermalized chains. Standard
    errors use the independent block means, not the correlated individual steps.
    Negative estimates are retained; no clipping or enforced normalization.
    """
    if get_world_size() != 1 or rotations.device.type != "cpu":
        raise ValueError("Sampled spatial analysis currently requires one CPU process")
    if any(t.device.type != "cpu" for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Sampled spatial analysis requires a CPU model")
    validate_spatial_rotations(rotations, group)
    norb = rotations.shape[-1]
    if n_blocks < 2 or fp_batch <= 0 or not (0 <= n_alpha <= norb and 0 <= n_beta <= norb):
        raise ValueError("Require n_blocks >= 2, fp_batch > 0 and valid electron counts")
    params = deepcopy(mcmc_params)
    if (
        params.alpha != 2.0
        or torch.as_tensor(params.beta).reshape(-1).tolist() != [1.0]
        or params.reweight_func is not default_reweight_func
        or params.prob_use_aux != 0
        or params.ab_flip
        or params.starting != "random"
        or params.use_last
    ):
        raise ValueError("Require unweighted |psi|^2 MCMC: alpha=2, beta=[1], random starts, use_last=False")
    if min(params.n_walker, params.n_sweep, params.sample_interval) <= 0 or params.therm_step < 0:
        raise ValueError("Require positive walkers, sweeps, sample_interval and nonnegative therm_step")
    if params.n_sweep % params.sample_interval:
        raise ValueError("n_sweep must be divisible by sample_interval")
    # Reject dense rotations before starting MCMC, even for unoccupied orbitals.
    empty = torch.zeros(1, 2 * norb, dtype=torch.uint8)
    for rotation in rotations:
        spatial_permutation_preimage(empty, rotation)
    if not params.use_compile and params.propose_rule in (None, "S", "SD"):
        params.propose_rule = partial(
            SD_flip_no_compile,
            sorb=2 * norb,
            nele=n_alpha + n_beta,
            noA=n_alpha,
            noB=n_beta,
            include_D=params.propose_rule != "S",
        )
    model.eval().requires_grad_(False)
    sampler = MCMCSampler(
        model,
        params,
        comb(norb, n_alpha) * comb(norb, n_beta),
        2 * norb,
        n_alpha + n_beta,
        n_alpha,
        n_beta,
        use_LUT=True,
        device="cpu",
    )
    estimates = []
    count = params.n_walker * (params.n_sweep // params.sample_interval)
    for block in range(n_blocks):
        packed, counts, prob, WF_LUT = sampler.run(epoch=0, seed=seed + block)
        if int(counts.sum()) != count:
            raise ValueError(f"Expected {count} measurements per block, got {int(counts.sum())}")
        bits = unpackbits(packed.contiguous(), 2 * norb)
        ratios = spatial_projector_ratios(model, bits, rotations, group, fp_batch=fp_batch, WF_LUT=WF_LUT)
        estimates.append((ratios * prob.to(ratios.real.dtype)).sum(1))
    blocks = torch.stack(estimates)
    return SampledSpatialWeights(
        spatial_group_data(group)[1],
        blocks.real.mean(0),
        blocks.real.std(0, unbiased=True) / n_blocks**0.5,
        blocks,
        n_blocks * count,
    )


def analyze_nqs_checkpoint(
    checkpoint: str | Path,
    *,
    model_factory: Callable[[], nn.Module],
    state_prefixes: tuple[str, ...],
    ci_space: Tensor,
    n_alpha: int,
    n_beta: int,
    rotations_by_group: dict[str, Tensor],
    fp_batch: int = 256,
    max_memory_bytes: int = 512 * 1024**2,
) -> NQSSpatialAnalysis:
    """Load once, evaluate complete NQS amplitudes once, then analyze each group.

    Caller supplies the original architecture and same-basis orbital matrices.
    Memory guard conservatively counts complex128 group nodes and exterior blocks.
    """
    if not rotations_by_group:
        raise ValueError("rotations_by_group must contain at least one spatial group")
    first = next(iter(rotations_by_group.values()))
    if first.ndim != 3 or first.shape[-1] != first.shape[-2]:
        raise ValueError("Orbital rotations must have shape (n_group, norb, norb)")
    norb = first.shape[-1]
    if not (0 <= n_alpha <= norb and 0 <= n_beta <= norb):
        raise ValueError("Electron counts must lie between zero and norb")
    da, db = comb(norb, n_alpha), comb(norb, n_beta)
    for group, rotations in rotations_by_group.items():
        operations = spatial_group_data(group)[0]
        if rotations.device.type != "cpu" or tuple(rotations.shape) != (len(operations), norb, norb):
            raise ValueError(f"{group} rotations must have shape {(len(operations), norb, norb)} on CPU")
        # Include all minor submatrices built by rotate_ci, not only their determinants.
        entries = da * da * max(1, n_alpha**2) + db * db * max(1, n_beta**2)
        entries += (len(operations) + len(spatial_group_data(group)[1]) + 4) * len(state_prefixes) * da * db
        if 16 * entries > max_memory_bytes:
            raise ValueError(f"Exact {group} CI analysis exceeds max_memory_bytes={max_memory_bytes}")
    models, epoch = load_nqs_models(checkpoint, model_factory, state_prefixes)
    ci = evaluate_nqs_ci(models, ci_space, norb, n_alpha, n_beta, fp_batch=fp_batch)
    groups = {
        group: spatial_weights(ci, rotations, n_alpha, n_beta, group)
        for group, rotations in rotations_by_group.items()
    }
    return NQSSpatialAnalysis(epoch, ci, ci.abs().square().sum((-2, -1)), groups)
