import os
import random
import time
import torch
import torch.nn.functional as F
from torch.nn import init
import math
import re

from typing import List, TypedDict, Union, Callable, Tuple, NewType
from torch import nn, Tensor
from loguru import logger

from pynqs.config import dtype_config
from pynqs.distributed import get_rank

from .NN_blocks import Block_Sequential, onv_to_matrix, Constant_Matrix, MLP, ResNet, ResNet_without_BN
from .inplace_slogdet import lu_det_psi
from . import saam_inference
from .projected_linear import ProjectedLinear, projection_min_batch


class Backflow(nn.Module):
    """
    Abstract class of modules which turn a onv into a wavefunction
    """

    def __init__(
        self,
        NN_block: onv_to_matrix,
        dtype: torch.dtype = None,
        device: str = "cpu",
    ) -> None:
        super(Backflow, self).__init__()

        self.NN_block = NN_block

        self.dtype = dtype
        self.device = device
        self.factory_kwargs = {"dtype": dtype, "device": device}

    def forward(self, x: Tensor):
        """
        M: (a batch of) orbital coefficient matrix
        returns (a batch of) wavefunction values
        """

        # M = self.NN_block(x)
        # ans = ... M ...

        pass


def _get_index_scan(x: Tensor, nqubits: int, nele: int) -> Tensor:
    """Rank positive orbitals first, descending within each group, as in the original topk."""
    mask = x > 0
    count = mask.cumsum(dim=-1)
    grid = torch.arange(nqubits, device=x.device)
    # Scatter a permutation, even for rows with a different particle count.
    # Positives go to [0, total), the rest to [total, nqubits), without collisions.
    slot = torch.where(mask, count[..., -1:] - count, nqubits - 1 - grid + count)
    # Derive the destination from x so it also carries any vmap batch dimensions.
    index = torch.empty_like(slot)
    index.scatter_(-1, slot, grid.expand_as(slot))
    return index[..., :nele].contiguous()


def get_index(x, nqubits, nele):
    """Return the selected orbital indices in descending order, shape (nbatch, nele)."""
    return _get_index_scan(x, nqubits, nele)


def mlp_option(name: str, explicit: bool | None = None) -> bool:
    """Resolve an opt-in PYNQS_OPT_* setting once, outside compiled forwards."""
    if explicit is not None:
        return explicit
    key = f"PYNQS_OPT_{name}"
    value = os.environ.get(key, "0").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{key} must be 0 or 1, got {value!r}")
    return value == "1"


class NNBF(Backflow):
    """
    The output shape of NN_block is assumed to be (n_dets, nqubits, nele).
    use_projected_linear and use_inplace_lu independently opt into large-batch
    CUDA inference. Plain MLPs also accept PYNQS_OPT_OCC and PYNQS_OPT_LU.
    Explicit arguments take precedence. Mixed precision remains stage-scoped.
    """

    def __init__(
        self,
        NN_block: onv_to_matrix,
        dtype: torch.dtype = None,
        device: str = "cpu",
        normalization: float = 1.0,
        hole_representation: bool = False,
        params_file: str = None,
        *,
        use_projected_linear: bool | None = None,
        use_inplace_lu: bool | None = None,
    ) -> None:
        super().__init__(
            NN_block,
            dtype,
            device,
        )

        self.nqubits = NN_block.nqubits
        self.n_dets, _nqubits, self.nele = NN_block.shape_output[-3:]
        assert self.nqubits == _nqubits

        self.normalization = normalization
        try:
            if params_file != None:
                file_params_dict: dict[str, Tensor] = torch.load(
                    params_file, map_location="cpu", weights_only=False
                )["model"]
                for key in file_params_dict:
                    if "normalization" in key:
                        self.normalization = file_params_dict[key].item()
                        logger.info(f"Read normalization coefficient {self.normalization} from {params_file}")
        except:
            ...
        self.hole_representation = bool(hole_representation)
        self.eh_transform = (-1) ** (int(self.hole_representation))

        if type(self) is NNBF and type(NN_block) is MLP:
            use_projected_linear = mlp_option("OCC", use_projected_linear)
            use_inplace_lu = mlp_option("LU", use_inplace_lu)
        else:
            use_projected_linear = bool(use_projected_linear)
            use_inplace_lu = bool(use_inplace_lu)
        self.use_projected_linear = (
            use_projected_linear
            and type(NN_block) in (MLP, ResNet, ResNet_without_BN)
            and NN_block.shape_output == (self.n_dets, self.nqubits, self.nele)
        )
        self.use_inplace_lu = use_inplace_lu
        self._mp_sampling = False
        self.min_batch = projection_min_batch() if self.use_projected_linear or use_inplace_lu else 0
        if self.use_projected_linear:
            # Replace in place so parameters and checkpoint names stay unchanged.
            head = NN_block.last_hidden_layer
            if type(head) is nn.Linear:
                NN_block.hidden_layer[-1] = ProjectedLinear(
                    head, self.nqubits, self.nele, min_batch=self.min_batch
                )
            elif not isinstance(head, ProjectedLinear):
                self.use_projected_linear = False

    def forward(self, x0):
        x = x0.view((-1, x0.shape[-1])).to(self.dtype)
        x = (x * 2 - 1) * self.eh_transform
        fast = (
            (self.use_projected_linear or self.use_inplace_lu)
            and x.is_cuda
            and x.dtype == torch.float32
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled()
        )
        index = get_index(x, self.nqubits, self.nele)
        use_lu = fast and self.use_inplace_lu and x.size(0) >= self.min_batch
        if fast and self.use_projected_linear:
            # The head applies its own batch floor and precision-specific Dense fallback.
            h = self.NN_block.forward_trunk(x)
            head = self.NN_block.last_hidden_layer
            route = head.dispatch(h, mixed_precision=h.dtype == torch.float16, mcmc=self._mp_sampling)
            mat = head(h, index, self.normalization, _route=route)
            if self._mp_sampling:
                # LeanNQS only uses LU for proposals that actually took the OCC path.
                use_lu = use_lu and route.kernel != "dense"
        else:
            use_lu = use_lu and not self._mp_sampling
            borb = self.NN_block(x)
            rows = index[:, None, :, None].expand(-1, self.n_dets, -1, self.nele)
            mat = borb.gather(2, rows) * self.normalization

        if use_lu:
            # Both branches produce a disposable matrix. LU consumes it.
            psi = lu_det_psi(mat)
        else:
            sign, vals = torch.linalg.slogdet(mat)
            psi = (sign * vals.exp()).sum(dim=1)

        if x0.dim() == 1:
            psi = psi[0]
        return psi

    @torch.no_grad
    def update_normalization(self, temp_L2):
        n0 = self.normalization + 0.0
        self.normalization /= temp_L2 ** (1 / self.nele)
        if get_rank() == 0:
            logger.info(f"NNBF normalization: {n0:.3e} -> {self.normalization:.3e}", master=True)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        # 重写state_dict以包含自定义参数
        state_dict = super().state_dict(
            destination=destination,
            prefix=prefix,
            keep_vars=keep_vars,
        )
        state_dict[prefix + "normalization"] = self.normalization
        return state_dict

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """处理 DDP 的前缀问题"""

        # 保存自定义参数
        custom_key = "normalization"
        full_custom_key = prefix + custom_key

        # 处理可能的 module. 前缀
        if full_custom_key in state_dict:
            value = state_dict.pop(full_custom_key)
            if isinstance(value, torch.Tensor):
                self.normalization = value.item()
            else:
                self.normalization = value
        elif "module." + full_custom_key in state_dict:
            # 如果有 module. 前缀
            value = state_dict.pop("module." + full_custom_key)
            if isinstance(value, torch.Tensor):
                self.normalization = value.item()
            else:
                self.normalization = value
        elif custom_key in state_dict:
            # 如果只有自定义键名，没有前缀
            value = state_dict.pop(custom_key)
            if isinstance(value, torch.Tensor):
                self.normalization = value.item()
            else:
                self.normalization = value

        # 调用父类方法加载其他参数
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def load_state_dict(self, state_dict, strict=True):
        """重写 load_state_dict 来处理 DDP 前缀"""

        # 创建一个副本，避免修改原字典
        state_dict = state_dict.copy()

        # 保存自定义参数
        custom_key = "normalization"

        # 尝试各种可能的键名格式
        possible_keys = [
            custom_key,
            f"module.{custom_key}",
            f"_orig_mod.{custom_key}",
            f"{custom_key}",
        ]

        for key in possible_keys:
            if key in state_dict:
                value = state_dict.pop(key)
                if isinstance(value, torch.Tensor):
                    self.normalization = value.item()
                else:
                    self.normalization = value
                break

        # 处理可能的 module. 前缀（移除所有键的 module. 前缀）
        new_state_dict = {}
        for key, value in state_dict.items():
            # 移除 'module.' 前缀
            if key.startswith("module."):
                new_key = key[7:]  # 移除 'module.'
            elif key.startswith("_orig_mod."):
                new_key = key[10:]  # 移除 '_orig_mod.'
            else:
                new_key = key
            new_state_dict[new_key] = value

        # 调用父类的 load_state_dict
        super().load_state_dict(new_state_dict, strict)


class NNBFVB(NNBF):
    """NNBF with compact valence-bond determinant groups.

    For ``n_bonds=b``, ``NN_block.shape_output`` must be
    ``(n_dets, nqubits, nele + 2 * b)``.  The columns of every determinant
    head are laid out as

    ``[common | bond 0: choice 0 (2), choice 1 (2) | bond 1: ...]``.

    Thus the network produces ``nele - 2 * b`` common columns and four
    columns per covalent bond.  Choosing one pair for each bond defines
    ``2**b`` determinants.  Their common block is factorized only once; each
    determinant is then evaluated from a ``(2*b) x (2*b)`` Schur complement.
    ``n_bonds=0`` follows :class:`NNBF` exactly.
    """

    def __init__(
        self,
        NN_block: onv_to_matrix,
        dtype: torch.dtype = None,
        device: str = "cpu",
        normalization: float = 1.0,
        hole_representation: bool = False,
        params_file: str = None,
        n_bonds: int = 0,
    ) -> None:
        if isinstance(n_bonds, bool) or not isinstance(n_bonds, int) or n_bonds < 0:
            raise ValueError(f"n_bonds must be a non-negative integer, got {n_bonds!r}")

        shape_output = tuple(NN_block.shape_output)
        if len(shape_output) != 3 or shape_output[-2] != NN_block.nqubits:
            raise ValueError(
                "NNBFVB requires NN_block.shape_output="
                f"(n_dets, {NN_block.nqubits}, nele + 2 * n_bonds), got {shape_output}"
            )

        nele = shape_output[-1] - 2 * n_bonds
        if not 0 < nele <= NN_block.nqubits or 2 * n_bonds > nele:
            raise ValueError(
                "NNBFVB requires 0 < nele <= nqubits and 2 * n_bonds <= nele, "
                f"but inferred nele={nele} from shape_output={shape_output} and n_bonds={n_bonds}"
            )

        super().__init__(
            NN_block=NN_block,
            dtype=dtype,
            device=device,
            normalization=normalization,
            hole_representation=hole_representation,
            params_file=params_file,
        )
        self.n_bonds = n_bonds
        self.nele = nele
        self.n_common = nele - 2 * n_bonds

        structures = torch.arange(1 << n_bonds, dtype=torch.long, device=device)
        bonds = torch.arange(n_bonds, dtype=torch.long, device=device)
        choices = (structures[:, None] >> bonds[None, :]) & 1
        columns = 4 * bonds[None, :, None] + 2 * choices[:, :, None] + torch.arange(2, device=device)
        self.register_buffer("vb_column_indices", columns.reshape(1 << n_bonds, -1), persistent=False)

    def _sum_vb_determinants(self, common: Tensor, active: Tensor) -> Tensor:
        if self.n_common:
            lu, pivots, _ = torch.linalg.lu_factor_ex(common)
            permutation, lower, upper = torch.lu_unpack(lu, pivots)

            permuted_active = permutation.mH @ active
            transformed_top = torch.linalg.solve_triangular(
                lower[..., : self.n_common, :],
                permuted_active[..., : self.n_common, :],
                upper=False,
                unitriangular=True,
            )
            schur = (
                permuted_active[..., self.n_common :, :] - lower[..., self.n_common :, :] @ transformed_top
            )

            diagonal = upper.diagonal(dim1=-2, dim2=-1)
            pivot_steps = torch.arange(1, self.n_common + 1, device=pivots.device)
            n_swaps = (pivots != pivot_steps).sum(dim=-1)
            permutation_sign = (1 - 2 * (n_swaps % 2)).to(common.dtype)
            common_sign = permutation_sign * diagonal.sgn().prod(dim=-1)
            common_logabs = diagonal.abs().log().sum(dim=-1)
        else:
            schur = active
            common_sign = active.new_ones(active.shape[:-2])
            common_logabs = active.real.new_zeros(active.shape[:-2])

        small_matrices = schur[..., self.vb_column_indices].transpose(-3, -2)
        sign, logabs = torch.linalg.slogdet(small_matrices)
        determinants = common_sign.unsqueeze(-1) * sign * torch.exp(common_logabs.unsqueeze(-1) + logabs)
        return determinants.sum(dim=(-2, -1))

    def forward(self, x0: Tensor) -> Tensor:
        if self.n_bonds == 0:
            return super().forward(x0)

        x = x0.view((-1, x0.shape[-1])).to(self.dtype)
        x = (x * 2 - 1) * self.eh_transform

        borb = self.NN_block(x)
        index = get_index(x, self.nqubits, self.nele)
        index = index[:, None, :, None].expand(-1, self.n_dets, -1, borb.shape[-1])
        matrices = torch.gather(borb, index=index, dim=-2) * self.normalization

        psi = self._sum_vb_determinants(
            common=matrices[..., : self.n_common],
            active=matrices[..., self.n_common :],
        )
        if x0.dim() == 1:
            psi = psi[0]
        return psi


class FullDetNNBF(NNBF):
    """Sum determinants of full square matrices produced by ``NN_block``.

    ``NN_block.shape_output`` must be ``(n_dets, nqubits, nqubits)``.
    Unlike :class:`NNBF`, this ansatz does not select occupied rows before
    evaluating the determinants.
    """

    def __init__(
        self,
        NN_block: onv_to_matrix,
        dtype: torch.dtype = None,
        device: str = "cpu",
        normalization: float = 1.0,
        hole_representation: bool = False,
        params_file: str = None,
    ) -> None:
        shape_output = tuple(NN_block.shape_output)
        expected_matrix_shape = (NN_block.nqubits, NN_block.nqubits)
        if len(shape_output) != 3 or shape_output[-2:] != expected_matrix_shape:
            raise ValueError(
                "FullDetNNBF requires NN_block.shape_output="
                f"(n_dets, {NN_block.nqubits}, {NN_block.nqubits}), got {shape_output}"
            )

        super().__init__(
            NN_block=NN_block,
            dtype=dtype,
            device=device,
            normalization=normalization,
            hole_representation=hole_representation,
            params_file=params_file,
        )

    def forward(self, x0: Tensor):
        x = x0.view((-1, x0.shape[-1])).to(self.dtype)
        x = (x * 2 - 1) * self.eh_transform  # 0/1 model input -> legacy spin input

        mat = self.NN_block(x) * self.normalization
        sign, vals = torch.linalg.slogdet(mat)
        psi = torch.sum(sign * torch.exp(vals), dim=1)

        if x0.dim() == 1:
            psi = psi[0]
        return psi


class MaskedFullDetNNBF(NNBF):
    """Full determinant anchored exactly to ordinary NNBF at ``delta == 0``."""

    def __init__(
        self,
        NN_block: onv_to_matrix,
        dtype: torch.dtype = None,
        device: str = "cpu",
        normalization: float = 1.0,
        hole_representation: bool = False,
        params_file: str = None,
    ) -> None:
        shape_output = tuple(NN_block.shape_output)
        if (
            len(shape_output) != 3
            or shape_output[-2] != NN_block.nqubits
            or not 0 < shape_output[-1] <= NN_block.nqubits
        ):
            raise ValueError(
                "MaskedFullDetNNBF requires NN_block.shape_output="
                f"(n_dets, {NN_block.nqubits}, nele) with "
                f"0 < nele <= {NN_block.nqubits}, got {shape_output}"
            )

        super().__init__(
            NN_block=NN_block,
            dtype=dtype,
            device=device,
            normalization=normalization,
            hole_representation=hole_representation,
            params_file=params_file,
        )
        self.delta = nn.Parameter(
            torch.zeros(
                self.n_dets,
                self.nqubits,
                self.nqubits,
                **self.factory_kwargs,
            )
        )

    def forward(self, x0: Tensor) -> Tensor:
        x = x0.view((-1, x0.shape[-1])).to(self.dtype)
        x = (x * 2 - 1) * self.eh_transform

        borb = self.NN_block(x)  # (batch, n_dets, nqubits, nele)
        index = get_index(x, self.nqubits, self.nele)  # (batch, nele)

        selected = torch.zeros_like(x, dtype=torch.bool).scatter(1, index, True)
        complement = ~selected

        columns = index[:, None, None, :].expand(-1, self.n_dets, self.nqubits, -1)
        mat = torch.diag_embed(complement.to(borb.dtype)).unsqueeze(1)
        mat = mat.expand(-1, self.n_dets, -1, -1)
        mat = mat.scatter(-1, columns, borb * self.normalization)

        selected_rows = selected[:, None, :, None].to(borb.dtype)
        complement_columns = complement[:, None, None, :].to(borb.dtype)
        mat = mat + selected_rows * self.delta.unsqueeze(0) * complement_columns

        sign, vals = torch.linalg.slogdet(mat)
        psi = torch.sum(sign * torch.exp(vals), dim=1)

        if x0.dim() == 1:
            psi = psi[0]
        return psi


from pynqs.config import dtype_config
from scipy.fft import ifftn
from scipy.special import roots_jacobi
import numpy as np
from math import factorial as fac
from sympy.physics.quantum.cg import CG
from sympy import S


def calc_G(N, k):
    ans = fac(N) / fac(k) / fac(N - k)
    return np.sqrt(ans)


def xi(N, i, dtype="complex", nodes=None):
    if dtype == "complex":
        return np.exp(1.0j * 2 * np.pi * i / N)
    if dtype == "real":
        if nodes is None:
            return float(i)
        return float(nodes[i])
    raise ValueError(f"Unsupported xi mode: {dtype}")


def chebyshev_nodes(n):
    k = np.arange(n, dtype=np.float64)
    nodes = np.cos((2 * k + 1) * np.pi / (2 * n))
    return np.sort(nodes)


def cosine_nodes(n):
    if n == 1:
        return np.array([1.0], dtype=np.float64)
    theta = np.linspace(0.0, np.pi, n, dtype=np.float64)
    nodes = np.cos(theta)
    return np.sort(nodes)


class SP_NNBF(NNBF):
    """Fixed-M spin-projected UHF neural-network backflow.

    ``fast_projection`` selects FP64 Schur complements for no-grad FP32/FP64
    CUDA evaluation. Both routes select rows after the full spatial orbital
    layer. This class does not use PYNQS_OPT_OCC or the ordinary NNBF LU.
    """

    def __init__(
        self,
        noa: int,
        target_spin: float,
        NN_block: onv_to_matrix,
        dtype: torch.dtype = None,
        device: str = "cpu",
        normalization: float = 1.0,
        hole_representation: bool = False,
        params_file: str = None,
        n_points: int = None,
        fast_projection: bool = True,
    ) -> None:
        dtype = NN_block.dtype if dtype is None else dtype
        super().__init__(
            NN_block=NN_block,
            dtype=dtype,
            device=device,
            normalization=normalization,
            hole_representation=hole_representation,
            params_file=params_file,
        )

        self.norb = self.nqubits
        self.nqubits = 2 * self.norb
        self.n_alpha = self.norb - int(noa) if self.hole_representation else int(noa)
        self.n_beta = self.nele - self.n_alpha
        self.fast_projection = bool(fast_projection)
        if not 0 <= self.n_alpha <= self.norb or not 0 <= self.n_beta <= self.norb:
            raise ValueError(
                f"effective particle counts must be in [0, {self.norb}], "
                f"got n_alpha={self.n_alpha}, n_beta={self.n_beta}"
            )

        self.target_spin = float(target_spin)
        twice_spin = round(2 * self.target_spin)
        twice_m = self.n_alpha - self.n_beta
        if not math.isclose(2 * self.target_spin, twice_spin, abs_tol=1.0e-12):
            raise ValueError(f"target_spin must be an integer or half-integer, got {target_spin}")
        if twice_spin < abs(twice_m) or (twice_spin - twice_m) % 2:
            raise ValueError(f"target_spin={self.target_spin} is incompatible with M={twice_m / 2}")

        omega_max = min(self.n_alpha, self.norb - self.n_beta) + min(self.n_beta, self.norb - self.n_alpha)
        if twice_spin > omega_max:
            raise ValueError(f"target_spin={self.target_spin} exceeds maximum spin {omega_max / 2}")
        extremal_m = abs(twice_m) == twice_spin
        polynomial_degree = (
            omega_max / 2 - self.target_spin if extremal_m else omega_max / 2 + self.target_spin
        )
        minimum_points = math.ceil((polynomial_degree + 1) / 2)
        self.n_points = minimum_points if n_points is None else int(n_points)
        if self.n_points < minimum_points:
            raise ValueError(
                f"n_points={self.n_points} is below the exact quadrature minimum {minimum_points}"
            )

        if dtype in (torch.float32, torch.complex64):
            quadrature_dtype = torch.float32
        elif dtype in (torch.float64, torch.complex128):
            quadrature_dtype = torch.float64
        else:
            raise TypeError(f"SP_NNBF dtype must be floating or complex floating, got {dtype}")
        if extremal_m:
            nodes, base_weights = roots_jacobi(self.n_points, 0.0, float(twice_spin))
            wigner_d = np.power(0.5 * (1.0 + nodes), self.target_spin)
            # Jacobi integrates d_MM**2; node determinants still contain one d_MM factor.
            projection_weights = (
                0.5 * (2 * self.target_spin + 1) * base_weights * 2.0 ** (-twice_spin) / wigner_d
            )
        else:
            nodes, base_weights = np.polynomial.legendre.leggauss(self.n_points)
        beta = torch.arccos(torch.as_tensor(nodes, dtype=quadrature_dtype, device=device))
        if extremal_m:
            weights = torch.as_tensor(projection_weights, dtype=quadrature_dtype, device=device)
        else:
            base_weights = torch.as_tensor(base_weights, dtype=quadrature_dtype, device=device)
            weights = 0.5 * (2 * self.target_spin + 1) * base_weights * self._wigner_d_diagonal(beta)
        self.register_buffer("projection_beta", beta)
        self.register_buffer("projection_weight", weights)
        cos_half = torch.cos(0.5 * beta)
        sin_half = torch.sin(0.5 * beta)
        rotation_coeff = torch.stack(
            (
                torch.stack((cos_half, -sin_half), dim=-1),
                torch.stack((sin_half, cos_half), dim=-1),
            ),
            dim=1,
        )
        self.register_buffer("projection_rotation_coeff", rotation_coeff, persistent=False)
        if get_rank() == 0:
            logger.info(
                f"SP_NNBF determinant terms per ONV: {self.n_dets * self.n_points} "
                f"({self.n_dets} NN determinants x {self.n_points} quadrature points)",
                master=True,
            )

    def _wigner_d_diagonal(self, beta: Tensor) -> Tensor:
        m = (self.n_alpha - self.n_beta) / 2
        jp = int(round(self.target_spin + m))
        jm = int(round(self.target_spin - m))
        cos_half = torch.cos(0.5 * beta)
        sin_half = torch.sin(0.5 * beta)
        result = torch.zeros_like(beta)
        for k in range(min(jp, jm) + 1):
            log_coefficient = (
                math.lgamma(jp + 1)
                + math.lgamma(jm + 1)
                - math.lgamma(jp - k + 1)
                - math.lgamma(jm - k + 1)
                - 2 * math.lgamma(k + 1)
            )
            coefficient = (-1.0 if k % 2 else 1.0) * math.exp(log_coefficient)
            result = result + coefficient * cos_half ** (2 * self.target_spin - 2 * k) * sin_half ** (2 * k)
        return result

    def forward(self, x0: Tensor) -> Tensor:
        x = x0.view((-1, x0.shape[-1])).to(self.dtype)
        if x.shape[-1] != self.nqubits:
            raise ValueError(f"SP_NNBF expects {self.nqubits} spin orbitals, got {x.shape[-1]}")
        x = (x * 2 - 1) * self.eh_transform

        spatial_onv = x.reshape(-1, self.norb, 2).sum(dim=-1)
        spatial_orbitals = self.NN_block(spatial_onv)

        index = get_index(x, self.nqubits, self.nele)
        spatial_index = torch.div(index, 2, rounding_mode="floor")
        spatial_index = spatial_index[:, None, :, None].expand(-1, self.n_dets, -1, self.nele)
        selected_orbitals = torch.gather(spatial_orbitals, index=spatial_index, dim=-2)

        spin_index = torch.remainder(index, 2)
        if (
            self.fast_projection
            and not torch.is_grad_enabled()
            and selected_orbitals.is_cuda
            and selected_orbitals.dtype in (torch.float32, torch.float64)
            # and self.nele >= 32
            # and 0 < min(self.n_alpha, self.n_beta) <= max(self.n_alpha, self.n_beta) <= 32
            # and self.n_points >= 3
        ):
            psi = self._project_schur(selected_orbitals, spin_index)
        else:
            psi = self._project_full(selected_orbitals, spin_index)

        if x0.dim() == 1:
            psi = psi[0]
        return psi

    def _project_full(self, selected_orbitals: Tensor, spin_index: Tensor, normalization=None) -> Tensor:
        if normalization is None:
            normalization = self.normalization
        alpha_coeff = F.embedding(
            spin_index,
            self.projection_rotation_coeff[:, :, 0].T,
        ).movedim(-1, 1)
        beta_coeff = F.embedding(
            spin_index,
            self.projection_rotation_coeff[:, :, 1].T,
        ).movedim(-1, 1)
        alpha_coeff = alpha_coeff.unsqueeze(-1).expand(-1, -1, -1, self.n_alpha)
        beta_coeff = beta_coeff.unsqueeze(-1).expand(-1, -1, -1, self.n_beta)
        rotation_coeff = torch.cat((alpha_coeff, beta_coeff), dim=-1)

        matrices = selected_orbitals.unsqueeze(2) * rotation_coeff.unsqueeze(1)
        matrices = matrices * normalization
        phase, logabs = torch.linalg.slogdet(matrices)
        return self._sum_projection(phase, logabs)

    def _project_schur(self, selected_orbitals: Tensor, spin_index: Tensor) -> Tensor:
        # Sort alpha rows before beta rows and retain the original determinant phase.
        order = torch.argsort(spin_index, dim=-1, stable=True)
        inversions = (spin_index.cumsum(-1) * (1 - spin_index)).sum(-1)
        parity = 1 - 2 * torch.remainder(inversions, 2)
        ordered = torch.gather(
            selected_orbitals,
            -2,
            order[:, None, :, None].expand(-1, self.n_dets, -1, self.nele),
        )

        # FP64 avoids unstable float32 Schur complements and TF32 matmuls.
        normalization = torch.as_tensor(
            self.normalization, dtype=selected_orbitals.dtype, device=selected_orbitals.device
        )
        ordered = ordered.to(torch.float64) * normalization
        if torch.compiler.is_compiling():
            from torch._inductor.inductor_prims import force_stride_order

            stride = (self.n_dets * self.nele**2, self.nele**2, self.nele, 1)
            ordered = force_stride_order(ordered, stride)
            selected_orbitals = force_stride_order(selected_orbitals, stride)

        if self.n_alpha <= self.n_beta:
            pivot_block = ordered[..., self.n_alpha :, self.n_alpha :]
        else:
            pivot_block = ordered[..., : self.n_alpha, : self.n_alpha]
        lu, pivots, info = torch.linalg.lu_factor_ex(pivot_block)
        # scale = pivot_block.abs().amax(dim=(-2, -1))
        # min_pivot = lu.diagonal(dim1=-2, dim2=-1).abs().amin(dim=-1)
        # safe = (
        #     ((info == 0) & (min_pivot > 1.0e-8 * scale)).all()
        #     & torch.isfinite(lu).all()
        #     & (spin_index.sum(-1) == self.n_beta).all()
        # )
        safe = True
        operands = (selected_orbitals, spin_index, ordered, lu, pivots, parity, normalization)
        if torch.compiler.is_compiling():
            return torch.cond(safe, self._schur_from_lu, self._schur_fallback, operands)
        if bool(safe):
            return self._schur_from_lu(*operands)
        return self._project_full(selected_orbitals, spin_index)

    def _schur_fallback(self, selected_orbitals, spin_index, ordered, lu, pivots, parity, normalization):
        return self._project_full(selected_orbitals, spin_index, normalization)

    def _schur_from_lu(self, selected_orbitals, spin_index, ordered, lu, pivots, parity, normalization):
        if self.n_alpha <= self.n_beta:
            core = ordered[..., : self.n_alpha, : self.n_alpha]
            left = ordered[..., : self.n_alpha, self.n_alpha :]
            right = ordered[..., self.n_alpha :, : self.n_alpha]
        else:
            core = ordered[..., self.n_alpha :, self.n_alpha :]
            left = ordered[..., self.n_alpha :, : self.n_alpha]
            right = ordered[..., : self.n_alpha, self.n_alpha :]
        # B D**(-1) C = (D**(-T) B.T).T C for these real matrices.
        # This orientation reduces solve/permutation-copy overhead on A100.
        product = torch.linalg.lu_solve(lu, pivots, left.mT, adjoint=True).mT @ right
        diagonal = lu.diagonal(dim1=-2, dim2=-1)
        size = max(self.n_alpha, self.n_beta)
        swaps = (pivots != torch.arange(1, size + 1, device=pivots.device)).sum(-1)
        pivot_phase = diagonal.sign().prod(-1) * (1 - 2 * swaps.remainder(2))
        pivot_logabs = diagonal.abs().log().sum(-1)
        cos_half = self.projection_rotation_coeff[:, 0, 0].to(torch.float64)
        sin_half = self.projection_rotation_coeff[:, 1, 0].to(torch.float64)
        # det[[c A,-s B],[s C,c D]] factors through the larger spin block once.
        schur = cos_half[None, None, :, None, None].square() * core.unsqueeze(2)
        schur = schur + sin_half[None, None, :, None, None].square() * product.unsqueeze(2)

        # phase, logabs = torch.linalg.slogdet(schur)
        # Expose LU-diagonal reductions so Inductor can fuse them with the
        # projection sum. Transposition preserves the real determinant and
        # provides column-major input, as native real slogdet does.
        small_lu, small_pivots, _ = torch.linalg.lu_factor_ex(schur.mT)
        small_diagonal = small_lu.diagonal(dim1=-2, dim2=-1)
        small_size = min(self.n_alpha, self.n_beta)
        small_swaps = (small_pivots != torch.arange(1, small_size + 1, device=small_pivots.device)).sum(-1)
        phase = small_diagonal.sign().prod(-1) * (1 - 2 * small_swaps.remainder(2))
        logabs = small_diagonal.abs().log().sum(-1)
        phase = phase * pivot_phase.unsqueeze(-1) * parity[:, None, None]
        logabs = logabs + pivot_logabs.unsqueeze(-1) + abs(self.n_alpha - self.n_beta) * cos_half.log()
        return self._sum_projection(phase, logabs).to(selected_orbitals.dtype)

    def _sum_projection(self, phase: Tensor, logabs: Tensor) -> Tensor:
        weight = self.projection_weight.reshape(1, 1, self.n_points)
        phase = phase * torch.sign(weight).to(phase.dtype)
        logabs = logabs + torch.where(
            weight != 0,
            torch.log(weight.abs()),
            torch.full_like(weight, -torch.inf),
        )
        shift = logabs.amax(dim=(1, 2), keepdim=True)
        finite = torch.isfinite(shift)
        safe_shift = torch.where(finite, shift, torch.zeros_like(shift))
        scaled = phase * torch.exp((logabs - safe_shift).to(phase.dtype))
        psi = scaled.sum(dim=(1, 2)) * torch.exp(safe_shift[:, 0, 0]).to(phase.dtype)
        psi = torch.where(finite[:, 0, 0], psi, torch.zeros_like(psi))
        return psi


class SAAM_spin_WF:
    def __init__(self, tree, spinz, dtype="complex", ctol=1e-6):
        """
        tree: list of nodes in form of [ left, right, spin, ]
        spin: 2S
        for leaf nodes, left = right = None
        Please maually make sure that the largest leaf has the largest index
        spinz: 2Sz
        """
        self.tree = tree
        self.N_nodes = len(tree)
        self.leafs = []
        self.dim_leaf = {}
        self.nele = 0
        for i in range(self.N_nodes):
            if tree[i][0] is None:
                self.dim_leaf[i] = len(self.leafs)
                self.leafs.append(i)
                self.nele += tree[i][2]
        self.ctol = ctol
        self.spinz = spinz
        if dtype == "complex":
            logger.info("WARNING: Complex spin wavefunction may occur problems in the current version")
        self.dtype = dtype

        self.check_spin()

    def check_spin(self):
        children = set()
        for left, right, _ in self.tree:
            if left is not None:
                children.add(left)
            if right is not None:
                children.add(right)

        roots = list(set(range(self.N_nodes)) - children)
        if len(roots) != 1:
            raise ValueError(f"Expected exactly one root node, got {roots}")

        self.root = roots[0]
        self.S = self.tree[self.root][2]

        if not (-self.S <= self.spinz <= self.S):
            raise ValueError(
                f"Invalid 2Sz={self.spinz} for root 2S={self.S}. " f"Expected {-self.S} <= 2Sz <= {self.S}."
            )

        for inode, (left, right, spin) in enumerate(self.tree):
            is_leaf = left is None and right is None
            if is_leaf:
                continue

            if left is None or right is None:
                raise ValueError(f"Node {inode} is not a valid binary-tree node: left={left}, right={right}.")

            spin_left = self.tree[left][2]
            spin_right = self.tree[right][2]
            spin_min = abs(spin_left - spin_right)
            spin_max = spin_left + spin_right

            if not (spin_min <= spin <= spin_max and (spin_max - spin) % 2 == 0):
                raise ValueError(
                    f"Invalid coupling at node {inode}: left 2S={spin_left}, right 2S={spin_right}, "
                    f"parent 2S={spin}. Allowed parent 2S values are "
                    f"{list(range(spin_min, spin_max + 1, 2))}."
                )

    def calc_Fm(self):
        """
        Following Eqs. (18) and (19), couple the spins on the whole tree
        and output the resulting Fm tensor.
        """
        nt = []
        for i in range(len(self.leafs) - 1):
            leaf = self.leafs[i]
            spin = self.tree[leaf][2]
            nt.append(spin + 1)

        self.Fm = np.zeros(nt)
        leaf_last = len(self.leafs) - 1

        self.idx_list = [0] * (len(self.leafs) - 1)
        self.spinz_list = np.zeros(len(self.leafs), dtype=int)

        def recursive(node):
            if self.tree[node][0] is None:  # leaf
                dim = self.dim_leaf[node]
                return 1.0, self.spinz_list[dim]
            else:
                left, right, spin = self.tree[node]
                spin1 = self.tree[left][2]
                spin2 = self.tree[right][2]
                ans1, spinz1 = recursive(left)
                ans2, spinz2 = recursive(right)
                spinz = spinz1 + spinz2
                cg = CG(
                    S(spin1) / 2,
                    S(spinz1) / 2,
                    S(spin2) / 2,
                    S(spinz2) / 2,
                    S(spin) / 2,
                    S(spinz) / 2,
                ).doit()
                ans = float(cg) * ans1 * ans2
                return ans, spinz

        def dfs(ileaf, temp):
            leaf = self.leafs[ileaf]
            spin = self.tree[leaf][2]
            if ileaf < leaf_last:
                for idx in range(spin + 1):
                    self.idx_list[ileaf] = idx  # == noa, number of alpha electrons
                    self.spinz_list[ileaf] = -spin + 2 * idx
                    dfs(ileaf + 1, temp / calc_G(spin, idx))
            else:
                self.spinz_list[ileaf] = spinz = self.spinz - sum(self.spinz_list[:ileaf])
                noa = (spin + spinz) // 2
                if 0 <= noa <= spin:
                    ans = temp / calc_G(spin, noa)
                    cg, spinz = recursive(0)
                    assert spinz == self.spinz
                    ans *= cg
                else:
                    ans = 0.0
                self.Fm[tuple(self.idx_list)] = ans

        dfs(0, 1.0)
        return self.Fm

    def calc_Fj_complex(self):
        return np.conjugate(ifftn(np.flip(self.Fm)))

    def calc_Fj_real(self):
        if self.Fm.ndim == 0:
            self.lambda_nodes = []
            return np.array(self.Fm, dtype=np.float64, copy=True)

        Fj = np.array(np.flip(self.Fm), dtype=np.float64, copy=True)
        self.lambda_nodes = []

        for axis, n_lambda in enumerate(Fj.shape):
            # lambdas = np.arange(n_lambda, dtype=np.float64)
            # lambdas = np.linspace(-(n_lambda - 1) / 2, (n_lambda - 1) / 2, n_lambda, dtype=np.float64)
            lambdas = chebyshev_nodes(n_lambda)
            vander = np.vander(lambdas, N=n_lambda, increasing=True)

            # Change basis from F_m to the real-node expansion coefficients c_j.
            # Since g(lambda_j) = sum_i lambda_j^i F_i, we need F = V^T c.
            Fj = np.moveaxis(Fj, axis, 0)
            trailing_shape = Fj.shape[1:]
            Fj = Fj.reshape(n_lambda, -1)
            Fj = np.linalg.solve(vander.T, Fj)
            Fj = Fj.reshape((n_lambda,) + trailing_shape)
            Fj = np.moveaxis(Fj, 0, axis)

            self.lambda_nodes.append(lambdas)
        return Fj

    def calc_Fj(self):  # -> Any | NDArray[float64] | NDArray[floating[Any]]:
        if not hasattr(self, "Fm"):
            self.calc_Fm()
        if self.dtype == "complex":
            self.Fj = self.calc_Fj_complex()
        elif self.dtype == "real":
            self.Fj = self.calc_Fj_real()
        else:
            raise ValueError(f"Unsupported Fj mode: {self.dtype}")
        return self.Fj

    def calc_wf(self):
        if not hasattr(self, "Fj"):
            self.calc_Fj()

        cj = []
        chi = []
        coeff_dtype = np.complex128 if self.dtype == "complex" else np.float64

        n_zero = 0

        for idx, value in np.ndenumerate(self.Fj):
            if abs(value) > self.ctol:
                cj.append(value)
                temp = np.ones((1, self.nele, 2), dtype=coeff_dtype)
                iele = 0
                for dim, spin in enumerate(self.Fj.shape):
                    for j in range(spin - 1):
                        nodes = None if self.dtype == "complex" else self.lambda_nodes[dim]
                        temp[0, iele, 1] = xi(spin, idx[dim], dtype=self.dtype, nodes=nodes)
                        iele += 1
                chi.append(temp)
            else:
                n_zero += 1

        cj = np.array(cj, dtype=coeff_dtype)
        if len(chi) == 0:
            chi = np.zeros((0, self.nele, 2), dtype=coeff_dtype)
        else:
            chi = np.concatenate(chi, axis=0)
        print(f"SAAM tree (dtype={self.dtype}, Sz={self.spinz/2:.2f}):")
        for i, node in enumerate(self.tree):
            print(f"    {i}: {node},")
        print(f"SAAM: non-zero products: {len(cj) + n_zero} -> {len(cj)}")

        self.cj, self.chi = cj, chi
        return self.cj, self.chi


def _saam_indices(x: Tensor, nele: int) -> tuple[Tensor | None, Tensor]:
    """Return spatial rows and spin indices, or full spin-orbital indices for gradients."""
    index = get_index(x, x.size(-1), nele)
    if torch.is_grad_enabled():
        return None, index
    return index // 2, index % 2


def _saam_select(orbital: Tensor, rows: Tensor) -> Tensor:
    return orbital.gather(2, rows[:, None, :, None].expand(-1, orbital.size(1), -1, orbital.size(3)))


def _saam_sum(model, orbitals, rows, index, c_tree, different_orbitals=False):
    """Keep the original fragment order and apply each learned tree coefficient once per fragment."""
    ans = []
    current_tree = None
    selected = orbitals
    if rows is not None and not different_orbitals:
        selected = _saam_select(orbitals, rows)
    for itree, chi, weights in zip(model.batch_itree, model.batch_chi, model.batch_Fj):
        if different_orbitals and current_tree != itree:
            current_tree = itree
            selected = orbitals[:, itree]
            if rows is not None:
                selected = _saam_select(selected, rows)
        mat = saam_inference.tree_matrix(selected, index, chi, model.normalization, model.fast_projection)
        terms = saam_inference.contract_tree(mat, weights, model.use_inplace_lu)
        ans.append(terms * c_tree[:, itree])
    return torch.stack(ans).sum(dim=0).real


class SAAM_NNBF(NNBF):
    """Spin-adapted backflow. MLP options are read at construction.

    fast_projection enables Triton assembly for eligible no-grad spin-tree
    blocks. Other blocks use PyTorch. PYNQS_OPT_LU controls determinant
    evaluation for MLPs. The orbital head is dense. Spatial rows are
    selected once per shared set of orbitals before expanding the spin tree.
    """

    def __init__(
        self,
        noa: int,
        tree: List | str,
        NN_block: onv_to_matrix,  # output: (n_det,No,Ne) or (N_tree,n_det,No,Ne)
        dtype: torch.dtype = None,
        device: str = "cpu",
        normalization: float = 1.0,
        hole_representation: bool = False,
        batch_spin: int = 1000,
        tree_dtype: torch.dtype = dtype_config.default_dtype,
        params_file: str = None,
        different_orbitals: bool = False,
        S_block: onv_to_matrix = None,
        *,
        fast_projection: bool = True,
        use_inplace_lu: bool | None = None,
    ) -> None:
        super().__init__(
            NN_block=NN_block,
            dtype=dtype,
            device=device,
            normalization=normalization,
            hole_representation=hole_representation,
            params_file=params_file,
        )
        self.nqubits *= 2

        self.tree_dtype = tree_dtype

        if (tree is None) or isinstance(tree, str) or isinstance(tree[0][0], int):
            tree_list = [
                tree,
            ]
        else:
            tree_list = tree

        self.N_tree = len(tree_list)

        if self.hole_representation:
            noa = self.nqubits // 2 - noa
        nele = self.nele
        spinz = 2 * noa - nele

        self.batch_spin = batch_spin

        self.n_batch_spin = 0
        self.batch_Nj = []
        self.batch_Fj = []
        self.batch_chi = []
        self.batch_itree = []

        for itree, tree in enumerate(tree_list):
            if isinstance(tree, str):
                data = np.load(tree)
                Fj, chi = data["lbd"], data["a"]
                # ZL@20260126: 在ARM架构的Mac上，NumPy已经移除了对 float128 的直接支持
                # 修改为：
                if Fj.dtype.name in ["float128", "longdouble"]:
                    Fj = Fj.astype(np.float64)
                if chi.dtype.name in ["float128", "longdouble"]:
                    chi = chi.astype(np.float64)
                print(f"loaded spin-wf from {tree}, containing {len(Fj)} terms")
            elif tree is None:
                Fj = np.ones(1, dtype=np.float64)
                chi = np.ones((1, nele, 2), dtype=np.float64)
            else:
                # assert tree_dtype == dtype_config.complex_dtype
                saam_dtype = "complex" if tree_dtype == dtype_config.complex_dtype else "real"
                theta = SAAM_spin_WF(tree, spinz, saam_dtype)
                Fj, chi = theta.calc_wf()

            Nj = len(Fj)
            Fj = torch.from_numpy(Fj).to(device=device, dtype=self.tree_dtype)
            chi = torch.from_numpy(chi).to(device=device, dtype=self.tree_dtype)

            temp_n_batch = max(1, math.ceil(Nj / self.batch_spin))
            self.n_batch_spin += temp_n_batch

            for batch_idx in range(temp_n_batch):
                start_idx = batch_idx * self.batch_spin
                end_idx = min((batch_idx + 1) * self.batch_spin, Nj)
                self.batch_Nj.append(end_idx - start_idx)
                self.batch_Fj.append(Fj[start_idx:end_idx])
                self.batch_chi.append(chi[start_idx:end_idx, :, :])
                self.batch_itree.append(itree)

        # self.c_tree = torch.ones(self.N_tree, dtype=dtype, device=device)
        # if self.N_tree > 1:
        #     self.c_tree = self.c_tree * (2*torch.rand_like(self.c_tree)-1) * 1e-3
        #     if params_file is not None:
        #         file_params_dict: dict[str, Tensor] = torch.load(
        #             params_file, map_location="cpu", weights_only=False
        #         )["model"]
        #         for key, value in file_params_dict.items():
        #             suffix = key.split('.')[-1]
        #             if suffix=="c_tree":
        #                 self.c_tree.data = value.to(**self.factory_kwargs)
        #                 logger.info(f"Loaded c_tree {value}")
        # self.c_tree = nn.Parameter(self.c_tree)

        if S_block is None:
            S_block = Constant_Matrix(
                NN_block.nqubits,
                self.N_tree,
                dtype,
                device,
                iscale=1.0,
            )
        assert S_block.shape_output == (self.N_tree,)
        self.S_block = S_block

        self.different_orbitals = different_orbitals
        if different_orbitals:
            assert NN_block.shape_output[0] == self.N_tree

        block = NN_block.blocks[-1] if isinstance(NN_block, Block_Sequential) else NN_block
        if type(block) is MLP:
            use_inplace_lu = mlp_option("LU", use_inplace_lu)
        self.fast_projection = bool(fast_projection)
        self.use_inplace_lu = bool(use_inplace_lu)

    def forward(self, x0: Tensor):
        x = x0.reshape(-1, x0.shape[-1]).to(self.dtype)
        x = (x * 2 - 1) * self.eh_transform
        r = x.reshape(-1, self.nqubits // 2, 2).sum(dim=-1)
        rows, index = _saam_indices(x, self.nele)
        orbitals = self.NN_block(r)
        result = _saam_sum(
            self, orbitals.to(self.tree_dtype), rows, index, self.S_block(r), self.different_orbitals
        )
        return result[0] if x0.dim() == 1 else result


class SAAM_NNBF_v2(Backflow):
    def __init__(
        self,
        nele,
        ndet,
        noa: int,
        tree: List | str,
        NN_block: onv_to_matrix,  # output: n_det*No*Ne + N_tree
        dtype: torch.dtype = None,
        device: str = "cpu",
        normalization: float = 1.0,
        hole_representation: bool = False,
        batch_spin: int = 1000,
        tree_dtype: torch.dtype = dtype_config.default_dtype,
        params_file: str = None,
        *,
        fast_projection: bool = True,
        use_inplace_lu: bool = False,
    ) -> None:
        super().__init__(
            NN_block,
            dtype,
            device,
        )

        self.nqubits = NN_block.nqubits
        self.n_dets = ndet
        self.nele = nele

        self.normalization = normalization
        try:
            if params_file != None:
                file_params_dict: dict[str, Tensor] = torch.load(
                    params_file, map_location="cpu", weights_only=False
                )["model"]
                for key in file_params_dict:
                    if "normalization" in key:
                        self.normalization = file_params_dict[key].item()
                        logger.info(f"Read normalization coefficient {self.normalization} from {params_file}")
        except:
            ...
        self.hole_representation = bool(hole_representation)
        self.eh_transform = (-1) ** (int(self.hole_representation))

        self.nqubits *= 2

        self.tree_dtype = tree_dtype

        if (tree is None) or isinstance(tree, str) or isinstance(tree[0][0], int):
            tree_list = [
                tree,
            ]
        else:
            tree_list = tree

        self.N_tree = len(tree_list)

        if self.hole_representation:
            noa = self.nqubits // 2 - noa
        nele = self.nele
        spinz = 2 * noa - nele

        self.batch_spin = batch_spin

        self.n_batch_spin = 0
        self.batch_Nj = []
        self.batch_Fj = []
        self.batch_chi = []
        self.batch_itree = []

        for itree, tree in enumerate(tree_list):
            if isinstance(tree, str):
                data = np.load(tree)
                Fj, chi = data["lbd"], data["a"]
                # ZL@20260126: 在ARM架构的Mac上，NumPy已经移除了对 float128 的直接支持
                # 修改为：
                if Fj.dtype.name in ["float128", "longdouble"]:
                    Fj = Fj.astype(np.float64)
                if chi.dtype.name in ["float128", "longdouble"]:
                    chi = chi.astype(np.float64)
                print(f"loaded spin-wf from {tree}, containing {len(Fj)} terms")
            elif tree is None:
                Fj = np.ones(1, dtype=np.float64)
                chi = np.ones((1, nele, 2), dtype=np.float64)
            else:
                assert tree_dtype == dtype_config.complex_dtype
                logger.info("WARNING: Complex spin wavefunction may occur problems in the current version")
                theta = SAAM_spin_WF(tree, spinz)
                Fj, chi = theta.calc_wf()

            Nj = len(Fj)
            Fj = torch.from_numpy(Fj).to(device=device, dtype=self.tree_dtype)
            chi = torch.from_numpy(chi).to(device=device, dtype=self.tree_dtype)

            temp_n_batch = max(1, math.ceil(Nj / self.batch_spin))
            self.n_batch_spin += temp_n_batch

            for batch_idx in range(temp_n_batch):
                start_idx = batch_idx * self.batch_spin
                end_idx = min((batch_idx + 1) * self.batch_spin, Nj)
                self.batch_Nj.append(end_idx - start_idx)
                self.batch_Fj.append(Fj[start_idx:end_idx])
                self.batch_chi.append(chi[start_idx:end_idx, :, :])
                self.batch_itree.append(itree)

        self.fast_projection = bool(fast_projection)
        self.use_inplace_lu = use_inplace_lu

    def forward(self, x0: Tensor):
        x = x0.reshape(-1, x0.shape[-1]).to(self.dtype)
        x = (x * 2 - 1) * self.eh_transform
        norb = self.nqubits // 2
        r = x.reshape(-1, norb, 2).sum(dim=-1)
        rows, index = _saam_indices(x, self.nele)
        y = self.NN_block(r)
        end = self.n_dets * norb * self.nele
        orbitals = y[:, :end].reshape(x.size(0), self.n_dets, norb, self.nele)
        c_tree = y[:, end:]
        result = _saam_sum(self, orbitals.to(self.tree_dtype), rows, index, c_tree.to(self.tree_dtype))
        return result[0] if x0.dim() == 1 else result


class SAAM_NNBF_multi_tree(nn.Module):
    def __init__(
        self,
        noa: int,
        tree_list: list,
        NN_block_list: list,
        dtype: torch.dtype = None,
        device: str = "cpu",
        normalization: float = 1.0,
        hole_representation: bool = False,
        batch_spin: int = 1000,
        tree_dtype: torch.dtype = dtype_config.complex_dtype,
        *,
        fast_projection: bool = True,
        use_inplace_lu: bool = False,
    ) -> None:
        super(SAAM_NNBF_multi_tree, self).__init__()

        self.N_tree = len(tree_list)
        self.SAAMs = nn.ModuleList([])

        for i in range(self.N_tree):
            self.SAAMs.append(
                SAAM_NNBF(
                    noa=noa,
                    tree=tree_list[i],
                    NN_block=NN_block_list[i],
                    dtype=dtype,
                    device=device,
                    normalization=normalization,
                    hole_representation=hole_representation,
                    batch_spin=batch_spin,
                    tree_dtype=tree_dtype,
                    fast_projection=fast_projection,
                    use_inplace_lu=use_inplace_lu,
                )
            )

        self.normalization = normalization
        self.nele = self.SAAMs[0].nele

    @property
    def fast_projection(self) -> bool:
        return all(model.fast_projection for model in self.SAAMs)

    @fast_projection.setter
    def fast_projection(self, enabled: bool) -> None:
        for model in self.SAAMs:
            model.fast_projection = bool(enabled)

    def forward(self, x):
        ans = []
        for itree, model in enumerate(self.SAAMs):
            ans.append((model(x)).unsqueeze(0))
        ans = torch.cat(ans, dim=0)
        ans = ans.sum(dim=0)
        return ans

    def extra_repr(self) -> str:
        tree_terms = [sum(model.batch_Nj) for model in self.SAAMs]
        total_terms = sum(tree_terms)
        tree_str = ", ".join(f"tree{i}: {nj}" for i, nj in enumerate(tree_terms))
        s = f"N_tree={self.N_tree}, total_cj_terms={total_terms}, {tree_str}\n"
        return s

    @torch.no_grad
    def update_normalization(self, temp_L2):
        n0 = self.normalization + 0.0
        self.normalization /= temp_L2 ** (1 / self.nele)
        for model in self.SAAMs:
            model.normalization = self.normalization
        if get_rank() == 0:
            logger.info(f"NNBF normalization: {n0:.3e} -> {self.normalization:.3e}", master=True)
