"""Compute the occupied square matrices of an NNBF Linear head.

    head = ProjectedLinear(last_linear, n_orbitals=M, n_columns=N)
    with torch.no_grad():
        full = head(h)                         # ordinary Linear, [B,D*M*N]
        mat = head(h, index, normalization)    # master precision, [B,D,N,N]
        mat_lp = head.forward16(h_half, index, normalization)

Dense computes all M orbital rows and gathers N. Projected computes only the
requested rows. Both preserve the order of index.

The defaults below are read at construction. Each precision accepts "dense"
or a BT,BD,BK triple. The caller chooses the precision and controls TF32.
    PYNQS_OCC_FP32=128,32,32 for D*N <= 48, otherwise 64,128,32
    PYNQS_OCC_FP16=64,128,32
    PYNQS_OCC_MIN_BATCH=1024

Plan and kernels adapted from PyNQS-LeanNQS 542f436 (Apache-2.0),
pynqs/ansatz/backflow/occ_proj_triton.py and pynqs/utils/mp_gemm_triton.py.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NamedTuple, Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

__all__ = ["ProjectedLinear", "ProjectionTile", "ProjectionCaches"]


def projection_min_batch() -> int:
    return int(os.getenv("PYNQS_OCC_MIN_BATCH", "1024"))


class ProjectedLinear(nn.Module):
    """Share the supplied Linear's weight, bias and checkpoint keys.

    projection="auto" follows the per-precision settings. "dense" and "occ"
    override the performance policy. MCMC always observes the batch floor.
    dispatch() reports the effective route, including any precision fallback.

    Inference buffers are allocated on first use. Call refresh_cache() after
    the final parameter write, including writes through .data. The VMC and
    pretraining loops do this for every nested projection head.
    A compiled forward reuses a managed buffer only after eager initialization.
    Otherwise it computes from the current parameters inside the graph.
    """

    def __init__(
        self,
        linear: nn.Linear,
        n_orbitals: int,
        n_columns: int,
        *,
        min_batch: int | None = None,
        tile: "ProjectionTile | None" = None,
        projection: str = "auto",
    ) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear) or not isinstance(linear.weight, nn.Parameter):
            raise TypeError("Expected an nn.Linear head")
        if min_batch is None:
            min_batch = projection_min_batch()
        if min(linear.in_features, n_orbitals, n_columns) <= 0 or min_batch < 0:
            raise ValueError("Expected positive feature and orbital dimensions and nonnegative min_batch")
        if projection not in ("auto", "dense", "occ"):
            raise ValueError("projection must be auto, dense or occ")
        n_dets, remainder = divmod(linear.out_features, n_orbitals * n_columns)
        if not n_dets or remainder:
            raise ValueError("out_features must equal n_dets * n_orbitals * n_columns")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.n_orbitals, self.n_columns, self.n_dets = n_orbitals, n_columns, n_dets
        self.weight = linear.weight
        self.register_parameter("bias", linear.bias)
        self.min_batch = min_batch
        self.tile = tile
        self.projection = projection
        # Narrow outputs fit a 32-column tile plus at most one 16-column tail.
        self._fp32 = ProjectionTile.from_env("PYNQS_OCC_FP32")
        if n_dets * n_columns <= 48 and not os.getenv("PYNQS_OCC_FP32", "").strip():
            self._fp32 = ProjectionTile(128, 32, 32)
        self._fp16 = ProjectionTile.from_env("PYNQS_OCC_FP16")
        self._cache = {}
        self._stamp = None
        self._managed = False
        self.register_load_state_dict_post_hook(ProjectedLinear._after_load)

    def forward(
        self,
        h: Tensor,
        index: Tensor | None = None,
        normalization: float | Tensor = 1.0,
        *,
        mixed_precision: bool = False,
        mcmc: bool = False,
        _route: "ProjectionRoute | None" = None,
    ) -> Tensor:
        """h is [B,H]. index is [B,N] with entries in [0,M), including repeated spatial IDs."""
        if index is None:
            return F.linear(h, self.weight, self.bias)

        normalization = self._prepare_inputs(h, index, normalization)
        # NNBF also needs the route to decide whether to use LU for a proposal.
        route = _route if _route is not None else self.dispatch(h, mixed_precision=mixed_precision, mcmc=mcmc)

        if route.kernel == "dense":
            if route.mixed:
                return self._dense16(h, index, normalization)
            return self._dense(h, index, normalization)

        scale = torch.as_tensor(normalization, dtype=torch.float32, device=h.device).reshape(())
        weight, bias = self._packed(route.mixed)
        args = route.launch_args(self.n_dets * self.n_columns)
        return _project(h.to(weight.dtype).contiguous(), index, weight, bias, scale, *args)

    def forward16(
        self,
        h: Tensor,
        index: Tensor,
        normalization: float | Tensor = 1.0,
        *,
        mcmc: bool = False,
    ) -> Tensor:
        """Request FP16 operands with FP32 accumulation. Unsupported shapes retain FP32."""
        return self(h, index, normalization, mixed_precision=True, mcmc=mcmc)

    # Dense paths compute the full Linear before selecting rows.
    def _dense(self, h: Tensor, index: Tensor, normalization: float | Tensor) -> Tensor:
        y = F.linear(h.to(self.weight.dtype), self.weight, self.bias)
        return self._select_rows(y, index, normalization)

    def _dense16(self, h: Tensor, index: Tensor, normalization: float | Tensor) -> Tensor:
        cache = self._inference_cache("dense16")
        if "dense16" not in cache:
            cache["dense16"] = self.weight.detach().half()
        with torch.cuda.device(h.device):
            y = _linear_f16_f32out(h.half().contiguous(), cache["dense16"], self.bias)
        return self._select_rows(y, index, normalization)

    def _select_rows(self, y: Tensor, index: Tensor, normalization: float | Tensor) -> Tensor:
        b, n = index.shape
        y = y.view(b, self.n_dets, self.n_orbitals, n)
        rows = index.long()[:, None, :, None].expand(b, self.n_dets, n, n)
        return (y.gather(2, rows).to(self.weight.dtype) * normalization).contiguous()

    def _prepare_inputs(self, h: Tensor, index: Tensor, normalization: float | Tensor) -> float | Tensor:
        """Validate indexed inputs and put a tensor scale on the parameter device."""
        if h.ndim != 2 or h.shape[1] != self.in_features:
            raise ValueError("Expected hidden features [batch, in_features]")
        if index.shape != (h.shape[0], self.n_columns) or index.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected int32 or int64 row indices [batch, n_columns]")
        if index.device != h.device or self.weight.device != h.device:
            raise ValueError("Hidden features, indices and Linear parameters must share a device")
        if isinstance(normalization, Tensor):
            if normalization.numel() != 1:
                raise ValueError("normalization must be scalar")
            normalization = normalization.to(device=h.device, dtype=self.weight.dtype).reshape(())
        return normalization

    def dispatch(self, h: Tensor, *, mixed_precision: bool = False, mcmc: bool = False) -> "ProjectionRoute":
        """Decide before any packing or grouping. B includes any spin-flipped partners."""
        b, hidden = h.shape
        n = self.n_columns
        q = self.n_dets * n
        if (
            triton is None
            or not h.is_cuda
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or self.weight.dtype != torch.float32
            or h.dtype not in (torch.float16, torch.float32)
            or not self.weight.is_contiguous()
            or (self.bias is not None and not self.bias.is_contiguous())
            or b == 0
            or max(h.numel(), self.weight.numel(), b * q * n) >= 2**31
        ):
            return ProjectionRoute("dense", False)

        dense = ProjectionRoute("dense", mixed_precision and hidden % 64 == 0)
        if self.projection == "dense" or (b < self.min_batch and (mcmc or self.projection == "auto")):
            return dense
        setting = self.tile or (self._fp16 if mixed_precision else self._fp32)
        if self.projection == "auto" and setting == "dense":
            return dense
        tile = setting if isinstance(setting, ProjectionTile) else ProjectionTile()

        single = q <= tile.bd
        supported = q <= tile.bd + 32 and hidden % tile.bk == 0
        lp = mixed_precision and supported
        if mcmc and not (lp and 128 <= q <= 160 and hidden % 32 == 0):
            return dense
        if not supported:
            return ProjectionRoute("q_loop", False, tile)
        return ProjectionRoute("single" if single else "wide", lp, tile)

    # Derived tensors stay outside state_dict, optimizer parameters and DDP broadcasts.
    def invalidate_cache(self) -> None:
        """Release the buffers, for example when moving the module to another device."""
        self._stamp = None
        self._cache.clear()

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        self.invalidate_cache()
        return super()._apply(fn, recurse=recurse)

    @staticmethod
    def _after_load(module: "ProjectedLinear", incompatible_keys: tuple[list[str], list[str]]) -> None:
        module.refresh_cache()

    def _parameter_stamp(self) -> tuple[int, torch.device, int, int, int | None]:
        return (
            id(self.weight),
            self.weight.device,
            self.weight._version,
            id(self.bias),
            None if self.bias is None else self.bias._version,
        )

    def _pack_weight(self, dest: Tensor, cache: dict[str, Tensor]) -> None:
        # If both precisions were requested, only permute once. Never allocate
        # a packed FP32 weight just to cast it to FP16.
        if dest.dtype == torch.float16 and "w32" in cache:
            dest.copy_(cache["w32"])
            return
        d, m, n, h = self.n_dets, self.n_orbitals, self.n_columns, self.in_features
        source = self.weight.detach().view(d, m, n, h)
        dest.view(m, d, n, h).copy_(source.transpose(0, 1))

    def _pack_bias(self, dest: Tensor) -> None:
        d, m, n = self.n_dets, self.n_orbitals, self.n_columns
        if self.bias is None:
            dest.zero_()
        else:
            dest.view(m, d, n).copy_(self.bias.detach().view(d, m, n).transpose(0, 1))

    @torch.inference_mode()
    def refresh_cache(self) -> None:
        """Update only materialized buffers in place, even if _version did not change."""
        cache = self._cache
        if not cache:
            return
        if self.weight.is_inference() or (self.bias is not None and self.bias.is_inference()):
            self.invalidate_cache()
            return
        if self.weight.dtype != torch.float32 or any(t.device != self.weight.device for t in cache.values()):
            self.invalidate_cache()
            return
        if "bias" in cache:
            self._pack_bias(cache["bias"])
        for key in ("w32", "w16"):
            if key in cache:
                self._pack_weight(cache[key], cache)
        if "dense16" in cache:
            cache["dense16"].copy_(self.weight)
        self._stamp = self._parameter_stamp()

    def _inference_cache(self, key: str) -> dict[str, Tensor]:
        # A compiled call can reuse an optimizer-managed, eagerly prepared buffer.
        # Otherwise derive from the live parameters without mutating Python state.
        if torch.compiler.is_compiling():
            return self._cache if self._managed and key in self._cache else {}
        if self.weight.is_inference() or (self.bias is not None and self.bias.is_inference()):
            return {}
        stamp = self._parameter_stamp()
        if self._stamp != stamp:
            if self._cache:
                self.refresh_cache()
            else:
                self._stamp = stamp
        return self._cache

    def _packed(self, lp: bool) -> tuple[Tensor, Tensor]:
        key = "w16" if lp else "w32"
        cache = self._inference_cache(key)
        if key not in cache:
            m, q = self.n_orbitals, self.n_dets * self.n_columns
            dtype = torch.float16 if lp else torch.float32
            weight = self.weight.new_empty((m, q, self.in_features), dtype=dtype)
            self._pack_weight(weight, cache)
            if "bias" not in cache:
                bias = self.weight.new_empty((m, q), dtype=torch.float32)
                self._pack_bias(bias)
                cache["bias"] = bias
            cache[key] = weight
        return cache[key], cache["bias"]


class ProjectionCaches:
    """Keep compiled projection heads current and invalidate lazy MP caches after updates."""

    def __init__(self, model: nn.Module) -> None:
        self._model = model
        modules = model.modules() if isinstance(model, nn.Module) else ()
        self.heads = tuple(m for m in modules if isinstance(m, ProjectedLinear))
        for head in self.heads:
            head._managed = True

    def refresh(self) -> None:
        """Run after the final parameter write, outside the compiled forward."""
        from pynqs.utils.mixed_precision import invalidate_mp_cache

        if isinstance(self._model, nn.Module):
            invalidate_mp_cache(self._model)
        for head in self.heads:
            head.refresh_cache()


# Tile configuration and dispatch result
@dataclass(frozen=True)
class ProjectionTile:
    """BT grouped rows, BD main output columns, BK hidden features per dot step."""

    bt: int = 64
    bd: int = 128
    bk: int = 32
    num_warps: int = 4
    num_stages: int = 2
    adaptive_tail: bool = True

    def __post_init__(self) -> None:
        if any(v not in (16, 32, 64, 128) for v in (self.bt, self.bd, self.bk)):
            raise ValueError("bt, bd and bk must be 16, 32, 64 or 128")
        if self.num_warps not in (1, 2, 4, 8) or self.num_stages < 1:
            raise ValueError("Invalid warp count or pipeline depth")

    @classmethod
    def from_env(cls, name: str) -> Self | Literal["dense"]:
        value = os.getenv(name, "").strip().lower()
        if not value:
            return cls()
        if value == "dense":
            return "dense"
        try:
            bt, bd, bk = map(int, value.split(","))
            return cls(bt, bd, bk)
        except ValueError as exc:
            raise ValueError(f"{name}={value!r}: expected dense or BT,BD,BK (16/32/64/128)") from exc

    def tail_width(self, q: int) -> int:
        return 16 if self.adaptive_tail and 0 < q - self.bd <= 16 else 32


class ProjectionRoute(NamedTuple):
    """Effective implementation and operand precision for one call."""

    kernel: str
    mixed: bool
    tile: ProjectionTile | None = None

    def launch_args(self, q: int) -> tuple[int, int, int, int, int, bool, int]:
        t = self.tile
        if t is None:
            raise ValueError("The dense route has no projection tile")
        return t.bt, t.bd, t.bk, t.num_warps, t.num_stages, self.kernel != "q_loop", t.tail_width(q)


# Orbital grouping and Triton implementation
@dataclass
class OccPlan:
    """Tile arrays for one (index) batch; capacity from shape metadata only."""

    tile_orb: Tensor  # (nt_cap,) int32
    tile_start: Tensor  # (nt_cap,) int32
    tile_len: Tensor  # (nt_cap,) int32, 0 marks sentinel tiles
    t_cfg: Tensor  # (B*Ne,) int32, config id of sorted record i
    t_slot: Tensor  # (B*Ne,) int32, original slot of sorted record i
    nt_cap: int


def occ_plan_capacity(batch: int, nele: int, nqubits: int, bt: int) -> int:
    """Upper bound on the tile count: sum_o ceil(c_o/BT) <= ceil(N/BT) + No."""
    return -(-batch * nele // bt) + nqubits


def build_occ_plan(index: Tensor, nqubits: int, bt: int) -> OccPlan:
    """Segment the (config, slot) records by orbital without host sync.

    ``index`` is (B, Ne) orbital ids (any integer dtype, get_index order).
    Every (config, slot) record appears in exactly one tile; each orbital's
    records occupy ``ceil(c_o/BT)`` consecutive tiles.
    """
    batch, nele = index.shape
    n = batch * nele
    device = index.device
    o = index.reshape(-1).to(torch.int32)

    counts = torch.zeros(nqubits, dtype=torch.int32, device=device)
    counts.scatter_add_(0, o.long(), torch.ones(n, dtype=torch.int32, device=device))

    order = torch.argsort(o, stable=True).to(torch.int32)
    t_cfg = order // nele
    t_slot = order % nele

    ntiles_o = (counts + (bt - 1)) // bt  # (No,) int32
    rec_end = torch.cumsum(counts, 0).to(torch.int32)
    rec_start = rec_end - counts
    tile_end = torch.cumsum(ntiles_o, 0).to(torch.int32)  # inclusive prefix

    nt_cap = occ_plan_capacity(batch, nele, nqubits, bt)
    g = torch.arange(nt_cap, dtype=torch.int32, device=device)
    # Owner of tile slot g: first orbital whose inclusive tile prefix exceeds g.
    owner = torch.searchsorted(tile_end, g, right=True).clamp_max(nqubits - 1).to(torch.int32)
    tile_first = tile_end - ntiles_o
    j = g - torch.gather(tile_first, 0, owner.long())  # tile index within orbital

    tile_orb = owner
    tile_start = torch.gather(rec_start, 0, owner.long()) + j * bt
    tile_len = (torch.gather(counts, 0, owner.long()) - j * bt).clamp_(0, bt)

    return OccPlan(tile_orb, tile_start, tile_len, t_cfg, t_slot, nt_cap)


if triton is not None:

    @triton.jit
    def _seg_gemm_kernel(
        h_ptr: Tensor,
        wblk_ptr: Tensor,
        bblk_ptr: Tensor,
        t_cfg_ptr: Tensor,
        t_slot_ptr: Tensor,
        tile_orb_ptr: Tensor,
        tile_start_ptr: Tensor,
        tile_len_ptr: Tensor,
        out_ptr: Tensor,
        nrm_ptr: Tensor,
        H: int,
        DNe: int,
        NE: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BD: tl.constexpr,
    ) -> None:
        nrm = tl.load(nrm_ptr)
        pid = tl.program_id(0)
        # Sentinel tiles (capacity padding / empty orbitals) have length 0; exit
        # before touching any orbital/config/slot-derived pointer.
        length = tl.load(tile_len_ptr + pid)
        if length <= 0:
            return
        orb = tl.load(tile_orb_ptr + pid)
        start = tl.load(tile_start_ptr + pid)

        rows = tl.arange(0, BT)
        rec = start + rows
        rmask = rows < length
        cfg = tl.load(t_cfg_ptr + rec, mask=rmask, other=0)
        slot = tl.load(t_slot_ptr + rec, mask=rmask, other=0)

        for q0 in range(0, DNe, BD):
            offs_q = q0 + tl.arange(0, BD)
            qmask = offs_q < DNe
            acc = tl.zeros((BT, BD), dtype=tl.float32)
            for k0 in range(0, H, BK):
                offs_k = k0 + tl.arange(0, BK)
                kmask = offs_k < H
                h_t = tl.load(
                    h_ptr + cfg[:, None] * H + offs_k[None, :],
                    mask=rmask[:, None] & kmask[None, :],
                    other=0.0,
                )
                w_t = tl.load(
                    wblk_ptr + orb * DNe * H + offs_q[:, None] * H + offs_k[None, :],
                    mask=qmask[:, None] & kmask[None, :],
                    other=0.0,
                )
                acc += tl.dot(h_t, tl.trans(w_t), input_precision="ieee")
            bias = tl.load(bblk_ptr + orb * DNe + offs_q, mask=qmask, other=0.0)
            acc = (acc + bias[None, :].to(tl.float32)) * nrm
            # out[b, d, s, e] laid out contiguously as (B, D, Ne, Ne); q = d*Ne + e.
            d = offs_q // NE
            e = offs_q % NE
            out_off = cfg[:, None] * (DNe * NE) + d[None, :] * (NE * NE) + slot[:, None] * NE + e[None, :]
            tl.store(
                out_ptr + out_off,
                acc.to(out_ptr.dtype.element_ty),
                mask=rmask[:, None] & qmask[None, :],
            )

    @triton.jit
    def _seg_gemm_wa_kernel(
        h_ptr: Tensor,
        wblk_ptr: Tensor,
        bblk_ptr: Tensor,
        t_cfg_ptr: Tensor,
        t_slot_ptr: Tensor,
        tile_orb_ptr: Tensor,
        tile_start_ptr: Tensor,
        tile_len_ptr: Tensor,
        out_ptr: Tensor,
        nrm_ptr: Tensor,
        HH: tl.constexpr,
        DNEC: tl.constexpr,
        NEC: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BDQ: tl.constexpr,
        LP: tl.constexpr,
        TAIL: tl.constexpr,
    ) -> None:
        """W as the left operand. Main and optional tail share the gathered hidden tile."""
        pid = tl.program_id(0)
        length = tl.load(tile_len_ptr + pid)
        if length <= 0:
            return
        orb = tl.load(tile_orb_ptr + pid)
        start = tl.load(tile_start_ptr + pid)
        nrm = tl.load(nrm_ptr)

        rows = tl.arange(0, BT)
        rec = start + rows
        rmask = rows < length
        cfg = tl.load(t_cfg_ptr + rec, mask=rmask, other=0)
        slot = tl.load(t_slot_ptr + rec, mask=rmask, other=0)

        q = tl.arange(0, BDQ)
        # The compiler eliminates the entire tail for a single masked block.
        if DNEC <= BDQ:
            qmask = q < DNEC
        else:
            qmask = q < BDQ
        qt = BDQ + tl.arange(0, TAIL)
        tmask = qt < DNEC
        acc_m = tl.zeros((BDQ, BT), dtype=tl.float32)
        if DNEC > BDQ:
            acc_t = tl.zeros((TAIL, BT), dtype=tl.float32)
        wbase = wblk_ptr + orb * DNEC * HH
        for k0 in range(0, HH, BK):
            offs_k = k0 + tl.arange(0, BK)
            h_t = tl.load(
                h_ptr + cfg[:, None] * HH + offs_k[None, :],
                mask=rmask[:, None],
                other=0.0,
            )
            hT = tl.trans(h_t)
            w_m = tl.load(wbase + q[:, None] * HH + offs_k[None, :], mask=qmask[:, None], other=0.0)
            if DNEC > BDQ:
                w_t = tl.load(wbase + qt[:, None] * HH + offs_k[None, :], mask=tmask[:, None], other=0.0)
            if LP:
                acc_m += tl.dot(w_m, hT)
                if DNEC > BDQ:
                    acc_t += tl.dot(w_t, hT)
            else:
                acc_m += tl.dot(w_m, hT, input_precision="ieee")
                if DNEC > BDQ:
                    acc_t += tl.dot(w_t, hT, input_precision="ieee")

        bias = tl.load(bblk_ptr + orb * DNEC + q, mask=qmask, other=0.0).to(tl.float32)
        acc_m = (acc_m + bias[:, None]) * nrm
        dq = q // NEC
        eq = q % NEC
        out_off_m = (
            cfg[None, :] * (DNEC * NEC) + dq[:, None] * (NEC * NEC) + slot[None, :] * NEC + eq[:, None]
        )
        tl.store(
            out_ptr + out_off_m, acc_m.to(out_ptr.dtype.element_ty), mask=rmask[None, :] & qmask[:, None]
        )
        if DNEC > BDQ:
            bias_t = tl.load(bblk_ptr + orb * DNEC + qt, mask=tmask, other=0.0).to(tl.float32)
            acc_t = (acc_t + bias_t[:, None]) * nrm
            dqt = qt // NEC
            eqt = qt % NEC
            out_off_t = (
                cfg[None, :] * (DNEC * NEC) + dqt[:, None] * (NEC * NEC) + slot[None, :] * NEC + eqt[:, None]
            )
            tl.store(
                out_ptr + out_off_t, acc_t.to(out_ptr.dtype.element_ty), mask=rmask[None, :] & tmask[:, None]
            )

    @triton.jit
    def _linear_f16_f32out_kernel(
        a_ptr: Tensor,
        w_ptr: Tensor,
        bias_ptr: Tensor,
        c_ptr: Tensor,
        M: int,
        N: int,
        K: int,
        sam: int,
        sak: int,
        swn: int,
        swk: int,
        scm: int,
        scn: int,
        has_bias: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        grid_m = tl.cdiv(M, BM)
        grid_n = tl.cdiv(N, BN)
        width = GROUP * grid_n
        group_id = pid // width
        group_size = tl.minimum(grid_m - group_id * GROUP, GROUP)
        pid_m = group_id * GROUP + (pid % group_size)
        pid_n = (pid % width) // group_size

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        a_ptrs = a_ptr + rm[:, None] * sam + rk[None, :] * sak
        w_ptrs = w_ptr + rn[None, :] * swn + rk[:, None] * swk
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(0, K, BK):
            a = tl.load(a_ptrs, mask=rm[:, None] < M, other=0.0)
            w = tl.load(w_ptrs, mask=rn[None, :] < N, other=0.0)
            acc += tl.dot(a, w)
            a_ptrs += BK * sak
            w_ptrs += BK * swk
        if has_bias:
            acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
        # C offsets must be widened before the stride multiply: rm*scm reaches
        # 2^31 at M*N >= 2**31 (M >= 90566 for the production N=23712), and the
        # int32 overflow silently corrupts unrelated memory (observed VMFault).
        # A/W offsets stay int32: they are bounded by M*K and N*K, safe for any
        # M below ~3M at K=704.
        c = c_ptr + rm[:, None].to(tl.int64) * scm + rn[None, :].to(tl.int64) * scn
        tl.store(c, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

    def _linear_f16_f32out(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        """FP16 operands, FP32 accumulation, master bias and output."""
        assert weight.dtype == torch.float16 and x.dtype == torch.float16
        M, K = x.shape
        N = weight.shape[0]
        assert K % 64 == 0, f"mp triton f32out: K={K} must be a multiple of BLOCK_K=64"
        out = torch.empty(M, N, device=x.device, dtype=torch.float32)
        BM, BN, BK, GROUP = 128, 128, 64, 6
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_f16_f32out_kernel[grid](
            x,
            weight,
            bias if bias is not None else x,
            out,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            has_bias=bias is not None,
            BM=BM,
            BN=BN,
            BK=BK,
            GROUP=GROUP,
            num_warps=4,
            num_stages=2,
        )
        return out


def _project(
    h: Tensor,
    index: Tensor,
    weight: Tensor,
    bias: Tensor,
    nrm: Tensor,
    bt: int,
    bd: int,
    bk: int,
    num_warps: int,
    num_stages: int,
    wide: bool,
    tail: int,
) -> Tensor:
    """Inference only. The packed weight has axes [orbital, determinant * column, hidden]."""
    plan = build_occ_plan(index, weight.shape[0], bt)
    return _launch(h, index, weight, bias, nrm, plan, bt, bd, bk, num_warps, num_stages, wide, tail)


def _launch(
    h: Tensor,
    index: Tensor,
    weight: Tensor,
    bias: Tensor,
    nrm: Tensor,
    plan: OccPlan,
    bt: int,
    bd: int,
    bk: int,
    num_warps: int,
    num_stages: int,
    wide: bool,
    tail: int,
) -> Tensor:
    """Shared launch for the module and kernel-only timings with a precomputed plan."""
    _, q, hidden = weight.shape
    b, n = index.shape
    out = bias.new_empty(b, q // n, n, n)
    args = (h, weight, bias, plan.t_cfg, plan.t_slot, plan.tile_orb, plan.tile_start, plan.tile_len, out, nrm)
    grid = (plan.nt_cap,)
    with torch.cuda.device(h.device):
        if wide:
            _seg_gemm_wa_kernel[grid](
                *args,
                HH=hidden,
                DNEC=q,
                NEC=n,
                BT=bt,
                BK=bk,
                BDQ=bd,
                LP=h.dtype == torch.float16,
                TAIL=tail,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            _seg_gemm_kernel[grid](
                *args,
                hidden,
                q,
                NE=n,
                BT=bt,
                BK=bk,
                BD=bd,
                num_warps=num_warps,
                num_stages=num_stages,
            )
    return out


# Keep the data-dependent plan and Triton grid outside Dynamo, as in LeanNQS.
if triton is not None and hasattr(torch.library, "custom_op"):
    _project = torch.library.custom_op("pynqs::nnbf_projected_linear", mutates_args=())(_project)

    @_project.register_fake
    def _project_fake(
        h: Tensor,
        index: Tensor,
        weight: Tensor,
        bias: Tensor,
        nrm: Tensor,
        bt: int,
        bd: int,
        bk: int,
        num_warps: int,
        num_stages: int,
        wide: bool,
        tail: int,
    ) -> Tensor:
        n = index.shape[1]
        return bias.new_empty(h.shape[0], weight.shape[1] // n, n, n)
