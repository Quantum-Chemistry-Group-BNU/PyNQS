"""Stage-scoped MPLinear, adapted from LeanNQS utils/mixed_precision.py (Apache-2.0).

The original parameters, optimizer references and checkpoint keys stay FP32.
MCMC and ELOC reuse detached operands until the master parameters change.
After manual writes through .data, call invalidate_mp_cache(model).
"""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import NamedTuple, Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MPLinear(nn.Linear):
    """Use cached FP16 operands only inside no-grad MCMC and ELOC stages."""

    _active = False
    _f32out = False
    _lp_weight = None
    _lp_bias = None
    _stamp = None

    @classmethod
    def from_linear(cls, layer: nn.Linear, f32out: bool) -> Self:
        # Keep the original parameter objects and hooks, including DDP references.
        result = cls.__new__(cls)
        result.__dict__.update(layer.__dict__)
        result._f32out = f32out
        result.register_load_state_dict_post_hook(MPLinear._after_load)
        return result

    @staticmethod
    def _after_load(module: "MPLinear", incompatible_keys: tuple[list[str], list[str]]) -> None:
        module._stamp = None

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        self._stamp = self._lp_weight = self._lp_bias = None
        return super()._apply(fn, recurse=recurse)

    def _parameter_stamp(self) -> tuple[int, int, torch.device, torch.dtype, int, int | None] | None:
        weight = self.weight
        bias = None if self._f32out else self.bias
        if weight.is_inference() or (bias is not None and bias.is_inference()):
            return None
        return (
            id(weight),
            weight._version,
            weight.device,
            weight.dtype,
            id(bias),
            None if bias is None else bias._version,
        )

    @staticmethod
    def _copy_operand(cache: Tensor | None, source: Tensor | None) -> Tensor | None:
        if source is None:
            return None
        if cache is None or cache.device != source.device or cache.shape != source.shape:
            cache = torch.empty_like(source, dtype=torch.float16)
        return cache.copy_(source.detach())

    @torch.inference_mode()
    def refresh(self) -> None:
        """Force an in-place refresh, even after unversioned writes."""
        self._lp_weight = self._copy_operand(self._lp_weight, self.weight)
        self._lp_bias = None if self._f32out else self._copy_operand(self._lp_bias, self.bias)
        self._stamp = self._parameter_stamp()

    def forward(self, x: Tensor) -> Tensor:
        if not self._active or torch.is_grad_enabled():
            return F.linear(x, self.weight, self.bias)
        if self._f32out:
            from pynqs.ansatz.backflow import projected_linear as pl

            if pl.triton is not None and self.in_features % 64 == 0:
                return pl._linear_f16_f32out(x.half(), self._lp_weight, self.bias)
            return F.linear(x.float(), self.weight, self.bias)
        return F.linear(x.half(), self._lp_weight, self._lp_bias)


class _MPPlan(NamedTuple):
    layers: tuple[MPLinear, ...]
    samplers: tuple[nn.Module, ...]


def _root(model: nn.Module) -> nn.Module:
    # Sampling often receives the unwrapped module while the optimizer owns DDP.
    model = getattr(model, "_orig_mod", model)
    if isinstance(model, nn.parallel.DistributedDataParallel):
        model = model.module
    return getattr(model, "_orig_mod", model)


def _plan(model: nn.Module, *, rebuild: bool = False) -> _MPPlan:
    plan = vars(model).get("_pynqs_mp_plan")
    if plan is not None and not rebuild:
        return plan

    from pynqs.ansatz.backflow.NN_blocks import Block_Sequential, MLP, ResNet
    from pynqs.ansatz.backflow.WF_blocks import NNBF, SAAM_NNBF, SP_NNBF

    heads = []
    samplers = []
    for wf in model.modules():
        if type(wf) not in (NNBF, SP_NNBF, SAAM_NNBF):
            continue
        if type(wf) is NNBF and wf is not model:
            samplers.append(wf)
        block = wf.NN_block
        if isinstance(block, Block_Sequential):
            block = block.blocks[-1]
        if type(block) not in (MLP, ResNet) or block.use_head_param_norm:
            continue
        # All supported dense orbital heads retain the master bias and FP32
        # output. ProjectedLinear manages its own FP32 writeback.
        for group in (block.hidden_layer, getattr(block, "res_layer", ())):
            for i, layer in enumerate(group):
                if type(layer) is nn.Linear:
                    f32out = layer is block.last_hidden_layer
                    layer = group[i] = MPLinear.from_linear(layer, f32out)
                if isinstance(layer, MPLinear):
                    heads.append(layer)
    if not heads:
        raise ValueError("Mixed precision requires a supported NNBF orbital MLP or ResNet")
    # The plan only references children, never the root itself. It registers
    # no new parameters or submodules and is omitted from state_dict.
    plan = _MPPlan(tuple(dict.fromkeys(heads)), tuple(samplers))
    model._pynqs_mp_plan = plan
    return plan


def mp_setup(model: nn.Module, *, rebuild: bool = False) -> list[MPLinear]:
    """Prepare once. Pass rebuild=True after replacing modules in the model."""
    return list(_plan(_root(model), rebuild=rebuild).layers)


def invalidate_mp_cache(model: nn.Module) -> None:
    """Mark converted layers dirty without allocating buffers or scanning the model."""
    plan = vars(_root(model)).get("_pynqs_mp_plan")
    if plan is not None:
        for layer in plan.layers:
            layer._stamp = None


def mp_eloc_stage(model: nn.Module, enabled: bool = True) -> AbstractContextManager[None]:
    return _mp_stage(model, enabled, sampling=False)


def mp_mcmc_stage(model: nn.Module, enabled: bool = True) -> AbstractContextManager[None]:
    return _mp_stage(model, enabled, sampling=True)


@contextmanager
def _mp_stage(model: nn.Module, enabled: bool, sampling: bool) -> Iterator[None]:
    """Prepare changed layers outside compiled forwards and restore master execution on exit."""
    if not enabled:
        yield
        return
    if torch.is_autocast_enabled():
        raise RuntimeError("MPLinear manages its own precision. Disable CUDA autocast.")
    with torch.no_grad():
        from pynqs.ansatz.backflow.WF_blocks import NNBF

        model = _root(model)
        layers, samplers = _plan(model)
        if not sampling:
            samplers = ()
        elif type(model) is NNBF:
            samplers = (model, *samplers)
        if any(not layer.weight.is_cuda or layer.weight.dtype != torch.float32 for layer in layers):
            raise ValueError("Mixed precision requires CUDA FP32 master parameters")
        if any(layer._active for layer in layers):
            raise RuntimeError("Nested Mixed precision on the same model")
        for layer in layers:
            if layer._stamp is None or layer._stamp != layer._parameter_stamp():
                layer.refresh()
        for layer in layers:
            layer._active = True
        for wf in samplers:
            wf._mp_sampling = True
        previous = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            yield
        finally:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = previous
            for layer in layers:
                layer._active = False
            for wf in samplers:
                wf._mp_sampling = False
