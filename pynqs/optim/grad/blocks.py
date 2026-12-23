"""Trainable-parameter partitions and their model-order vector layout."""

from dataclasses import dataclass
from typing import TypeAlias

from torch import Tensor
from torch.nn import Module

from ..config import validate_parameter_groups

BlockKey: TypeAlias = tuple[str, ...]


@dataclass(frozen=True)
class ParameterBlock:
    name: str
    param_indices: tuple[int, ...]
    param_names: BlockKey
    flat_slices: tuple[slice, ...]
    numel: int

    @property
    def key(self) -> BlockKey:
        """Identify state by parameter names and order; name is a display label."""
        return self.param_names

    def put(self, target: Tensor, vector: Tensor) -> None:
        if vector.numel() != self.numel:
            raise ValueError(f"Block {self.name} expects {self.numel} values, got {vector.numel()}")
        start = 0
        for part in self.flat_slices:
            size = part.stop - part.start
            target[part].copy_(vector[start : start + size])
            start += size


def build_parameter_blocks(
    model: Module,
    layer_sr: bool = False,
    layer_groups: list[list[int]] | None = None,
) -> list[ParameterBlock]:
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters found for SR")
    if layer_groups is not None:
        validate_parameter_groups(layer_groups, len(trainable))
        groups = [(f"group_{index}", group) for index, group in enumerate(layer_groups)]
    elif layer_sr:
        by_module: dict[str, list[int]] = {}
        for index, (name, _) in enumerate(trainable):
            parent = name.rsplit(".", 1)[0] if "." in name else "<root>"
            by_module.setdefault(parent, []).append(index)
        groups = list(by_module.items())
    else:
        groups = [("full", list(range(len(trainable))))]
    slices, start = [], 0
    for _, param in trainable:
        slices.append(slice(start, start + param.numel()))
        start += param.numel()
    return [
        ParameterBlock(
            name=name,
            param_indices=tuple(indices),
            param_names=tuple(trainable[index][0] for index in indices),
            flat_slices=tuple(slices[index] for index in indices),
            numel=sum(trainable[index][1].numel() for index in indices),
        )
        for name, indices in groups
    ]


def get_default_layer_groups(model: Module) -> list[list[int]]:
    """Return default groups of trainable-parameter tensor indices.

    Groups follow immediate owning modules. Inspect or customize the returned
    lists, then pass them to SRConfig.layer_groups.
    """
    return [list(block.param_indices) for block in build_parameter_blocks(model, layer_sr=True)]


def format_layer_groups(model: Module, layer_groups: list[list[int]] | None = None) -> str:
    """Describe explicit groups, or default owning-module groups when None."""
    blocks = build_parameter_blocks(model, layer_sr=True, layer_groups=layer_groups)
    lines = ["SR parameter blocks:"]
    for block in blocks:
        lines.append(f"{block.name}: indices={list(block.param_indices)}, numel={block.numel}")
        lines.extend(
            f"  [{index}] {name}" for index, name in zip(block.param_indices, block.param_names, strict=True)
        )
    return "\n".join(lines)
