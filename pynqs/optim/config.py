"""Configuration dataclasses for VMC optimizers and SR solvers."""

import math
from numbers import Real
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

__all__ = ["IterativeConfig", "TraceConfig", "SRConfig", "LMConfig", "RGNConfig"]


@dataclass
class IterativeConfig:
    """Numerical iteration settings; solve space belongs to SRConfig.

    fp64_inner_products controls scalar inner products, not Jacobian storage.
    ``tol`` is a relative residual for CG and, for LSMR, the single tolerance
    that plays both of SciPy ``lsmr``'s roles (``atol`` and ``btol``), so the
    two methods' tolerances are not interchangeable; see
    ``docs/source/tutorials/optim.rst``.
    """

    method: Literal["cg", "lsmr"] = "cg"
    tol: float = 1e-5
    max_iter: int | None = 500
    warm_start: bool = True
    fp64_inner_products: bool = True

    def __post_init__(self) -> None:
        self.method = self.method.lower()
        self.validate()

    def validate(self) -> None:
        if self.method not in ("cg", "lsmr"):
            raise ValueError("Iterative method must be 'cg' or 'lsmr'")
        if not math.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("Iterative tol must be positive and finite")
        if self.max_iter is not None and (not isinstance(self.max_iter, int) or self.max_iter <= 0):
            raise ValueError("Iterative max_iter must be a positive integer or None")


@dataclass
class TraceConfig:
    estimator: Literal["hutchinson", "exact"] = "hutchinson"
    update_interval: int = 10
    batch_size: int = 128
    num_probes: int = 8
    probe_batch_size: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        self.estimator = self.estimator.lower()
        self.validate()

    def validate(self) -> None:
        if self.estimator not in ("hutchinson", "exact"):
            raise ValueError("Trace estimator must be 'hutchinson' or 'exact'")
        for name in ("update_interval", "batch_size", "num_probes", "probe_batch_size"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.seed, int):
            raise ValueError("Trace seed must be an integer")


def validate_parameter_groups(groups: list[list[int]], n_params: int | None = None) -> None:
    """Validate disjoint groups; model binding additionally checks full coverage."""
    if not groups or any(not group for group in groups):
        raise ValueError("layer_groups must contain nonempty groups")
    indices = [index for group in groups for index in group]
    if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
        raise TypeError("layer_groups must contain integer parameter indices")
    if any(index < 0 for index in indices):
        raise ValueError("layer_groups indices must be non-negative")
    if len(set(indices)) != len(indices):
        raise ValueError("layer_groups must not contain duplicate parameter indices")
    if n_params is not None and set(indices) != set(range(n_params)):
        raise ValueError(f"layer_groups must cover all {n_params} trainable parameter tensors exactly once")


def resolve_sr_space(space: str, n_samples: int, n_params: int) -> Literal["sample", "parameter"]:
    if space not in ("auto", "sample", "parameter"):
        raise ValueError("space must be 'auto', 'sample' or 'parameter'")
    if space != "auto":
        return space
    return "parameter" if n_params <= n_samples else "sample"


def _positive_damping(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("SR damping must be a real number or a callable returning one")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"SR damping must be positive and finite, got {value}")
    return value


@dataclass
class SRConfig:
    """SR solve space and numerical settings.

    auto chooses the smaller space for each block. LayerSR uses direct solves;
    LSMR and warm starts use parameter space. Damping is strictly positive.
    """

    layer_sr: bool = False
    layer_groups: list[list[int]] | None = None
    space: Literal["auto", "sample", "parameter"] = "auto"
    damping: float | Callable[[int], float] = 1e-4
    damping_mode: Literal["absolute", "relative"] = "absolute"
    solver: Literal["direct", "iterative"] = "direct"
    iterative: IterativeConfig = field(default_factory=IterativeConfig)
    trace: TraceConfig = field(default_factory=TraceConfig)

    def __post_init__(self) -> None:
        self.space = self.space.lower()
        self.solver = self.solver.lower()
        self.damping_mode = self.damping_mode.lower()
        if self.layer_groups is not None:
            self.layer_groups = [list(group) for group in self.layer_groups]
        self.validate()

    @property
    def layered(self) -> bool:
        return self.layer_sr or self.layer_groups is not None

    def validate(self) -> None:
        if self.space not in ("auto", "sample", "parameter"):
            raise ValueError("space must be 'auto', 'sample' or 'parameter'")
        if self.solver not in ("direct", "iterative"):
            raise ValueError("solver must be 'direct' or 'iterative'")
        if self.damping_mode not in ("absolute", "relative"):
            raise ValueError("damping_mode must be 'absolute' or 'relative'")
        if not isinstance(self.iterative, IterativeConfig) or not isinstance(self.trace, TraceConfig):
            raise TypeError("iterative and trace must be IterativeConfig and TraceConfig instances")
        self.iterative.validate()
        self.trace.validate()
        if not callable(self.damping):
            _positive_damping(self.damping)
        if self.layer_groups is not None:
            validate_parameter_groups(self.layer_groups)
        if self.layered and self.solver != "direct":
            raise ValueError("LayerSR supports direct solving only")
        if self.solver == "iterative" and self.iterative.method == "lsmr":
            if self.space == "sample":
                raise ValueError("LSMR supports parameter space only")

    def resolve_space(self, n_samples: int, n_params: int) -> Literal["sample", "parameter"]:
        if self.solver == "iterative" and self.iterative.method == "lsmr":
            return "parameter"
        return resolve_sr_space(self.space, n_samples, n_params)

    def damping_at(self, step: int) -> float:
        """Evaluate once per stage/update, before sharing with its blocks and logs."""
        return _positive_damping(self.damping(step) if callable(self.damping) else self.damping)


@dataclass
class LMConfig:
    delta: float | Callable[[int], float] = 0.1

    def get_delta(self, step: int) -> float:
        if callable(self.delta):
            delta = float(self.delta(step))
        else:
            initial_delta = float(self.delta)
            if not math.isfinite(initial_delta) or initial_delta < 0:
                raise ValueError(f"lm delta must be a non-negative finite value, got {initial_delta}")
            delta = max(initial_delta * 0.9**step, 1.0e-6)
        if not math.isfinite(delta) or delta < 0:
            raise ValueError(f"lm delta must be a non-negative finite value, got {delta}")
        return delta


@dataclass
class RGNConfig:
    epsilon: float | Callable[[int], float] = 1.0
    delta: float | Callable[[int], float] = 0.0
    damping_lambda: float | Callable[[int], float] = 1.0e-3

    def get_epsilon(self, step: int) -> float:
        epsilon = float(self.epsilon(step) if callable(self.epsilon) else self.epsilon)
        if not (math.isinf(epsilon) and epsilon > 0) and (not math.isfinite(epsilon) or epsilon <= 0):
            raise ValueError(f"rgn epsilon must be positive finite or +inf, got {epsilon}")
        return epsilon

    def get_delta(self, step: int) -> float:
        delta = float(self.delta(step) if callable(self.delta) else self.delta)
        if not math.isfinite(delta) or delta < 0:
            raise ValueError(f"rgn delta must be a non-negative finite value, got {delta}")
        return delta

    def get_damping_lambda(self, step: int) -> float:
        damping_lambda = float(
            self.damping_lambda(step) if callable(self.damping_lambda) else self.damping_lambda
        )
        if not math.isfinite(damping_lambda) or damping_lambda <= 0:
            raise ValueError(f"rgn damping_lambda must be a positive finite value, got {damping_lambda}")
        return damping_lambda
