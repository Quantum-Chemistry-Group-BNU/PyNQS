"""Shared log-derivative JVP/VJP operators and VJP cache for SR."""

from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor
from torch.func import functional_call, grad, jvp, vjp, vmap
from torch.nn import Module
from torch.nn.parallel import DistributedDataParallel as DDP

from pynqs.config import dtype_config
from pynqs.distributed import all_gather_tensor, all_to_all_tensor, get_rank, get_world_size
from pynqs.linalg import LinearOperator, SolveSpace, VectorLayout


def _unwrapped_module(model: DDP | Module) -> Module:
    return model.module if isinstance(model, DDP) else model


@dataclass
class _CachedVJPChunk:
    start: int
    end: int
    dtype: torch.dtype
    vjp_func: Callable[[Tensor], tuple[OrderedDict[str, Tensor]]]


class LogDerivative:
    """Derivatives of log|psi|, or psi when log_derivative=False.

    dtype controls derivative storage, not model precision.
    weighted() creates the centered, probability-weighted operator used by SR.
    """

    def __init__(
        self,
        model: DDP | Module,
        sample: Tensor,
        dtype: torch.dtype | None = None,
        real_wavefunction_only: bool = False,
        parameter_names: list[str] | None = None,
        allow_complex_parameters: bool = False,
        log_derivative: bool = True,
    ) -> None:
        self.module = _unwrapped_module(model)
        self.sample = sample
        self.dtype = dtype_config.real_dtype if dtype is None else dtype
        self.real_wavefunction_only = real_wavefunction_only
        self.log_derivative = log_derivative
        all_params = OrderedDict((name, p.detach()) for name, p in self.module.named_parameters())
        if parameter_names is not None:
            names = parameter_names
        else:
            names = [name for name, p in self.module.named_parameters() if p.requires_grad]
        self.params = OrderedDict((name, all_params[name]) for name in names)
        self.frozen = {name: p for name, p in all_params.items() if name not in self.params}
        self.buffers = OrderedDict((name, buffer.detach()) for name, buffer in self.module.named_buffers())
        if not self.params:
            raise ValueError("No trainable parameters found for iterative minSR")
        if not allow_complex_parameters and any(param.is_complex() for param in self.params.values()):
            raise NotImplementedError("iterative minSR currently supports real parameters only")

        first_param = next(iter(self.params.values()))
        self.param_dtype = first_param.dtype
        self.param_layout: list[tuple[str, torch.Size, slice]] = []
        pointer = 0
        for name, param in self.params.items():
            next_pointer = pointer + param.numel()
            self.param_layout.append((name, param.shape, slice(pointer, next_pointer)))
            pointer = next_pointer
        self.num_params = pointer
        self._vjp_cache: list[_CachedVJPChunk] | None = None

    def weighted(
        self,
        prob: Tensor,
        batch_size: int,
        *,
        cache_vjp: bool = True,
        keep_rows: bool = True,
        sample_layout: VectorLayout | None = None,
    ) -> "SRJacobian":
        """Construct a lazy SRJacobian sharing this derivative engine."""
        return SRJacobian(
            self, prob, batch_size, cache_vjp=cache_vjp, keep_rows=keep_rows, sample_layout=sample_layout
        )

    def clear_vjp_cache(self) -> None:
        self._vjp_cache = None

    def log_abs(self, params: OrderedDict[str, Tensor], samples: Tensor) -> Tensor:
        values = functional_call(self.module, ({**self.frozen, **params}, self.buffers), (samples,))
        if self.real_wavefunction_only and values.is_complex():
            raise NotImplementedError("SR currently supports real wavefunctions only")
        return values.abs().log() if self.log_derivative else values

    def iter_rows(self, batch_size: int) -> Iterator[tuple[int, Tensor]]:
        """Yield log-amplitude or amplitude derivative rows, shape (batch, P)."""

        def forward(params, sample):
            return self.log_abs(params, sample).reshape(())

        for start in range(0, self.sample.size(0), batch_size):
            with torch.enable_grad():
                derivatives = vmap(grad(forward), in_dims=(None, 0))(
                    self.params, self.sample[start : start + batch_size]
                )
            size = min(batch_size, len(self.sample) - start)
            # Copy/cast directly into the flat result, avoiding cat(model_dtype)
            # followed by a second full-batch allocation for dtype conversion.
            rows = torch.empty((size, self.num_params), dtype=self.dtype, device=self.sample.device)
            for name, _, part in self.param_layout:
                rows[:, part].copy_(derivatives.pop(name).reshape(size, -1))
            yield start, rows
            del rows

    def rows(self, batch_size: int, store_on_cpu: bool = False) -> Tensor:
        device = torch.device("cpu") if store_on_cpu else self.sample.device
        rows = torch.empty((len(self.sample), self.num_params), dtype=self.dtype, device=device)
        for start, batch in self.iter_rows(batch_size):
            rows[start : start + len(batch)].copy_(batch)
            del batch
        return rows

    def new_flat(self, device: torch.device, dtype: torch.dtype | None = None) -> Tensor:
        return torch.zeros(self.num_params, device=device, dtype=self.dtype if dtype is None else dtype)

    def accumulate_params_(self, target: Tensor, params: OrderedDict[str, Tensor]) -> None:
        for name, _, param_slice in self.param_layout:
            grad_block = params[name].reshape(-1)
            # add_ promotes lower precision inputs during accumulation. Preserve
            # the original rounding before addition when narrowing is required.
            if (
                grad_block.dtype != target.dtype
                and torch.promote_types(grad_block.dtype, target.dtype) != target.dtype
            ):
                grad_block = grad_block.to(target.dtype)
            target[param_slice].add_(grad_block)

    def unflatten(self, flat: Tensor) -> OrderedDict[str, Tensor]:
        flat = flat.to(dtype=self.param_dtype)
        return OrderedDict(
            (name, flat[param_slice].reshape(shape)) for name, shape, param_slice in self.param_layout
        )

    def vjp_params(self, samples: Tensor, cotangent: Tensor) -> OrderedDict[str, Tensor]:
        def forward(params: OrderedDict[str, Tensor]) -> Tensor:
            return self.log_abs(params, samples).reshape(-1)

        with torch.enable_grad():
            values, vjp_func = vjp(forward, self.params)
            (param_vjp,) = vjp_func(cotangent.to(dtype=values.dtype))
        return param_vjp

    def accumulate_vjp_(self, target: Tensor, samples: Tensor, cotangent: Tensor) -> None:
        self.accumulate_params_(target, self.vjp_params(samples, cotangent))

    def cached_vjp_params(self, chunk: _CachedVJPChunk, cotangent: Tensor) -> OrderedDict[str, Tensor]:
        with torch.enable_grad():
            (param_vjp,) = chunk.vjp_func(cotangent.to(dtype=chunk.dtype))
        return param_vjp

    def accumulate_cached_vjp_(self, target: Tensor, chunk: _CachedVJPChunk, cotangent: Tensor) -> None:
        self.accumulate_params_(target, self.cached_vjp_params(chunk, cotangent))

    def jvp_from_tangent(
        self, samples: Tensor, tangent: OrderedDict[str, Tensor], *, out: Tensor | None = None
    ) -> Tensor:
        def forward(params: OrderedDict[str, Tensor]) -> Tensor:
            return self.log_abs(params, samples).reshape(-1)

        with torch.enable_grad():
            _, tangent_out = jvp(forward, (self.params,), (tangent,))
        if out is not None:
            return out.copy_(tangent_out)
        return tangent_out.to(dtype=self.dtype)

    def build_vjp_cache(self, batch_size: int) -> None:
        chunks = []
        for start in range(0, self.sample.size(0), batch_size):
            end = min(start + batch_size, self.sample.size(0))
            samples = self.sample[start:end]

            def forward(params: OrderedDict[str, Tensor], samples: Tensor = samples) -> Tensor:
                return self.log_abs(params, samples).reshape(-1)

            with torch.enable_grad():
                values, vjp_func = vjp(forward, self.params)
            chunks.append(_CachedVJPChunk(start=start, end=end, dtype=values.dtype, vjp_func=vjp_func))
        self._vjp_cache = chunks

    def has_vjp_cache(self) -> bool:
        return self._vjp_cache is not None

    def vjp_cache_chunks(self) -> list[_CachedVJPChunk]:
        if self._vjp_cache is None:
            raise RuntimeError("VJP cache has not been built")
        return self._vjp_cache


@torch.no_grad()
def _build_mean_grad(engine: LogDerivative, prob: Tensor, batch_size: int) -> Tensor:
    mean_grad = engine.new_flat(device=prob.device)
    if engine.has_vjp_cache():
        for chunk in engine.vjp_cache_chunks():
            engine.accumulate_cached_vjp_(mean_grad, chunk, prob[chunk.start : chunk.end])
    else:
        for start in range(0, prob.numel(), batch_size):
            end = min(start + batch_size, prob.numel())
            engine.accumulate_vjp_(mean_grad, engine.sample[start:end], prob[start:end])
    dist.all_reduce(mean_grad, op=dist.ReduceOp.SUM)
    return mean_grad


class _MatrixFreeWeightedDerivative:
    """Apply A = diag(sqrt(p)) (O - 1 mu.T) without storing its matrix.

    mu = O.T @ p is global. Parameter vectors are replicated; sample vectors
    contain only the local rank's rows. All formulas refer to the real SR path.
    """

    def __init__(
        self,
        engine: LogDerivative,
        prob: Tensor,
        batch_size: int,
        mean_grad: Tensor | None = None,
    ) -> None:
        self.engine = engine
        self.prob = prob
        self.batch_size = batch_size
        self.mean_grad = _build_mean_grad(engine, prob, batch_size) if mean_grad is None else mean_grad
        self.sqrt_prob = prob.sqrt()
        # Solver scratch is local to this Jacobian. JVP and VJP must be able to
        # consume one another's results without overwriting the input.
        self._vjp_data: Tensor | None = None
        self._weighted: Tensor | None = None
        self._jvp_out: Tensor | None = None
        self._tangent: Tensor | None = None
        self._cotangent: Tensor | None = None

    def vjp(self, vector: Tensor) -> Tensor:
        """Return an owned A.T u for saved right-hand sides and final directions."""
        weighted = self.sqrt_prob * vector
        data = self.mean_grad.new_empty(self.engine.num_params + 1)
        return self._centered_vjp(weighted, data, reuse=False)

    @torch.no_grad()
    def borrow_vjp(self, vector: Tensor) -> Tensor:
        """Return A.T u in storage overwritten by the next borrowed VJP."""
        if self._vjp_data is None:
            self._vjp_data = self.mean_grad.new_empty(self.engine.num_params + 1)
            self._weighted = torch.empty_like(self.prob)
        weighted = torch.mul(self.sqrt_prob, vector, out=self._weighted)
        return self._centered_vjp(weighted, self._vjp_data, reuse=True)

    def _centered_vjp(self, weighted: Tensor, data: Tensor, *, reuse: bool) -> Tensor:
        """A.T u = O.T q - mu sum(q), with q = sqrt(p) * u."""
        engine = self.engine
        data[0] = weighted.sum()
        out = data[1:]
        out.zero_()
        if engine.has_vjp_cache():
            for chunk in engine.vjp_cache_chunks():
                cotangent = weighted[chunk.start : chunk.end]
                if reuse and cotangent.dtype != chunk.dtype:
                    if self._cotangent is None or self._cotangent.dtype != chunk.dtype:
                        self._cotangent = torch.empty_like(weighted, dtype=chunk.dtype)
                    cotangent = self._cotangent[chunk.start : chunk.end].copy_(cotangent)
                engine.accumulate_cached_vjp_(out, chunk, cotangent)
        else:
            for start in range(0, self.prob.numel(), self.batch_size):
                end = min(start + self.batch_size, self.prob.numel())
                engine.accumulate_vjp_(out, engine.sample[start:end], weighted[start:end])
        dist.all_reduce(data, op=dist.ReduceOp.SUM)
        # One reduction packs both sum(q) and O.T q. Avoid a P-element product.
        return out.addcmul_(data[0], self.mean_grad, value=-1)

    def jvp(self, vector: Tensor) -> Tensor:
        """Return an independent A v."""
        return self._centered_jvp(vector, torch.empty_like(self.prob), vector)

    @torch.no_grad()
    def borrow_jvp(self, vector: Tensor) -> Tensor:
        """Return A v in storage overwritten by the next borrowed JVP."""
        if self._jvp_out is None:
            self._jvp_out = torch.empty_like(self.prob)
        flat = vector
        if vector.dtype != self.engine.param_dtype:
            if self._tangent is None:
                self._tangent = vector.new_empty(self.engine.num_params, dtype=self.engine.param_dtype)
            flat = self._tangent.copy_(vector)
        return self._centered_jvp(vector, self._jvp_out, flat)

    def _centered_jvp(self, vector: Tensor, result: Tensor, flat: Tensor) -> Tensor:
        """Use model precision for the tangent and solver precision for centering."""
        engine = self.engine
        tangent = engine.unflatten(flat)
        for start in range(0, self.prob.numel(), self.batch_size):
            end = min(start + self.batch_size, self.prob.numel())
            engine.jvp_from_tangent(engine.sample[start:end], tangent, out=result[start:end])
        return result.sub_(self.mean_grad.dot(vector)).mul_(self.sqrt_prob)

    def vjp_batch(self, vectors: Tensor) -> Tensor:
        """A.T U for local sample columns U, returning replicated shape (P, k)."""
        weighted = self.sqrt_prob[:, None] * vectors
        data = self.mean_grad.new_zeros((vectors.shape[1], self.engine.num_params + 1))
        data[:, 0] = weighted.sum(0)
        out = data[:, 1:]
        if self.engine.has_vjp_cache():
            chunks = [(c.start, c.end, c) for c in self.engine.vjp_cache_chunks()]
        else:
            chunks = [
                (s, min(s + self.batch_size, len(self.prob)), None)
                for s in range(0, len(self.prob), self.batch_size)
            ]
        for start, end, chunk in chunks:
            with torch.enable_grad():
                if chunk is None:
                    grads = vmap(self.engine.vjp_params, in_dims=(None, 0))(
                        self.engine.sample[start:end], weighted[start:end].T
                    )
                else:
                    (grads,) = vmap(chunk.vjp_func)(weighted[start:end].T.to(chunk.dtype))
            for name, _, part in self.engine.param_layout:
                out[:, part].add_(grads.pop(name).reshape(vectors.shape[1], -1))
        dist.all_reduce(data, op=dist.ReduceOp.SUM)
        # Copy only k coefficients, keeping broadcast inputs disjoint from out.
        centering = data[:, :1].clone()
        out.addcmul_(centering, self.mean_grad[None, :], value=-1)
        # data is fresh for each call: this strided view is safe to return and
        # avoids a second P-by-k allocation solely to make the transpose dense.
        return out.T


class SRJacobian:
    """Centered, probability-weighted log-derivative operator A used by SR.

    O[s,i] = d log|psi(x_s)| / d theta[i] comes from LogDerivative.
    For globally normalized probabilities p, mu = O.T @ p and
    A[s,i] = sqrt(p[s]) * (O[s,i] - mu[i]). The SR metric is A.T @ A.

    A has global shape (Ns, P): samples are rows, selected scalar parameters
    are columns. Samples are sharded; parameter vectors are replicated.
    Explicit row/column storage and matrix-free JVP/VJP actions represent the
    same A and are built lazily. This object owns their per-step caches.
    """

    def __init__(
        self,
        engine: LogDerivative,
        prob: Tensor,
        batch_size: int,
        *,
        cache_vjp: bool = True,
        keep_rows: bool = True,
        sample_layout: VectorLayout | None = None,
    ) -> None:
        samples = engine.sample
        self.device, self.dtype = samples.device, engine.dtype
        self.prob = prob.reshape(-1).to(device=self.device, dtype=self.dtype)
        self.batch_size = max(1, len(samples) if batch_size <= 0 else batch_size)
        self.engine = engine
        self.n_params = self.engine.num_params
        self.sample_layout = sample_layout or VectorLayout.from_local_size(len(samples), self.device)
        if self.sample_layout.counts is None:
            raise ValueError("SR sample layout must contain per-rank row counts")
        self.counts = self.sample_layout.counts
        self.n_samples = sum(self.counts)
        if not self.n_samples:
            raise ValueError("SR requires at least one global sample")
        self.cache_vjp, self.keep_rows = cache_vjp, keep_rows
        self._rows: Tensor | None = None
        self._cols: tuple[Tensor, slice] | None = None
        self._matrix_free: _MatrixFreeWeightedDerivative | None = None
        self._mean_grad: Tensor | None = None

    @property
    def matrix_free(self) -> _MatrixFreeWeightedDerivative:
        """Lazy JVP/VJP backend for A v and A.T u, without a dense Jacobian."""
        if self._matrix_free is None:
            if self.cache_vjp:
                self.engine.build_vjp_cache(self.batch_size)
            self._matrix_free = _MatrixFreeWeightedDerivative(
                self.engine,
                self.prob,
                self.batch_size,
                self._mean_grad,
            )
        return self._matrix_free

    @property
    def mean_grad(self) -> Tensor:
        """Global mu = sum_s p[s] O[s,:], shape (P,); not an energy gradient."""
        return self._mean_grad if self._mean_grad is not None else self.matrix_free.mean_grad

    def rows(self) -> Tensor:
        """Sample-row shard A[local_samples, :], shape (n_r, P)."""
        if self._rows is None:
            # Explicit storage replaces the VJP graphs before allocating A.
            self.engine.clear_vjp_cache()
            self._matrix_free = None
            rows = self.engine.rows(self.batch_size)
            mean = self.prob @ rows
            dist.all_reduce(mean, op=dist.ReduceOp.SUM)
            self._mean_grad = mean
            # rows is a fresh O allocation, so its storage can become A in place.
            self._rows = rows.sub_(mean).mul_(self.prob.sqrt()[:, None])
        return self._rows

    def columns(self) -> tuple[Tensor, slice]:
        """Parameter-column shard A[:, I_r], shape (Ns, p_r), plus global I_r.

        This redistributes A; it does not transpose it. Column padding is zero
        and is removed from the received matrix before caching.
        """
        if self._cols is None:
            rows = self.rows()
            world, rank = get_world_size(), get_rank()
            width = (self.n_params + world - 1) // world
            if world == 1:
                columns = rows
            else:
                # Pack directly into contiguous send shards. A separate padded
                # copy of the full row matrix would duplicate the same storage.
                packed = rows.new_zeros((world, len(rows), width))
                for i in range(world):
                    begin = i * width
                    valid = max(0, min(width, self.n_params - begin))
                    packed[i, :, :valid].copy_(rows[:, begin : begin + valid])
                groups = list(packed.unbind(0))
                if not self.keep_rows:
                    # Drop the row cache before allocating all-to-all reception.
                    self._rows = None
                del rows
                columns = all_to_all_tensor(groups, world, return_storage=True)
            start, stop = rank * width, min((rank + 1) * width, self.n_params)
            self._cols = columns[:, : max(0, stop - start)], slice(start, stop)
            if not self.keep_rows:
                self._rows = None
        return self._cols

    def materialize(self, space: SolveSpace) -> tuple[Tensor, slice | None]:
        """Build A in the layout needed by a direct solve."""
        return self.columns() if space == "sample" else (self.rows(), None)

    def cached_matrix(self) -> tuple[Tensor, slice | None] | None:
        """Borrow cached A and its parameter slice, without allocating storage."""
        return (self._rows, None) if self._rows is not None else self._cols

    def matvec(self, vector: Tensor) -> Tensor:
        """A v: replicated (P,) parameter input -> local (n_r,) sample output."""
        matrix = self.cached_matrix()
        if matrix is not None:
            return self._explicit_operator(*matrix).matvec(vector)
        return self.matrix_free.jvp(vector)

    def rmatmat(self, vectors: Tensor) -> Tensor:
        """A.T U: local (n_r, k) input -> replicated (P, k) output.

        Each call owns its result storage; a matrix-free result may be strided.
        """
        matrix = self.cached_matrix()
        if matrix is not None:
            return self._explicit_operator(*matrix).adjoint(vectors)
        return self.matrix_free.vjp_batch(vectors)

    def _explicit_operator(self, matrix: Tensor, part: slice | None = None) -> LinearOperator:
        """Bind actions to this matrix's storage; part selects a column shard.

        Row shards sum parameter outputs; column shards sum sample outputs.
        The same actions also accept multiple vector columns.
        """

        def forward(vector: Tensor) -> Tensor:
            result = matrix @ (vector if part is None else vector[part]).to(matrix)
            if part is not None:
                dist.all_reduce(result, op=dist.ReduceOp.SUM)
                result = self.sample_layout.local(result)
            return result

        def adjoint(vectors: Tensor) -> Tensor:
            samples = vectors if part is None else self.sample_layout.gather(vectors)
            result = matrix.mH @ samples.to(matrix)
            if part is None:
                dist.all_reduce(result, op=dist.ReduceOp.SUM)
                return result
            return torch.cat(all_gather_tensor(result, self.device))

        return LinearOperator(
            (self.n_samples, self.n_params), forward, adjoint, domain=VectorLayout(), range=self.sample_layout
        )

    def rmatvec(self, vector: Tensor) -> Tensor:
        """A.T u: local (n_r,) sample input -> replicated (P,) parameter output."""
        if self.cached_matrix() is not None:
            return self.rmatmat(vector[:, None]).flatten()
        return self.matrix_free.vjp(vector)

    def operator(self, scale: Tensor | None = None) -> LinearOperator:
        """Bind A for this solve, or B = A diag(scale); matrix-free stays lazy."""
        matrix = self.cached_matrix()
        if matrix is not None:
            operator = self._explicit_operator(*matrix)
        else:
            operator = LinearOperator(
                (self.n_samples, self.n_params),
                self.matvec,
                self.rmatvec,
                domain=VectorLayout(),
                range=self.sample_layout,
            )
        return operator if scale is None else operator.scaled_columns(scale)

    def iteration_operator(self, scale: Tensor | None = None) -> LinearOperator:
        """Vector-only actions for CG/LSMR. Consume each result before the next same-side call."""
        if self.cached_matrix() is not None:
            return self.operator(scale)
        actions = self.matrix_free
        if scale is None:
            forward, adjoint = actions.borrow_jvp, actions.borrow_vjp
        else:
            # AdamSR uses B = A diag(scale). Never scale the solver's input in place.
            scaled = torch.empty_like(actions.mean_grad)

            def forward(vector: Tensor) -> Tensor:
                return actions.borrow_jvp(torch.mul(scale, vector, out=scaled))

            def adjoint(vector: Tensor) -> Tensor:
                return actions.borrow_vjp(vector).mul_(scale.conj())

        return LinearOperator(
            (self.n_samples, self.n_params), forward, adjoint, domain=VectorLayout(), range=self.sample_layout
        )

    def __enter__(self) -> "SRJacobian":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.clear()

    def clear(self) -> None:
        """Release this step's matrix and VJP-graph references after solving."""
        self.engine.clear_vjp_cache()
        self._rows = self._cols = self._matrix_free = self._mean_grad = None

    def kernel(self, space: SolveSpace, scale: Tensor | None = None) -> tuple[Tensor, LinearOperator]:
        """Return the unshifted Gram matrix and its factor B = A diag(scale).

        Only rank zero receives the complete Gram matrix. A scaled call takes
        ownership of the dense cache: its storage becomes B in place, and the
        returned factor uses B directly. Later A requests rebuild its cache.
        """
        matrix, part = self.materialize(space)
        if scale is not None:
            # Remove both A layouts before reusing their storage for B = A D.
            self._rows = self._cols = None
            matrix.mul_((scale if part is None else scale[part]).to(matrix))
        factor = self._explicit_operator(matrix, part)
        if space == "sample":
            kernel = matrix @ matrix.mH
        else:
            kernel = matrix.mH @ matrix
        dist.reduce(kernel, dst=0, op=dist.ReduceOp.SUM)
        return kernel, factor
