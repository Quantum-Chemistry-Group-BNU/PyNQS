import time
import torch

from typing import Any
from collections.abc import Callable
from loguru import logger
from copy import deepcopy

from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP

from pynqs.libs.C_extension import unpackbits, packbits
from pynqs.utils.compile import _unwrap_compiled_module, lazy_wrap_compiled, no_aot_backend
from pynqs.utils.lut import WavefunctionLUT
from pynqs.distributed import get_rank, processes_synchronize
from pynqs.utils.public_function import setup_seed, torch_unique_index
from pynqs.sample.comm_sample import gather_scatter_sample
from pynqs.utils.mixed_precision import mp_mcmc_stage
from pynqs.sample.rule import SD_flip_no_compile, SD_flip_compile
from pynqs.ansatz import MultiPsi, AlphaPsi, Excitedwavefunctions
from pynqs.ansatz.hybrid.excited import nes_to_nqs, nqs_to_nes
from pynqs.ansatz.rnn.graph_mps import Graph_MPS
from pynqs.sample.base import BaseSampler, ProposeRule, MCMCParams, ARParams, default_reweight_func
from pynqs.sample.autoregressive import ARSampler

USE_COMPILE_RULE = True
SD_flip = SD_flip_compile if USE_COMPILE_RULE else SD_flip_no_compile


def _model_forward(model: Callable[[Tensor], Tensor], x: Tensor, fp_batch: int) -> Tensor:
    if fp_batch == -1 or x.shape[0] <= fp_batch:
        return model(x)
    return torch.cat(
        [model(x[start : start + fp_batch]).reshape(-1) for start in range(0, x.shape[0], fp_batch)]
    )


def make_NES_step(step: Callable):
    def NES_step(
        model: Callable[[Tensor], Tensor],
        reweight_func: Callable[[Tensor, Any], Tensor],
        propose_rule: ProposeRule,
        state_current: Tensor,
        psi_current: Tensor,
        reweight_current: Tensor,
        alpha: float = 2.0,
        beta: float | Tensor = 1.0,
        fp_batch: int = -1,
    ):
        return _NES_metropolis_step(
            model=model,
            reweight_func=reweight_func,
            propose_rule=propose_rule,
            state_current=state_current,
            psi_current=psi_current,
            reweight_current=reweight_current,
            alpha=alpha,
            beta=beta,
            fp_batch=fp_batch,
            step=step,
        )

    return NES_step


def _NES_metropolis_step(
    model: Callable[[Tensor], Tensor],
    reweight_func: Callable[[Tensor, Any], Tensor],
    propose_rule: ProposeRule,
    state_current: Tensor,
    psi_current: Tensor,
    reweight_current: Tensor,
    alpha: float = 2.0,
    beta: float | Tensor = 1.0,
    fp_batch: int = -1,
    step: Callable = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    K = model.K
    sorb = model.nqubits

    # Pick a configuration S_k from S = [S_1,S_2,...,S_k] randomly
    _x_current = unpackbits(state_current, sorb)
    _x_current = nqs_to_nes(_x_current, K)  # (K*ns,sorb) -> (ns,K,sorb)
    nsample = _x_current.shape[0]  # ns
    # Pick a configuration S_k
    batch_idx = torch.arange(nsample, device=_x_current.device)
    idx = torch.randint(0, K, (nsample,), device=_x_current.device)
    idx_k = idx.unsqueeze(1).unsqueeze(1).expand(-1, 1, sorb)
    x_current = _x_current.gather(dim=1, index=idx_k)

    x_current = x_current.reshape(-1, sorb)  # (ns,1,sorb) -> (ns,sorb)
    state_current = packbits(x_current.to(torch.uint8), sorb)

    # S_k excitation -> S'_k
    state_current, psi_current, reweight_current, accept_mask = step(
        model,
        reweight_func,
        propose_rule,
        _x_current,
        idx,
        state_current,
        psi_current,
        reweight_current,
        alpha,
        beta,
        fp_batch,
    )

    # Replace S_k with S'_k
    _state_current = unpackbits(state_current, sorb)
    _x_current[batch_idx, idx, :] = _state_current
    _x_current = nes_to_nqs(_x_current, K)  # (ns,K,sorb) -> (K*ns,sorb)
    state_current = packbits(_x_current.to(torch.uint8), sorb)

    return state_current, psi_current, reweight_current, accept_mask


def _nes_metropolis_step(
    model: Callable[[Tensor], Tensor],
    reweight_func: Callable[[Tensor, Any], Tensor],
    propose_rule: ProposeRule,
    _x_current: Tensor,
    idx: Tensor,
    state_current: Tensor,
    psi_current: Tensor,
    reweight_current: Tensor,
    alpha: float = 2.0,
    beta: float | Tensor = 1.0,
    fp_batch: int = -1,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # sorb = model.nqubits
    nsample = _x_current.shape[0]

    _x_next, state_next = propose_rule(state_current)

    x = _x_current.clone()
    batch_idx = torch.arange(nsample, device=_x_current.device)
    x.index_put_((batch_idx, idx), _x_next, accumulate=False)

    psi_next = _model_forward(model, x, fp_batch)
    reweight_next = reweight_func(x, psi_next)

    accept_mask = _log_accept_mask(
        psi_current,
        psi_next,
        reweight_current,
        reweight_next,
        alpha,
        beta,
    )

    state_current = torch.where(accept_mask.unsqueeze(1), state_next, state_current)
    psi_current = torch.where(accept_mask, psi_next, psi_current)
    reweight_current = torch.where(accept_mask, reweight_next, reweight_current)

    return state_current, psi_current, reweight_current, accept_mask


def _log_accept_mask(
    psi_current: Tensor,
    psi_next: Tensor,
    reweight_current: Tensor,
    reweight_next: Tensor,
    alpha: float,
    beta: float | Tensor,
    log_q_fix: Tensor | None = None,
) -> Tensor:
    """Evaluate a Metropolis-Hastings test without forming unstable ratios."""
    prob_dtype = psi_current.real.dtype
    log_psi_ratio = torch.log(psi_next.abs()) - torch.log(psi_current.abs())
    scale = torch.as_tensor(alpha, dtype=prob_dtype, device=psi_current.device) * torch.as_tensor(
        beta, dtype=prob_dtype, device=psi_current.device
    )
    log_accept = torch.where(scale == 0, torch.zeros_like(log_psi_ratio), scale * log_psi_ratio)
    log_accept = (
        log_accept + torch.log(reweight_next.to(prob_dtype)) - torch.log(reweight_current.to(prob_dtype))
    )
    if log_q_fix is not None:
        log_accept = log_accept + log_q_fix.to(prob_dtype)
    return torch.log(torch.rand_like(log_accept)) <= log_accept


def _metropolis_step(
    model: Callable[[Tensor], Tensor],
    reweight_func: Callable[[Tensor, Any], Tensor],
    propose_rule: ProposeRule,
    state_current: Tensor,
    psi_current: Tensor,
    reweight_current: Tensor,
    alpha: float = 2.0,
    beta: float | Tensor = 1.0,
    fp_batch: int = -1,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    x, state_next = propose_rule(state_current)
    psi_next = _model_forward(model, x, fp_batch)
    reweight_next = reweight_func(x, psi_next)

    accept_mask = _log_accept_mask(
        psi_current,
        psi_next,
        reweight_current,
        reweight_next,
        alpha,
        beta,
    )

    state_current = torch.where(accept_mask.unsqueeze(1), state_next, state_current)
    psi_current = torch.where(accept_mask, psi_next, psi_current)
    reweight_current = torch.where(accept_mask, reweight_next, reweight_current)

    return state_current, psi_current, reweight_current, accept_mask


def _metropolis_step_with_proposal_bias(
    model: Callable[[Tensor], Tensor],
    reweight_func: Callable[[Tensor, Any], Tensor],
    propose_rule: ProposeRule,
    state_current: Tensor,
    psi_current: Tensor,
    reweight_current: Tensor,
    alpha: float = 2.0,
    beta: float | Tensor = 1.0,
    fp_batch: int = -1,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    x, state_next, log_q_fix = propose_rule(state_current)
    psi_next = _model_forward(model, x, fp_batch)
    reweight_next = reweight_func(x, psi_next)

    accept_mask = _log_accept_mask(
        psi_current,
        psi_next,
        reweight_current,
        reweight_next,
        alpha,
        beta,
        log_q_fix,
    )

    state_current = torch.where(accept_mask.unsqueeze(1), state_next, state_current)
    psi_current = torch.where(accept_mask, psi_next, psi_current)
    reweight_current = torch.where(accept_mask, reweight_next, reweight_current)

    return state_current, psi_current, reweight_current, accept_mask


def make_metropolis_chunks(step: Callable):
    def _metropolis_chunks(
        model: Callable[[Tensor], Tensor],
        reweight_func: Callable[[Tensor, Any], Tensor],
        propose_rule: ProposeRule,
        state_current: Tensor,
        psi_current: Tensor,
        reweight_current: Tensor,
        n_steps: int,
        alpha: float = 2.0,
        beta: float | Tensor = 1.0,
        fp_batch: int = -1,
        sample_mode: int = 0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Run a fixed-size chunk of Metropolis updates inside one compiled graph."""
        n_sample = n_steps if sample_mode == 2 else 0
        state_sample = state_current.new_empty((state_current.shape[0], n_sample, state_current.shape[1]))
        psi_sample = psi_current.new_empty((psi_current.shape[0], n_sample))
        accept_count = torch.zeros_like(psi_current, dtype=torch.int64)

        for i in range(n_steps):
            state_current, psi_current, reweight_current, accept_mask = step(
                model,
                reweight_func,
                propose_rule,
                state_current,
                psi_current,
                reweight_current,
                alpha,
                beta,
                fp_batch,
            )
            accept_count = accept_count + accept_mask.to(torch.int64)
            if sample_mode == 2:
                state_sample[:, i, :] = state_current
                psi_sample[:, i] = psi_current

        return state_current, psi_current, reweight_current, state_sample, psi_sample, accept_count

    return _metropolis_chunks


def make_parallel_tempering_chunks(step: Callable):
    def _parallel_tempering_chunks(
        model: Callable[[Tensor], Tensor],
        reweight_func: Callable[[Tensor, Any], Tensor],
        propose_rule: ProposeRule,
        state_current: Tensor,
        psi_current: Tensor,
        reweight_current: Tensor,
        n_steps: int,
        alpha: float,
        fp_batch: int,
        beta_current: Tensor,
        n_walker: int,
        n_replica: int,
        nonzero_beta_indices: Tensor,
        zero_beta_indices: Tensor,
        random_state_table: Tensor,
        random_x_table: Tensor,
        exchange_pairs_even: Tensor,
        exchange_pairs_odd: Tensor,
        exchange_start: int,
        refresh_mode: int,
        sample_mode: int,
        use_proposal_bias: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        n_sample = n_steps if sample_mode == 2 else 0
        state_sample = state_current.new_empty((n_walker, n_sample, state_current.shape[1]))
        psi_sample = psi_current.new_empty((n_walker, n_sample))
        accept_count = torch.zeros(state_current.shape[0], dtype=torch.int64, device=state_current.device)
        exchange_count = torch.zeros_like(accept_count)

        for i in range(n_steps):
            refresh = refresh_mode == 2 or (refresh_mode == 1 and i == 0)
            if refresh:
                random_idx = i if refresh_mode == 2 else 0
                state_current, psi_current, reweight_current, accept_mask = _refresh_zero_beta_replicas(
                    model,
                    reweight_func,
                    propose_rule,
                    state_current,
                    psi_current,
                    reweight_current,
                    beta_current,
                    nonzero_beta_indices,
                    zero_beta_indices,
                    random_state_table[random_idx],
                    random_x_table[random_idx],
                    alpha,
                    fp_batch,
                    use_proposal_bias,
                )
            else:
                state_current, psi_current, reweight_current, accept_mask = step(
                    model,
                    reweight_func,
                    propose_rule,
                    state_current,
                    psi_current,
                    reweight_current,
                    alpha,
                    beta_current,
                    fp_batch,
                )
            pair_indices = (
                exchange_pairs_even if n_replica == 2 or (exchange_start + i) % 2 == 0 else exchange_pairs_odd
            )
            state_current, psi_current, reweight_current, exchange_mask = _exchange_replicas(
                state_current,
                psi_current,
                reweight_current,
                beta_current[:n_replica],
                n_walker,
                n_replica,
                alpha,
                pair_indices,
            )
            accept_count = accept_count + accept_mask.to(torch.int64)
            exchange_count = exchange_count + exchange_mask.to(torch.int64)
            if sample_mode == 2:
                state_sample[:, i, :] = state_current.reshape(n_walker, n_replica, -1)[:, 0, :]
                psi_sample[:, i] = psi_current.reshape(n_walker, n_replica)[:, 0]

        return (
            state_current,
            psi_current,
            reweight_current,
            state_sample,
            psi_sample,
            accept_count,
            exchange_count,
        )

    return _parallel_tempering_chunks


def _beta_tensor(beta: Tensor | list[float] | tuple[float, ...] | None, device: str | torch.device) -> Tensor:
    if beta is None:
        return torch.ones(1, dtype=torch.double, device=device)
    beta = torch.as_tensor(beta, dtype=torch.double, device=device).flatten()
    if beta.numel() == 0:
        raise ValueError("MCMC beta must contain at least one value")
    return beta


def _random_states(
    n_state: int,
    sorb: int,
    noa: int,
    nob: int,
    device: str | torch.device,
) -> Tensor:
    random_x = torch.zeros((n_state, sorb), dtype=torch.uint8, device=device)
    random_x[:, 0::2] = generate_tensor(n_state, sorb // 2, noa, device=device)
    random_x[:, 1::2] = generate_tensor(n_state, sorb // 2, nob, device=device)
    return packbits(random_x, sorb)


def metropolis(
    model: Callable[[Tensor], Tensor],
    reweight_func: Callable[[Tensor, Any], Tensor],
    propose_rule: ProposeRule,
    state_current: Tensor,
    psi_current: Tensor,
    reweight_current: Tensor,
    sorb: int,
    n_walker: int,
    n_sweep: int,
    therm_step: int,
    sample_interval: int,
    seed: int,
    alpha: float,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.double,
    *,
    only_compile_model: bool = False,
    use_compile: bool = True,
    compile_kwargs: dict = None,
    chunk_size: int = 5,
    fp_batch: int = -1,
    beta: Tensor | list[float] | tuple[float, ...] | None = None,
    zero_beta_refresh_interval: int | None = 1,
    random_state_func: Callable[[int], Tensor] | None = None,
    return_extra: bool = False,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor]:
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if sample_interval < 1:
        raise ValueError(f"sample_interval must be >= 1, got {sample_interval}")
    if not isinstance(fp_batch, int) or isinstance(fp_batch, bool) or (fp_batch != -1 and fp_batch < 1):
        raise ValueError(f"fp_batch must be -1 or a positive integer, got {fp_batch!r}")
    if zero_beta_refresh_interval is not None and (
        not isinstance(zero_beta_refresh_interval, int)
        or isinstance(zero_beta_refresh_interval, bool)
        or zero_beta_refresh_interval < 1
    ):
        raise ValueError(
            "zero_beta_refresh_interval must be a positive integer or None, "
            f"got {zero_beta_refresh_interval!r}"
        )

    beta = _beta_tensor(beta, device)
    n_replica = beta.numel()
    assert state_current.size(0) == n_walker * n_replica
    beta_values = tuple(float(value) for value in beta.detach().cpu().tolist())
    zero_replica = tuple(i for i, value in enumerate(beta_values) if value == 0.0)
    nonzero_replica = tuple(i for i, value in enumerate(beta_values) if value != 0.0)
    has_zero_beta = bool(zero_replica)
    beta = beta.to(dtype=psi_current.real.dtype)

    compile_kwargs = compile_kwargs or {}
    if use_compile and only_compile_model:
        model = torch.compile(model, **compile_kwargs)
        use_compile = False

    model_mod = _unwrap_compiled_module(model)
    use_proposal_bias = bool(getattr(propose_rule, "returns_log_q_fix", False))
    if isinstance(model_mod, Excitedwavefunctions) and not (
        n_replica == 1 and abs(beta_values[0] - 1.0) < 1.0e-12
    ):
        raise NotImplementedError("NES MCMC parallel tempering only supports beta=[1.0]")
    if isinstance(model_mod, Excitedwavefunctions) and use_proposal_bias:
        raise NotImplementedError("NES MCMC proposal log_q_fix is not supported")
    use_parallel_tempering = n_replica > 1 or has_zero_beta
    step = _metropolis_step_with_proposal_bias if use_proposal_bias else _metropolis_step

    if use_parallel_tempering:
        beta_current = beta.repeat(n_walker)
        walker_offset = torch.arange(n_walker, device=state_current.device).unsqueeze(1) * n_replica
        zero_beta_indices = (
            walker_offset
            + torch.tensor(zero_replica, dtype=torch.int64, device=state_current.device).unsqueeze(0)
        ).reshape(-1)
        nonzero_beta_indices = (
            walker_offset
            + torch.tensor(nonzero_replica, dtype=torch.int64, device=state_current.device).unsqueeze(0)
        ).reshape(-1)
        even_left = torch.arange(0, n_replica - 1, 2, device=state_current.device)
        odd_left = torch.arange(1, max(n_replica - 1, 1), 2, device=state_current.device)
        exchange_pairs_even = torch.stack((even_left, even_left + 1), dim=1)
        exchange_pairs_odd = torch.stack((odd_left, odd_left + 1), dim=1)
        chunks = lazy_wrap_compiled(
            use_compile=use_compile,
            use_no_grad=True,
            compile_kwargs=dict(backend=no_aot_backend, **compile_kwargs),
        )(make_parallel_tempering_chunks(step))
    elif isinstance(model_mod, Excitedwavefunctions):
        chunk_step = make_NES_step(_nes_metropolis_step)
        chunks = lazy_wrap_compiled(
            use_compile=use_compile,
            use_no_grad=True,
            compile_kwargs=dict(backend=no_aot_backend, **compile_kwargs),
        )(make_metropolis_chunks(chunk_step))
    else:
        chunks = lazy_wrap_compiled(
            use_compile=use_compile,
            use_no_grad=True,
            compile_kwargs=dict(backend=no_aot_backend, **compile_kwargs),
        )(make_metropolis_chunks(step))

    n_sample = n_sweep // sample_interval
    state_sample_rows = n_walker if use_parallel_tempering else state_current.shape[0]
    psi_sample_rows = n_walker if use_parallel_tempering else psi_current.shape[0]
    state_sample = state_current.new_empty((state_sample_rows, n_sample, state_current.shape[1]))
    psi_sample = psi_current.new_empty((psi_sample_rows, n_sample))
    count_rows = state_current.shape[0] if use_parallel_tempering else psi_current.shape[0]
    n_accept = torch.zeros(count_rows, dtype=torch.int64, device=state_current.device)
    n_exchange = torch.zeros_like(n_accept) if use_parallel_tempering else None

    random_state_factory = random_state_func
    if has_zero_beta and zero_beta_refresh_interval is not None and random_state_factory is None:
        x_reference = unpackbits(state_current[:1], sorb)
        noa = int(x_reference[0, 0::2].sum().item())
        nob = int(x_reference[0, 1::2].sum().item())

        def random_state_factory(n_state: int) -> Tensor:
            return _random_states(n_state, sorb, noa, nob, state_current.device)

    n_zero = zero_beta_indices.shape[0] if use_parallel_tempering else 0
    empty_random_state = state_current.new_empty((0, n_zero, state_current.shape[1]))
    empty_random_x = torch.empty(
        (0, n_zero, sorb), dtype=torch.get_default_dtype(), device=state_current.device
    )

    total_steps = n_sweep + therm_step
    i = 0
    sample_head = 0
    while i < total_steps:
        phase_end = therm_step if i < therm_step else total_steps
        n_chunk = min(chunk_size, phase_end - i)

        production_offset = i - therm_step
        if production_offset >= 0 and sample_interval > 1:
            n_chunk = min(n_chunk, sample_interval - production_offset % sample_interval)

        # Static modes keep Dynamo variants bounded: 0=never, 1=first step, 2=every step.
        refresh_mode = 0
        if has_zero_beta and zero_beta_refresh_interval is not None:
            if zero_beta_refresh_interval == 1:
                refresh_mode = 2
            else:
                refresh_offset = i % zero_beta_refresh_interval
                n_chunk = min(n_chunk, zero_beta_refresh_interval - refresh_offset)
                if refresh_offset == 0:
                    refresh_mode = 1

        sample_mode = 2 if production_offset >= 0 and sample_interval == 1 else 0
        sample_at_end = (
            production_offset >= 0
            and sample_interval > 1
            and (production_offset + n_chunk) % sample_interval == 0
        )

        if refresh_mode:
            n_refresh = n_chunk if refresh_mode == 2 else 1
            random_state = random_state_factory(n_refresh * n_zero)
            expected_shape = (n_refresh * n_zero, state_current.shape[1])
            if tuple(random_state.shape) != expected_shape:
                raise ValueError(
                    f"random_state_func returned shape {tuple(random_state.shape)}, expected {expected_shape}"
                )
            random_state = random_state.to(
                device=state_current.device, dtype=state_current.dtype
            ).contiguous()
            random_state_table = random_state.reshape(n_refresh, n_zero, state_current.shape[1])
            random_x_table = unpackbits(random_state, sorb).reshape(n_refresh, n_zero, sorb)
        else:
            random_state_table = empty_random_state
            random_x_table = empty_random_x

        if use_parallel_tempering:
            (
                state_current,
                psi_current,
                reweight_current,
                state_sample_chunk,
                psi_sample_chunk,
                accept_count_chunk,
                exchange_count_chunk,
            ) = chunks(
                model,
                reweight_func,
                propose_rule,
                state_current,
                psi_current,
                reweight_current,
                n_chunk,
                alpha,
                fp_batch,
                beta_current,
                n_walker,
                n_replica,
                nonzero_beta_indices,
                zero_beta_indices,
                random_state_table,
                random_x_table,
                exchange_pairs_even,
                exchange_pairs_odd,
                0 if n_replica == 2 else i % 2,
                refresh_mode,
                sample_mode,
                use_proposal_bias,
            )
        else:
            (
                state_current,
                psi_current,
                reweight_current,
                state_sample_chunk,
                psi_sample_chunk,
                accept_count_chunk,
            ) = chunks(
                model,
                reweight_func,
                propose_rule,
                state_current,
                psi_current,
                reweight_current,
                n_chunk,
                alpha,
                beta,
                fp_batch,
                sample_mode,
            )

        if sample_mode == 2:
            sample_end = sample_head + n_chunk
            state_sample[:, sample_head:sample_end, :] = state_sample_chunk
            psi_sample[:, sample_head:sample_end] = psi_sample_chunk
            sample_head = sample_end
        elif sample_at_end:
            if use_parallel_tempering:
                state_sample[:, sample_head, :] = state_current.reshape(n_walker, n_replica, -1)[:, 0, :]
                psi_sample[:, sample_head] = psi_current.reshape(n_walker, n_replica)[:, 0]
            else:
                state_sample[:, sample_head, :] = state_current
                psi_sample[:, sample_head] = psi_current
            sample_head += 1
        if i >= therm_step:
            n_accept = n_accept + accept_count_chunk
            if n_exchange is not None:
                n_exchange = n_exchange + exchange_count_chunk
        i += n_chunk

    assert sample_head == n_sample
    if return_extra:
        return state_sample, psi_sample, n_accept, n_exchange, state_current
    return state_sample, psi_sample, n_accept


def _refresh_zero_beta_replicas(
    model: Callable[[Tensor], Tensor],
    reweight_func: Callable[[Tensor, Any], Tensor],
    propose_rule: ProposeRule,
    state_current: Tensor,
    psi_current: Tensor,
    reweight_current: Tensor,
    beta_current: Tensor,
    nonzero_beta_indices: Tensor,
    zero_beta_indices: Tensor,
    random_state: Tensor,
    random_x: Tensor,
    alpha: float,
    fp_batch: int,
    use_proposal_bias: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n_nonzero = nonzero_beta_indices.shape[0]
    if n_nonzero:
        state_nonzero = torch.index_select(state_current, 0, nonzero_beta_indices)
        psi_nonzero = torch.index_select(psi_current, 0, nonzero_beta_indices)
        reweight_nonzero = torch.index_select(reweight_current, 0, nonzero_beta_indices)
        proposal = propose_rule(state_nonzero)
        if use_proposal_bias:
            x_next, state_next, log_q_fix = proposal
        else:
            x_next, state_next = proposal
            log_q_fix = None
        model_x = torch.cat((x_next, random_x), dim=0)
    else:
        model_x = random_x

    psi_next = _model_forward(model, model_x, fp_batch)
    reweight_next = reweight_func(model_x, psi_next)
    if n_nonzero:
        psi_next_nonzero = psi_next[:n_nonzero]
        reweight_next_nonzero = reweight_next[:n_nonzero]
        accept_nonzero = _log_accept_mask(
            psi_nonzero,
            psi_next_nonzero,
            reweight_nonzero,
            reweight_next_nonzero,
            alpha,
            torch.index_select(beta_current, 0, nonzero_beta_indices),
            log_q_fix,
        )
        state_nonzero = torch.where(accept_nonzero.unsqueeze(1), state_next, state_nonzero)
        psi_nonzero = torch.where(accept_nonzero, psi_next_nonzero, psi_nonzero)
        reweight_nonzero = torch.where(accept_nonzero, reweight_next_nonzero, reweight_nonzero)
        state_current = torch.index_copy(state_current, 0, nonzero_beta_indices, state_nonzero)
        psi_current = torch.index_copy(psi_current, 0, nonzero_beta_indices, psi_nonzero)
        reweight_current = torch.index_copy(reweight_current, 0, nonzero_beta_indices, reweight_nonzero)

    psi_random = psi_next[n_nonzero:]
    reweight_random = reweight_next[n_nonzero:]
    state_current = torch.index_copy(state_current, 0, zero_beta_indices, random_state)
    psi_current = torch.index_copy(psi_current, 0, zero_beta_indices, psi_random)
    reweight_current = torch.index_copy(reweight_current, 0, zero_beta_indices, reweight_random)
    accept_mask = torch.zeros_like(psi_current, dtype=torch.bool)
    if n_nonzero:
        accept_mask = torch.index_copy(accept_mask, 0, nonzero_beta_indices, accept_nonzero)
    return state_current, psi_current, reweight_current, accept_mask


def _exchange_replicas(
    state_current: Tensor,
    psi_current: Tensor,
    reweight_current: Tensor,
    beta: Tensor,
    n_walker: int,
    n_replica: int,
    alpha: float,
    pair_indices: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    exchange_2d = torch.zeros((n_walker, n_replica), dtype=torch.bool, device=state_current.device)
    if pair_indices.shape[0] == 0:
        return state_current, psi_current, reweight_current, exchange_2d.reshape(-1)

    state_3d = state_current.reshape(n_walker, n_replica, -1)
    psi_2d = psi_current.reshape(n_walker, n_replica)
    reweight_2d = reweight_current.reshape(n_walker, n_replica)
    left = pair_indices[:, 0]
    right = pair_indices[:, 1]
    prob_dtype = psi_current.real.dtype
    log_psi_ratio = torch.log(psi_2d[:, right].abs()) - torch.log(psi_2d[:, left].abs())
    scale = alpha * (beta[left] - beta[right]).to(prob_dtype)
    log_swap = torch.where(scale == 0, torch.zeros_like(log_psi_ratio), scale * log_psi_ratio)
    swap = torch.log(torch.rand_like(log_swap)) <= log_swap

    left_2d = left.unsqueeze(0).expand(n_walker, -1)
    right_2d = right.unsqueeze(0).expand(n_walker, -1)
    exchange_2d = exchange_2d.scatter(1, left_2d, swap).scatter(1, right_2d, swap)
    identity = torch.arange(n_replica, device=state_current.device)
    partner = identity.scatter(0, left, right).scatter(0, right, left)
    source = torch.where(exchange_2d, partner.unsqueeze(0), identity.unsqueeze(0))
    state_3d = torch.gather(state_3d, 1, source.unsqueeze(2).expand_as(state_3d))
    psi_2d = torch.gather(psi_2d, 1, source)
    reweight_2d = torch.gather(reweight_2d, 1, source)
    return (
        state_3d.reshape_as(state_current),
        psi_2d.reshape_as(psi_current),
        reweight_2d.reshape_as(reweight_current),
        exchange_2d.reshape(-1),
    )


class MCMCSampler(BaseSampler):
    def __init__(
        self,
        model: DDP | Callable[[Tensor], Tensor],
        mcmc_params: MCMCParams,
        fci_size: int,
        sorb: int,
        nele: int,
        noa: int,
        nob: int,
        use_LUT: bool,
        device: torch.device | str,
        NES_K: int = 1,
    ):
        assert mcmc_params.prob_use_aux < 1.0e-8
        # pass
        if mcmc_params.propose_rule is None or mcmc_params.propose_rule == "SD":
            mcmc_params.propose_rule = self.SD_flip
        elif mcmc_params.propose_rule == "S":
            mcmc_params.propose_rule = self.S_flip
        else:
            pass

        # Support ansatz without DDP
        model_module = model.module if isinstance(model, DDP) else model
        if isinstance(model_module, MultiPsi) or isinstance(model_module, AlphaPsi):
            module_sample = model_module.sample
        else:
            module_sample = model_module
        self.use_alpha_ar = mcmc_params.starting == "aux" and abs(mcmc_params.alpha - 2.0) > 1.0e-12
        super().__init__(
            module_sample,
            mcmc_params,
            fci_size,
            sorb,
            nele,
            noa,
            nob,
            use_LUT,
            device,
            False,
            NES_K,
        )

        self.last: Tensor = None
        self.checkpoint_state: Tensor = None
        self.mcmc_params = mcmc_params
        self.beta = _beta_tensor(mcmc_params.beta, device)
        self.mcmc_params.beta = self.beta
        self.n_replica = self.beta.numel()

        if mcmc_params.mixed_precision:
            if type(self) is not MCMCSampler or NES_K != 1 or module_sample is not model_module:
                raise NotImplementedError("Mixed MCMC supports a single ordinary wavefunction")
            if mcmc_params.reweight_func is not default_reweight_func or mcmc_params.ab_flip:
                raise NotImplementedError("Mixed MCMC requires the default sampling density without ab_flip")
            if self.beta[0].item() != 1.0:
                raise ValueError("The retained MCMC replica must have beta=1")
            if mcmc_params.gamma is not None and abs(mcmc_params.gamma - (2 - mcmc_params.alpha)) > 1e-12:
                raise ValueError("Mixed MCMC targets |psi_master|^2 and requires gamma=2-alpha")

        if mcmc_params.starting == "aux":
            self.use_mps = True
            if mcmc_params.aux_sample_batch is None:
                mcmc_params.aux_sample_batch = mcmc_params.n_walker * 100
            self.aux_batch = mcmc_params.aux_sample_batch
            aux_wf = mcmc_params.aux_wf_params.aux_wf
            aux_params = deepcopy(mcmc_params.aux_wf_params.aux_sampler_params)
            # Keep aux AR sampling, MCMC acceptance, and final reweighting on the same alpha measure.
            assert (
                abs(mcmc_params.alpha - aux_params.alpha) < 1.0e-12
            ), f"MCMC alpha({mcmc_params.alpha}) must equal aux AR alpha({aux_params.alpha})"
            if self.use_alpha_ar:
                # Graph_MPS is the only AR ansatz here that supports alpha != 2 sampling.
                aux_module = aux_wf.module if hasattr(aux_wf, "module") else aux_wf
                if not isinstance(aux_module, Graph_MPS):
                    raise NotImplementedError("MCMC alpha != 2.0 with AR starting only supports Graph_MPS")
                aux_module.rank_independent_sampling = True
            # change the n-sample from AR_samples
            n_sample = mcmc_params.n_walker * int(mcmc_params.n_sweep / mcmc_params.sample_interval)
            aux_params.n_sample = n_sample
            if self.rank == 0:
                logger.info(f"Change AR-samples to MCMC n_samples: {n_sample}", master=True)
            assert (
                aux_params.use_same_tree == False or self.world_size == 1
            ), f"MPS propose dose not support use-same-tree"
            assert isinstance(aux_params, ARParams)
            aux_sampler = ARSampler(
                aux_wf,
                aux_params,
                self.fci_size,
                self.sorb,
                self.nele,
                self.noa,
                self.nob,
                use_LUT=False,
                device=device,
                NES_K=self.NES_K,
            )
            self.aux_wf = mcmc_params.aux_wf_params.aux_wf
            self.ar_sampler = aux_sampler
            self.ar_state = None
            self.ar_wf = None
            self.ar_head = self.aux_batch + 1
        else:
            self.use_mps = False

    def _make_initial_state(self, n_sample: int) -> Tensor:
        if self.mcmc_params.starting == "random":
            return get_random_states(self, n_sample)
        if self.mcmc_params.starting == "aux":
            _, state, __ = self.get_ar_sample(n_sample=n_sample)
            return state
        if self.mcmc_params.starting == "checkpoint":
            if self.checkpoint_state is None or self.checkpoint_state.size(0) != n_sample:
                raise ValueError(
                    f"MCMC checkpoint starting state has "
                    f"{None if self.checkpoint_state is None else self.checkpoint_state.size(0)} chains, "
                    f"expected {n_sample}"
                )
            return self.checkpoint_state.clone()
        raise NotImplementedError(f"Not support {self.mcmc_params.starting}")

    def _current_state(self, n_sample: int) -> Tensor:
        if not self.mcmc_params.use_last:
            return self._make_initial_state(n_sample)
        if self.last is None or self.last.size(0) != n_sample:
            self.last = self._make_initial_state(n_sample)
        return self.last

    def _therm_step(self, epoch: int, therm_step: int) -> int:
        if self.mcmc_params.use_last and epoch == 0:
            return therm_step + self.mcmc_params.iter0_extra_therm
        return therm_step

    @torch.no_grad()
    def get_ar_sample(self, n_sample=None):
        if n_sample is None:
            n_sample = self.mcmc_params.n_walker
        if self.ar_head + n_sample > self.aux_batch:
            self.ar_state, self.ar_wf = self.ar_sampler.run4propose_compressed(n_sample=self.aux_batch)
            self.ar_head = 0
        head = self.ar_head
        state = self.ar_state[head : head + n_sample, :]
        wf = self.ar_wf[head : head + n_sample]
        x = unpackbits(state, sorb=self.sorb)
        self.ar_head = head + n_sample
        return x, state, wf

    def SD_flip(self, x: Tensor):
        return SD_flip(
            x,
            self.sorb,
            self.nele,
            self.noa,
            self.nob,
            include_D=True,
        )

    def S_flip(self, x: Tensor):
        return SD_flip(
            x,
            self.sorb,
            self.nele,
            self.noa,
            self.nob,
            include_D=False,
        )

    @torch.no_grad()
    def run(self, epoch: int, seed: int) -> tuple[Tensor, Tensor, Tensor, WavefunctionLUT]:
        mixed = self.mcmc_params.mixed_precision
        with mp_mcmc_stage(self.model, enabled=mixed):
            sample_unique, sample_counts, wf_value = self._draw_chain(epoch, seed)

        def rescore(rows):
            return _model_forward(self.model, unpackbits(rows, self.sorb), self.mcmc_params.fp_batch)

        return gather_scatter_sample(
            self.sorb,
            sample_unique,
            sample_counts,
            wf_value,
            self.use_LUT,
            not self.mcmc_params.use_unique,
            device=self.device,
            dtype=self.dtype,
            compress=False,
            alpha=self.mcmc_params.alpha,
            gamma=self.mcmc_params.gamma,
            reweight_func=self.mcmc_params.reweight_func,
            NES_K=self.NES_K,
            wf_master_fn=rescore if mixed else None,
        )

    def _draw_chain(self, epoch: int, seed: int):
        # MCMC params
        t0 = time.time_ns()
        processes_synchronize()
        n_walker = self.mcmc_params.n_walker
        n_sweep = self.mcmc_params.n_sweep
        therm_step = self.mcmc_params.therm_step
        sample_interval = self.mcmc_params.sample_interval
        propose_rule = self.mcmc_params.propose_rule
        use_compile = self.mcmc_params.use_compile
        only_compile_model = self.mcmc_params.only_compile_model
        compile_kwargs = self.mcmc_params.compile_kwargs
        chunk_size = self.mcmc_params.chunk_size
        fp_batch = self.mcmc_params.fp_batch
        # change random seed in every iteration
        setup_seed(seed + epoch)
        # current_state = self.hf_state.repeat(n_walker, 1)
        use_unique = self.mcmc_params.use_unique

        if isinstance(self.model, Excitedwavefunctions):
            if not (self.n_replica == 1 and torch.allclose(self.beta, self.beta.new_tensor([1.0]))):
                raise NotImplementedError("NES MCMC parallel tempering only supports beta=[1.0]")
            n_walker = self.mcmc_params.n_walker * self.model.K
        n_chain = n_walker * self.n_replica
        therm_step = self._therm_step(epoch, therm_step)
        current_state = self._current_state(n_chain)

        x_current = unpackbits(current_state, self.sorb)
        model_x_current = x_current
        if isinstance(self.model, Excitedwavefunctions) and self.model.K > 1:
            model_x_current = x_current.view(-1, self.model.K, self.model.nqubits)
        psi_current = _model_forward(self.model, model_x_current, fp_batch)
        if isinstance(self.model, Excitedwavefunctions):
            reweight_current = self.mcmc_params.reweight_func(
                x_current.view(-1, self.model.K, self.model.nqubits),
                psi_current,
            )
        else:
            reweight_current = self.mcmc_params.reweight_func(x_current, psi_current)
        alpha = self.mcmc_params.alpha

        dtype = psi_current.dtype
        # from utils.profile_line import block_profile
        # with block_profile(metropolis, enable=True):
        state_sample, psi_sample, n_accept, n_exchange, last = metropolis(
            self.model,
            self.mcmc_params.reweight_func,
            propose_rule,
            current_state,
            psi_current,
            reweight_current,
            self.sorb,
            n_walker,
            n_sweep,
            therm_step,
            sample_interval,
            seed,
            alpha,
            self.device,
            dtype,
            use_compile=use_compile,
            only_compile_model=only_compile_model,
            compile_kwargs=compile_kwargs,
            chunk_size=chunk_size,
            fp_batch=fp_batch,
            beta=self.beta,
            zero_beta_refresh_interval=self.mcmc_params.zero_beta_refresh_interval,
            random_state_func=lambda n: get_random_states(self, n),
            return_extra=True,
        )
        self.last = last.clone().contiguous()

        onv_len = state_sample.size(-1)
        state_sample = state_sample.reshape(-1, onv_len)
        psi_sample = psi_sample.reshape(-1)

        if self.mcmc_params.ab_flip:
            x_sample = unpackbits(state_sample, self.sorb)
            x_flipped = torch.empty_like(x_sample)
            x_flipped[:, 0::2] = x_sample[:, 1::2]
            x_flipped[:, 1::2] = x_sample[:, 0::2]
            model_x_flipped = x_flipped
            if isinstance(self.model, Excitedwavefunctions) and self.model.K > 1:
                model_x_flipped = x_flipped.view(-1, self.model.K, self.model.nqubits)
            psi_flipped = _model_forward(self.model, model_x_flipped, fp_batch)
            state_flipped = packbits(x_flipped.to(torch.uint8), self.sorb)
            state_sample = torch.cat([state_sample, state_flipped])
            psi_sample = torch.cat([psi_sample, psi_flipped])

        state_sample = nqs_to_nes(state_sample, self.NES_K)  # (K*ns,sorb) -> (ns,K,sorb)
        if use_unique:
            sample_unique, _, unique_idx, sample_counts = torch_unique_index(state_sample, dim=0)
            wf_value = psi_sample[unique_idx]
        else:
            sample_unique = state_sample
            sample_counts = torch.ones(state_sample.size(0), dtype=torch.int64, device=state_sample.device)
            wf_value = psi_sample
        sample_unique = nes_to_nqs(sample_unique, self.NES_K)  # (ns,K,sorb) -> (K*ns,sorb)
        delta = (time.time_ns() - t0) / 1.0e09
        processes_synchronize()

        # sample-unique is unit8
        # Sample-comm, gather->merge->scatter
        sampler_name = "PT-MCMC" if self.n_replica > 1 else "MCMC"
        s = f"Completed {sampler_name} Sampling: {delta:.3E} s, "
        if use_unique:
            s += f"unique sample: {sample_counts.sum().item():.3E} -> {sample_counts.size(0)} "
        s += f"Acceptance ratio: {(n_accept/n_sweep).mean() * 100:.3f} %"
        if n_exchange is not None:
            s += f", Exchange ratio: {(n_exchange/n_sweep).mean() * 100:.3f} %"
        logger.info(s)
        if self.rank == 0:
            logger.info(f"{sampler_name} Sampling {delta:.3E} s", master=True)

        # n_sample_all = all_gather_tensor(sample_counts.sum(), self.device)
        # n_sample = torch.cat(n_sample_all).sum()
        # self.n_sample = n_sample.item()
        return sample_unique, sample_counts, wf_value


def get_random_states(self, n_walker):
    return _random_states(n_walker, self.sorb, self.noa, self.nob, self.device)


def generate_tensor(n_walker, sorb, nele, device: str | torch.device = "cpu"):
    random_values = torch.rand(n_walker, sorb, device=device)
    _, indices = torch.topk(random_values, nele, dim=1, largest=False)
    tensor = torch.zeros((n_walker, sorb), dtype=torch.uint8, device=device)
    tensor.scatter_(1, indices, 1)
    return tensor
