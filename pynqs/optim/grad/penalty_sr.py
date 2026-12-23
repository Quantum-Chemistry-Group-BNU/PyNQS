from __future__ import annotations

from typing import Literal

import torch
import torch.distributed as dist
from loguru import logger
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

from pynqs.ansatz import Penaltywavefunctions
from pynqs.distributed import (
    all_gather_tensor,
    all_reduce_tensor,
    broadcast_tensor,
    gather_tensor,
    get_rank,
    get_world_size,
)
from pynqs.energy.eloc import PenaltyResult

from ..config import resolve_sr_space
from .penalty_grad import penalty_grad_loc, penalty_grad_psi
from .utils_sr import compute_O, compute_O_local, safe_cholesky_solve


def set_grad(params: list[Tensor], direction: Tensor, state: int) -> None:
    nparam = sum(param.numel() for param in params)
    if direction.numel() != nparam:
        raise RuntimeError(
            f"Penalty SR state {state} gradient size mismatch: {nparam} != {direction.numel()}"
        )

    begin = 0
    for param in params:
        end = begin + param.numel()
        grad = direction[begin:end].reshape(param.shape)
        if param.grad is None:
            param.grad = grad.detach().clone()
        else:
            param.grad.copy_(grad)
        begin = end


@torch.no_grad()
def Penalty_SR(
    model: nn.Module | DDP,
    result: PenaltyResult,
    bw_batch: int = -1,
    dtype: torch.dtype = torch.double,
    damping_lambda: float = 1.0e-4,
    space: Literal["auto", "parameter", "sample"] = "parameter",
) -> tuple[Tensor, ...]:
    r"""Calculate the real-wavefunction penalty SR or minSR direction."""
    module = model.module if isinstance(model, DDP) else model
    if not isinstance(module, Penaltywavefunctions):
        raise TypeError("Penalty_SR requires Penaltywavefunctions")
    if module.use_diag:
        raise NotImplementedError("SR/minSR is not supported when use_diag=True")
    if space not in ("auto", "parameter", "sample"):
        raise ValueError(f"Invalid penalty SR space: {space}")

    params = [
        [param for param in state.parameters() if param.requires_grad] for state in module.single_ansatz
    ]
    if any(param.is_complex() for state_params in params for param in state_params):
        raise NotImplementedError("Penalty SR only supports real wavefunctions")

    shared = result.shared_weight is not None
    exact = all(count == float("inf") for count in result.n_samples)
    grad_loc = penalty_grad_psi(module, result) if shared else penalty_grad_loc(module, result)
    directions: list[Tensor] = []
    for i in range(module.K):
        # Solve the SR equation independently for each state.
        if grad_loc[i].is_complex():
            raise NotImplementedError("Penalty SR only supports real local quantities")
        if len(params[i]) == 0:
            raise ValueError(f"Penalty state {i} has no trainable parameters")

        sample = result.samples[i]
        prob = result.probs[i].to(device=sample.device, dtype=dtype)
        if shared:
            prob = (result.shared_weight / result.shared_norm[i]).to(dtype)
            psi = result.shared_psi[:, i].to(dtype)
        n_params = sum(param.numel() for param in params[i])
        if space == "auto":
            n_sample_rank = torch.tensor([sample.size(0)], device=sample.device, dtype=torch.int64)
            n_samples = int(torch.cat(all_gather_tensor(n_sample_rank, sample.device)).sum().item())
            state_space = resolve_sr_space(space, n_samples, n_params)
        else:
            state_space = space

        if state_space == "parameter":
            O = compute_O_local(
                model=module.single_ansatz[i],
                sample_state=sample,
                batchsize=bw_batch,
                dtype=dtype,
                device=str(sample.device),
                store_O_on_cpu=False,
                log_derivative=not shared,
            )
            mean_O = torch.sum((prob * psi if shared else prob)[:, None] * O, dim=0)
            all_reduce_tensor(mean_O)
            O_bar = O - (psi[:, None] * mean_O if shared else mean_O)

            # M_k = <O_bar_k^T O_bar_k>, G_k = <O_bar_k^T g_loc,k>.
            M = (O_bar.T @ (prob[:, None] * O_bar)).real
            G = (O_bar.T @ (prob * grad_loc[i].to(dtype))).real
            if get_world_size() > 1:
                dist.reduce(M, dst=0, op=dist.ReduceOp.SUM)
                dist.reduce(G, dst=0, op=dist.ReduceOp.SUM)

            if get_rank() == 0:
                direction = safe_cholesky_solve(M, G, damping_lambda)
                G_norm = torch.linalg.vector_norm(G)
            else:
                direction = None
                G_norm = None
            direction = broadcast_tensor(direction, sample.device, dtype)
        elif state_space == "sample":
            prob_all = torch.cat(all_gather_tensor(prob, sample.device))
            G_weighted_local = prob.sqrt() * grad_loc[i].to(dtype)
            G_weighted_list = gather_tensor(G_weighted_local, sample.device)

            # O_rank contains all samples and this rank's parameter columns.
            O_rank = compute_O(
                model=module.single_ansatz[i],
                sample_state=sample,
                batchsize=bw_batch,
                dtype=dtype,
                device=str(sample.device),
                store_O_on_cpu=False,
                log_derivative=not shared,
            )
            if shared:
                psi_all = torch.cat(all_gather_tensor(psi, sample.device))
                mean_O_rank = O_rank.T @ (prob_all * psi_all)
                O_bar_weighted_rank = prob_all.sqrt()[:, None] * (O_rank - psi_all[:, None] * mean_O_rank)
            else:
                mean_O_rank = O_rank.T @ prob_all
                O_bar_weighted_rank = prob_all.sqrt()[:, None] * (O_rank - mean_O_rank)

            if exact:
                # The same damped minSR solution, without squaring the Jacobian's condition number.
                if damping_lambda <= 0:
                    raise ValueError("Exact minSR requires damping_lambda > 0")
                columns = gather_tensor(O_bar_weighted_rank.T, sample.device)
                if get_rank() == 0:
                    assert columns is not None and G_weighted_list is not None
                    A = torch.cat(columns).T
                    G_weighted = torch.cat(G_weighted_list)
                    U, singular, Vh = torch.linalg.svd(A, full_matrices=False)
                    direction = Vh.T @ (singular / (singular.square() + damping_lambda) * (U.T @ G_weighted))
                    G_norm = torch.linalg.vector_norm(A.T @ G_weighted)
                else:
                    direction = G_norm = None
                direction = broadcast_tensor(direction, sample.device, dtype)
            else:
                # Solve (O_bar O_bar^T + lambda I) v_k = G_k in sample space.
                M_sample = (O_bar_weighted_rank @ O_bar_weighted_rank.T).real
                if get_world_size() > 1:
                    dist.reduce(M_sample, dst=0, op=dist.ReduceOp.SUM)

                if get_rank() == 0:
                    assert G_weighted_list is not None
                    G_weighted = torch.cat(G_weighted_list)
                    v = safe_cholesky_solve(M_sample, G_weighted, damping_lambda)
                    G_norm = (
                        torch.einsum("i,ij,j->", G_weighted, M_sample, G_weighted).real.clamp_min(0).sqrt()
                    )
                else:
                    v = G_norm = None
                v = broadcast_tensor(v, sample.device, dtype)

                # direction_k = O_bar_k^T v_k; the optimizer applies -lr * direction_k.
                direction_rank = O_bar_weighted_rank.T @ v
                direction = torch.cat(all_gather_tensor(direction_rank, sample.device))[:n_params]

        if get_rank() == 0:
            assert G_norm is not None
            logger.info(
                f"Penalty {state_space} state [{i}], |G|: {G_norm:.4E}, "
                f"|direction|: {torch.linalg.vector_norm(direction):.4E}",
                master=True,
            )

        set_grad(params[i], direction, i)
        directions.append(direction)

    return tuple(directions)
