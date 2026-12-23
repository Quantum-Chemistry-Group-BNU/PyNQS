from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from loguru import logger
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

from pynqs.distributed import (
    all_reduce_tensor,
    get_rank,
    get_world_size,
    processes_synchronize,
)
from pynqs.energy.eloc import PenaltyResult


def penalty_grad_loc(
    module: nn.Module,
    result: PenaltyResult,
    use_twoside: bool | None = None,
) -> tuple[Tensor, ...]:
    r"""Return the local coefficient of ``d ln(Psi_i*) / d theta``."""
    if use_twoside is None:
        use_twoside = module.use_twoside

    if not use_twoside:
        alpha_S2loc = result.alpha_S2loc
        alpha_S2_mean = result.alpha_S2_mean
    else:
        # d sum_{i<j} alpha_ij |S_ij|^2 / d theta_i contains every j != i.
        alpha = module.alpha.to(device=result.S.device, dtype=result.S2.dtype)
        alpha_S2loc = []
        alpha_S2_mean = torch.zeros(module.K, device=result.S2.device, dtype=result.S2.dtype)
        for i in range(module.K):
            value = torch.zeros_like(result.eloc[i])
            for j in range(module.K):
                if i != j:
                    value += alpha[i, j] * result.S[j, i] * result.Sloc[i][j]
                    alpha_S2_mean[i] += alpha[i, j] * result.S2[i, j]
            alpha_S2loc.append(value)

    return tuple(
        (
            (
                result.subspace_grad_loc[i]
                if getattr(module, "use_subspace", False)
                else module.energy_weights[i] * (result.eloc[i] - result.e_mean[i])
            )
            + result.beta * (result.qloc[i] - result.q_mean[i])
            + alpha_S2loc[i]
            - alpha_S2_mean[i]
        ).detach()
        for i in range(module.K)
    )


def penalty_grad_psi(module: nn.Module, result: PenaltyResult) -> tuple[Tensor, ...]:
    """Common-envelope residual multiplying dPsi_i*, including Psi_i nodes."""
    psi, hpsi, qpsi = result.shared_psi, result.shared_hpsi, result.shared_qpsi
    norm = result.shared_norm
    values = []
    if getattr(module, "use_subspace", False):
        inverse = torch.linalg.inv(result.S_norm)
        inverse_h_inverse = inverse @ result.H @ inverse
        scale = norm.rsqrt()
    for i in range(module.K):
        if getattr(module, "use_subspace", False):
            coefficient = scale[i] * (
                (hpsi * scale) @ inverse[:, i] - (psi * scale) @ inverse_h_inverse[:, i]
            )
            mean = (result.shared_weight * psi[:, i].conj() * coefficient).sum()
            all_reduce_tensor(mean)
            value = norm[i] * coefficient - mean * psi[:, i]
        else:
            value = module.energy_weights[i] * (hpsi[:, i] - result.e_mean[i].real * psi[:, i])
        value = value + result.beta * (qpsi[:, i] - result.q_mean[i].real * psi[:, i])
        others = range(module.K) if module.use_twoside else range(i)
        for j in others:
            if j != i:
                value = value + module.alpha[i, j] * (
                    result.S[j, i] * psi[:, j] - result.S2[i, j] * psi[:, i]
                )
        values.append(value.detach())
    return tuple(values)


def Penalty_grad(
    model: nn.Module | DDP,
    result: PenaltyResult,
    bw_batch: int = -1,
    dtype: torch.dtype = torch.double,
) -> Tensor:
    r"""Calculate the gradient of L in Eqs. (62)-(72)."""
    module = model.module if isinstance(model, DDP) else model
    K = module.K
    samples = result.samples
    probs = result.probs
    shared = result.shared_weight is not None
    if shared:
        probs = tuple(result.shared_weight / norm for norm in result.shared_norm)
        grad_loc = penalty_grad_psi(module, result)
    else:
        grad_loc = penalty_grad_loc(module, result)

    dim = max(sample.size(0) for sample in samples)
    batch = dim if bw_batch == -1 else bw_batch
    n_batch = max(math.ceil(sample.size(0) / batch) for sample in samples)
    if isinstance(model, DDP) and get_world_size() > 1:
        n_batch_all = torch.tensor(n_batch, device=samples[0].device)
        all_reduce_tensor(n_batch_all, op=torch.distributed.ReduceOp.MAX)
        n_batch = int(n_batch_all.item())

    loss_sum = torch.zeros((), device=samples[0].device, dtype=torch.double)
    for ibatch in range(n_batch):
        x_batch, p_batch, grad_batch = [], [], []
        for x, p, value in zip(samples, probs, grad_loc):
            begin = ibatch * batch
            end = min(begin + batch, x.size(0))
            if begin < end:
                x_batch.append(x[begin:end])
                p_batch.append(p[begin:end] * get_world_size())
                grad_batch.append(value[begin:end])
            else:
                # Keep the DDP forward graph identical on every rank.
                x_batch.append(x[:1])
                p_batch.append(torch.zeros_like(p[:1]))
                grad_batch.append(torch.zeros_like(value[:1]))

        context = model.no_sync() if isinstance(model, DDP) and ibatch < n_batch - 1 else nullcontext()
        with context:
            psi = model(x_batch)
            loss = torch.zeros((), device=samples[0].device, dtype=torch.double)
            for i in range(K):
                log_psi = psi[i] if shared else (psi[i].log() if psi[i].is_complex() else psi[i].abs().log())
                loss += 2 * torch.sum(
                    p_batch[i].to(log_psi.real.dtype) * grad_batch[i].to(log_psi.dtype) * log_psi.conj()
                ).real.to(dtype)
            loss.backward()
        loss_sum += loss.detach()

    loss_sum = all_reduce_tensor(loss_sum, in_place=False)[0]
    processes_synchronize()
    if get_rank() == 0:
        grad = [p.grad.reshape(-1) for p in module.parameters() if p.grad is not None]
        if grad:
            logger.debug(
                f"Penalty GD |Gi|: {0.5 * torch.linalg.vector_norm(torch.cat(grad)):.4e}",
                master=True,
            )
        logger.info(f"Reduce-loss: {loss_sum.item():.4E}", master=True)
    return loss_sum
