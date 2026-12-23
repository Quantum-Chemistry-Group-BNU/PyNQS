from __future__ import annotations

import __main__
import time
import os
import collections
import sys
import warnings
import torch
import torch.distributed as dist
import numpy as np
import math
import types

from copy import deepcopy
from typing import Callable, Union, List, Optional
from torch import Tensor
from torch.optim.optimizer import Optimizer
from torch.nn.parallel import DistributedDataParallel as DDP
from loguru import logger

from pynqs.ansatz.hybrid.excited import nqs_to_nes, nes_to_nqs
from pynqs.optim.grad.march import March
from pynqs.optim.grad.adamsr import AdamSR
from pynqs.utils.hamiltonian import ElectronInfo
from pynqs.ci import CITrain
from pynqs.utils.ci import CIWavefunction
from pynqs.distributed import (
    all_reduce_tensor,
    get_rank,
    get_world_size,
    processes_synchronize,
    gather_tensor,
)
from pynqs.energy.eloc import Penalty_loc, log_penalty_result
from pynqs.libs.C_extension import unpackbits

# Keep optimizer-module imports compatible with existing inputs and serialized configs.
from .config import IterativeConfig, TraceConfig, SRConfig, LMConfig, RGNConfig
from .grad.sr import SRState
from .base import BaseVMCOptimizer
from .grad.kfac import KFACPreconditioner
from .grad import Penalty_grad, Penalty_SR, format_layer_groups, sr_grad, LM_grad, RGN_grad, try_step_update

from torch.optim.lr_scheduler import LRScheduler


class VMCOptimizer(BaseVMCOptimizer):
    """
    General VMC optimization and pre-train process
    """

    def __init__(
        self,
        nqs: DDP,
        sampler_param: dict,
        electron_info: ElectronInfo,
        opt: Optimizer,
        lr_scheduler: Union[List[LRScheduler], LRScheduler] = None,
        max_iter: int = 2000,
        checkpoint: str = None,
        read_model_only: bool = False,
        only_sample: bool = False,
        pre_CI: CIWavefunction = None,
        pre_train_info: dict = None,
        clean_opt_state: bool = False,
        noise_lambda: float = 0.05,
        sr_config: SRConfig | None = None,
        lm_config: LMConfig | None = None,
        rgn_config: RGNConfig | None = None,
        interval: int = 100,
        prefix: str = "VMC",
        MAX_AD_DIM: int = -1,
        kfac: KFACPreconditioner | None = None,
        use_clip_grad: bool = False,
        max_grad_norm: float = 1.0,
        max_grad_value: float = 1.0,
        start_clip_grad: int = 0,
        clip_grad_method: str = "l2",
        clip_grad_scheduler: Optional[Callable[[int], float]] = None,
        use_3sigma: bool = False,
        k_step_clip: int = 100,
        use_spin_raising: bool = False,
        spin_raising_coeff: float = 1.0,
        only_output_spin_raising: bool = False,
        spin_raising_scheduler: Optional[Callable[[int], float]] = None,
        clip_eloc: bool = False,
        store_O_on_cpu: bool = False,
        intermediate: int = None,
        callback: Callable = None,
        extra_penalty: Callable = None,
        NES_w: Tensor = None,
        **deprecated_kwargs,
    ) -> None:
        if store_O_on_cpu:
            raise NotImplementedError("VMCOptimizer does not support store_O_on_cpu=True")
        if isinstance(opt, AdamSR):
            if sr_config is not None:
                raise ValueError("Put vanilla/correction SRConfig in AdamSR(...), not VMCOptimizer.sr_config")
            if lm_config is not None or rgn_config is not None or kfac is not None:
                raise ValueError("AdamSR cannot be combined with LM, RGN or KFAC")
        # Print the direction calculation separately from the parameter optimizer.
        if only_sample:
            self._gradient_info = "Gradient: Disabled (only_sample=True)\n"
        elif isinstance(opt, AdamSR):
            self._gradient_info = (
                f"Gradient: AdamSR\n  vanilla={opt.vanilla}\n  correction={opt.correction}\n"
            )
        elif isinstance(opt, March):
            self._gradient_info = "Gradient: March\n"
        elif sr_config is not None or lm_config is not None or rgn_config is not None:
            if sr_config is not None:
                config = sr_config
            elif lm_config is not None:
                config = lm_config
            else:
                config = rgn_config
            values = vars(config).copy()
            if isinstance(sr_config, SRConfig):
                values = {
                    key: values[key]
                    for key in (
                        "space",
                        "solver",
                        "damping",
                        "damping_mode",
                        "layer_sr",
                    )
                }
                if sr_config.layer_groups is not None:
                    values["layer_groups"] = sr_config.layer_groups
                if sr_config.solver == "iterative":
                    values["iterative"] = sr_config.iterative
            self._gradient_info = f"Gradient:\n{type(config).__name__} (\n"
            self._gradient_info += "".join(f"    {key}: {value}\n" for key, value in values.items()) + ")\n"
        else:
            self._gradient_info = "Gradient: Ordinary\n"

        super().__init__(
            nqs=nqs,
            sampler_param=sampler_param,
            electron_info=electron_info,
            opt=opt,
            lr_scheduler=lr_scheduler,
            max_iter=max_iter,
            checkpoint=checkpoint,
            read_model_only=read_model_only,
            only_sample=only_sample,
            interval=interval,
            prefix=prefix,
            MAX_AD_DIM=MAX_AD_DIM,
            kfac=kfac,
            use_clip_grad=use_clip_grad,
            clip_grad_method=clip_grad_method,
            use_3sigma=use_3sigma,
            k_step_clip=k_step_clip,
            max_grad_norm=max_grad_norm,
            max_grad_value=max_grad_value,
            clip_grad_scheduler=clip_grad_scheduler,
            start_clip_grad=start_clip_grad,
            use_spin_raising=use_spin_raising,
            spin_raising_coeff=spin_raising_coeff,
            only_output_spin_raising=only_output_spin_raising,
            spin_raising_scheduler=spin_raising_scheduler,
            clip_eloc=clip_eloc,
            NES_w=NES_w,
            **deprecated_kwargs,
        )

        # pre-train CI wavefunction
        self.pre_CI = pre_CI
        self.pre_train_info = pre_train_info
        self.noise_lambda = noise_lambda
        self.clean_opt_state = clean_opt_state

        self.store_O_on_cpu = store_O_on_cpu
        self.log_parameter_updates = False
        self.intermediate = intermediate

        # layer-SR/SR ref: 2510.08430
        self._sr_state = SRState()
        self.sr_config = deepcopy(sr_config) if sr_config is not None else None
        self.lm_config = deepcopy(lm_config) if lm_config is not None else None
        self.rgn_config = deepcopy(rgn_config) if rgn_config is not None else None

        if isinstance(self.opt, AdamSR) and (self.iNES or self.iPenalty or self.sampler.use_multi_psi):
            raise NotImplementedError("AdamSR supports ordinary single-wavefunction minSR only")

        if self.iNES and self.lm_config is not None:
            raise NotImplementedError("LM does not support NES wavefunctions")

        penalty_option = (
            isinstance(self.opt, March),
            self.lm_config is not None,
            self.rgn_config is not None,
            self.kfac is not None,
            spin_raising_scheduler is not None,
            only_output_spin_raising,
            clip_eloc,
            extra_penalty is not None,
        )
        if self.iPenalty and any(penalty_option):
            raise NotImplementedError("Penaltywavefunctions does not support the requested optimizer option")

        if self.iPenalty and self.sr_config is not None:
            if self.sr_config.damping_mode != "absolute":
                raise NotImplementedError("Penalty SR supports absolute damping only")
            module = self.model.module if isinstance(self.model, DDP) else self.model
            if module.use_diag:
                raise NotImplementedError("SR/minSR is not supported when use_diag=True")
            if self.sr_config.solver == "iterative":
                raise NotImplementedError("Penaltywavefunctions does not support iterative sr_method")
            if self.sr_config.layer_sr or self.sr_config.layer_groups is not None:
                raise NotImplementedError("Penaltywavefunctions does not support layer-SR")

        if self.rank == 0 and not self.iPenalty:
            config = self.opt.vanilla if isinstance(self.opt, AdamSR) else self.sr_config
            if config is not None and config.layered:
                model_for_groups = self.model.module if isinstance(self.model, DDP) else self.model
                logger.info(
                    "{}\n{}",
                    "AdamSR" if isinstance(self.opt, AdamSR) else "SR",
                    format_layer_groups(model_for_groups, config.layer_groups),
                    master=True,
                )
        # ref: PHYS. REV. X 15, 011047 (2025)
        self.use_FreeEnergy = False
        self.temp_func = lambda step: 0.5 * math.exp(-0.02 * step)

        # avoid ansatz remove CI-Det
        model = self.model.module
        if hasattr(model, "remove_det") and model.remove_det:
            raise TypeError(f"NQS does not support removing CI-Det")
        if hasattr(model, "det_lut") and model.det_lut is not None:
            raise TypeError(f"NQS does not support removing CI-Det")

        if callback is not None:
            self.callback = types.MethodType(callback, self)
        if extra_penalty is not None:
            self.extra_penalty = types.MethodType(extra_penalty, self)

    def read_checkpoint(self, checkpoint: str, read_model_only: bool = False) -> None:
        self._sr_state = SRState()
        if isinstance(self.opt, AdamSR):
            self.opt.reset_runtime_state()
        super().read_checkpoint(checkpoint, read_model_only)

    def _run_penalty(self) -> None:
        begin_vmc = time.time_ns()
        if self.rank == 0:
            logger.info(f"Begin VMC iteration: {time.ctime()}", master=True)

        # M(M+1)
        M = 0.5 * (self.noa - self.nob)  # Ms
        MM1 = M * (M + 1.0)

        for epoch in range(self.max_iter):
            t0 = time.time_ns()

            if self.lr_scheduler is not None:
                _epoch = self.lr_scheduler[0].last_epoch
            elif len(self.grad_e_lst[0]) > epoch:
                _epoch = len(self.grad_e_lst[0])
            else:
                _epoch = epoch

            self.model.module.update_penalty(_epoch if not self.only_sample else epoch)
            was_training = self.model.training
            self.model.eval()
            samples, probs, WF_LUT, n_samples = self.sampler.run(
                epoch=_epoch if not self.only_sample else epoch,
            )
            penalty_result = Penalty_loc(
                samples,
                probs,
                self.h1e,
                self.h2e,
                self.model.module,
                self.sorb,
                self.nele,
                self.noa,
                self.nob,
                self.sampler.eloc_param,
                n_samples=n_samples,
                WF_LUT=WF_LUT,
                use_spin_raising=self.sampler.use_spin_raising,
                h1e_spin=self.sampler.h1e_spin,
                h2e_spin=self.sampler.h2e_spin,
                dtype=self.default_dtype,
                MM1=MM1,
            )
            self.model.train(was_training)

            log_penalty_result(penalty_result, ecore=self.sampler.ecore)
            if self.only_sample:
                if self.model.module.use_diag:
                    self.model.module.update_diag(penalty_result.c)
                delta = (time.time_ns() - t0) / 1.00e09
                if self.rank == 0:
                    s = f"{epoch}-th only Sampling finished, cost time {delta:.3f} s\n"
                    s += "=" * 100
                    logger.info(s, master=True)
                continue

            t1 = time.time_ns()
            if self.sr_config is None:
                Penalty_grad(
                    self.model,
                    penalty_result,
                    bw_batch=self.MAX_AD_DIM,
                    dtype=self.default_dtype,
                )
            else:
                damping_lambda = self.sr_config.damping_at(_epoch)
                if self.rank == 0:
                    logger.info(
                        f"Penalty SR damping_lambda at epoch {_epoch}: {damping_lambda:.8e} "
                        f"(method={self.sr_config.space})",
                        master=True,
                    )
                Penalty_SR(
                    self.model,
                    penalty_result,
                    bw_batch=self.MAX_AD_DIM,
                    dtype=self.default_dtype,
                    damping_lambda=damping_lambda,
                    space=self.sr_config.space,
                )
            # Finish differentiation in the sampled basis before rotating the outputs.
            if self.model.module.use_diag:
                self.model.module.update_diag(penalty_result.c)
            delta_grad = (time.time_ns() - t1) / 1.00e09

            self.clip_grad(epoch=_epoch)
            energy_sum = (
                penalty_result.e_mean.real.sum()
                if penalty_result.energy_sum is None
                else penalty_result.energy_sum
            )
            e_total = energy_sum.item() + self.model.module.K * self.sampler.ecore
            self.save_grad_energy(e_total)

            t2 = time.time_ns()
            self.update_param(epoch=epoch)
            with torch.no_grad():
                wf = self.model.module(penalty_result.samples)
                norm = []
                for value in wf:
                    l2 = value.abs().square().sum()
                    all_reduce_tensor(l2)
                    norm.append(torch.sqrt(l2))
                norm = torch.stack(norm)
                if self.rank == 0:
                    norm_text = " ".join(f"{value.item():.4E}" for value in norm)
                    logger.info(f"L2(psi by state): [{norm_text}]", master=True)
                self.model.module.update_normalization(norm)
            delta_update = (time.time_ns() - t2) / 1.00e09

            self.save_checkpoint(epoch=epoch)
            self.save_intermediate(epoch=epoch)

            if hasattr(self, "callback"):
                local_vars = locals()
                local_vars.pop("self", None)
                self.callback(**local_vars)

            delta = (time.time_ns() - t0) / 1.00e09
            cost = torch.tensor([delta_grad, delta_update, delta], device=self.device)
            all_reduce_tensor(cost, op=dist.ReduceOp.MAX)
            self.logger_iteration_info(epoch=epoch, cost=cost)

            if self.sampler.use_LUT and self.sampler.WF_LUT is not None:
                for wf_lut in self.sampler.WF_LUT:
                    if wf_lut is not None:
                        wf_lut.clean_memory()
            del samples, probs, penalty_result, cost

        total_time = (time.time_ns() - begin_vmc) / 1.0e09
        processes_synchronize()
        if self.rank == 0:
            s = f"End VMC iteration: {time.ctime()}"
            s += f"total cost time: {total_time:.3E} s, "
            s += f"{total_time/60:.3E} min {total_time/3600:.3E} h"
            logger.info(s, master=True)

    # @profile(precision=4, stream=open('opt_memory_profiler.log','w+'))
    def run(self) -> None:
        if self.iPenalty:
            return self._run_penalty()

        begin_vmc = time.time_ns()
        if self.rank == 0:
            logger.info(f"Begin VMC iteration: {time.ctime()}", master=True)
        for epoch in range(self.max_iter):
            t0 = time.time_ns()

            # change random seed, continue train from checkpoint
            if self.lr_scheduler is not None:
                _epoch = self.lr_scheduler[0].last_epoch
            else:
                # read checkpoint
                if len(self.grad_e_lst[0]) > epoch:
                    _epoch = len(self.grad_e_lst[0])
                else:
                    _epoch = epoch

            was_training = self.model.training
            kfac_context = self.kfac.disabled() if hasattr(self.kfac, "disabled") else None
            try:
                if kfac_context is not None:
                    kfac_context.__enter__()
                self.model.eval()
                state, state_prob, (eloc, sloc), (eloc_mean, sloc_mean) = self.sampler.run(
                    epoch=_epoch if not self.only_sample else epoch,
                )
            finally:
                self.model.train(was_training)
                if kfac_context is not None:
                    kfac_context.__exit__(None, None, None)

            sample_state = unpackbits(state, self.sorb)
            if self.iNES:
                sample_state = nqs_to_nes(sample_state, self.NES_K)  # (ns,K,sorb) -> (ns*K,sorb)

            if hasattr(self, "extra_penalty"):
                local_vars = locals()
                local_vars.pop("self", None)
                oloc, oloc_mean = self.extra_penalty(**local_vars)
                eloc = eloc + oloc
                eloc_mean = eloc_mean + oloc_mean

            if self.only_sample:
                delta = (time.time_ns() - t0) / 1.00e09
                if self.rank == 0:
                    s = f"{epoch}-th only Sampling finished, cost time {delta:.3f} s\n"
                    s += "=" * 100
                    logger.info(s, master=True)
                continue

            if self.spin_raising_scheduler is not None:
                c0 = self.initial_spin_spin_coeff
                self.spin_raising_coeff = self.spin_raising_scheduler(_epoch) * c0
            # calculate model grad
            t1 = time.time_ns()
            sloc = sloc * self.spin_raising_coeff
            sloc_mean = sloc_mean * self.spin_raising_coeff
            if self.only_output_spin_raising:
                sloc = torch.zeros_like(eloc)
                sloc_mean = torch.zeros_like(eloc_mean)

            if isinstance(self.opt, (March, AdamSR)):
                self.opt.solve(
                    self.model,
                    sample_state,
                    eloc + sloc,
                    eloc_mean + sloc_mean,
                    state_prob,
                    self.MAX_AD_DIM,
                    self.store_O_on_cpu,
                )
                delta_grad = (time.time_ns() - t1) / 1.00e09
            else:
                if self.sr_config is not None:
                    if self.sampler.use_multi_psi:
                        mode_name = "Layer-SR" if getattr(self.sr_config, "layer_sr", False) else "SR"
                        raise NotImplementedError(f"{mode_name} with multi-psi will be implemented in future")

                    sr_grad(
                        model=self.model.module,
                        eloc=eloc + sloc,
                        eloc_mean=eloc_mean + sloc_mean,
                        state_prob=state_prob,
                        batch_size=self.MAX_AD_DIM,
                        sample_state=sample_state,
                        config=self.sr_config,
                        step=_epoch,
                        state=self._sr_state,
                    )

                elif self.lm_config is not None:
                    lm_delta = self.lm_config.get_delta(_epoch)
                    if self.rank == 0:
                        logger.info(f"LM delta at epoch {_epoch}: {lm_delta:.8e}", master=True)
                    dtheta0 = LM_grad(
                        epoch=self.sampler.epoch,
                        x=sample_state,
                        h1e=self.h1e,  # +self.h1e_spin,
                        h2e=self.h2e,  # +self.h2e_spin,
                        sorb=self.sorb,
                        nele=self.nele,
                        noa=self.noa,
                        nob=self.nob,
                        model=self.model.module,
                        Eloc=eloc,  # +sloc,
                        Eloc_mean=eloc_mean,  # +sloc_mean,
                        state_prob=state_prob,
                        bw_batch=self.MAX_AD_DIM,
                        dtype=torch.float64,
                        device=self.device,
                        delta=lm_delta,
                    )
                    # LM update choice begining of J. Chem. Phys. 152, 024111 (2020)
                    if True:
                        try_step_update(
                            model=self.model.module,
                            sampler=self.sampler,
                            opt=self.opt,
                            dtheta0=dtheta0,
                            device=self.device,
                            dtype=self.default_dtype,
                        )
                elif self.rgn_config is not None:
                    rgn_epsilon = self.rgn_config.get_epsilon(_epoch)
                    rgn_delta = self.rgn_config.get_delta(_epoch)
                    rgn_damping_lambda = self.rgn_config.get_damping_lambda(_epoch)
                    RGN_grad(
                        epoch=self.sampler.epoch,
                        x=sample_state,
                        h1e=self.h1e,
                        h2e=self.h2e,
                        sorb=self.sorb,
                        nele=self.nele,
                        noa=self.noa,
                        nob=self.nob,
                        model=self.model.module,
                        Eloc=eloc,
                        Eloc_mean=eloc_mean,
                        state_prob=state_prob,
                        bw_batch=self.MAX_AD_DIM,
                        dtype=torch.float64,
                        device=self.device,
                        epsilon=rgn_epsilon,
                        delta=rgn_delta,
                        damping_lambda=rgn_damping_lambda,
                    )
                else:
                    # sloc = sloc * self.spin_raising_coeff
                    # sloc_mean = sloc_mean * self.spin_raising_coeff
                    # if self.only_output_spin_raising:
                    #     sloc = torch.zeros_like(eloc)
                    #     sloc_mean = torch.zeros_like(eloc_mean)

                    from .grad.energy_grad import grad

                    if not self.sampler.use_multi_psi and not self.sampler.use_spin_flip:
                        extra_psi_pow = 1.0
                    else:
                        extra_psi_pow = self.sampler.extra_psi_pow
                    grad(
                        self.model,
                        sample_state,
                        state_prob,
                        eloc + sloc,
                        eloc_mean + sloc_mean,
                        extra_psi_pow,
                        self.default_dtype,
                        self.MAX_AD_DIM,
                    )
                delta_grad = (time.time_ns() - t1) / 1.00e09

            if self.use_FreeEnergy:
                from .grad.energy_grad import entropy_grad

                t = self.temp_func(epoch)
                entropy_grad(self.model, sample_state, state_prob, t)

            # save the energy grad and clip-grad
            self.clip_grad(epoch=_epoch)
            e_total = (eloc_mean + sloc_mean).real.item() + self.ecore
            self.save_grad_energy(e_total)

            t2 = time.time_ns()
            self.update_param(epoch=epoch)

            # Callbacks receive wf_unique through locals(), even for models without normalization.
            if hasattr(self.model.module, "update_normalization") or hasattr(self, "callback"):
                with torch.no_grad():
                    wf_unique = self.model.module(sample_state)
                    self.update_backflow_norm(self.model, wf_unique, state_prob)

            delta_update = (time.time_ns() - t2) / 1.00e09

            # save the checkpoint, different-version maybe error
            self.save_checkpoint(epoch=epoch)
            self.save_intermediate(epoch=epoch)

            if hasattr(self, "callback"):
                local_vars = locals()
                local_vars.pop("self", None)
                self.callback(**local_vars)

            delta = (time.time_ns() - t0) / 1.00e09

            # All-Reduce max-time
            cost = torch.tensor([delta_grad, delta_update, delta], device=self.device)
            all_reduce_tensor(cost, op=dist.ReduceOp.MAX)
            self.logger_iteration_info(epoch=epoch, cost=cost)
            if self.sampler.use_LUT:
                if self.sampler.WF_LUT is not None:
                    self.sampler.WF_LUT.clean_memory()
            del sample_state, eloc, state, cost

        # end vmc iterations
        total_time = (time.time_ns() - begin_vmc) / 1.0e09
        processes_synchronize()
        if self.rank == 0:
            s = f"End VMC iteration: {time.ctime()}"
            s += f"total cost time: {total_time:.3E} s, "
            s += f"{total_time/60:.3E} min {total_time/3600:.3E} h"
            logger.info(s, master=True)

    def update_backflow_norm(
        self,
        model: Callable[[Tensor], Tensor],
        wf: Tensor,
        prob: Tensor,
        names: str = "psi",
    ) -> None:
        model = model.module if hasattr(model, "module") else model
        if not hasattr(model, "update_normalization"):
            return None
        # all-reduce
        # TODO: check it (zbwu-2025-11-06)
        _l2_norm = (wf.abs() ** 2).sum()
        all_reduce_tensor(_l2_norm)
        model.update_normalization(torch.sqrt(_l2_norm))
        if get_rank() == 0:
            logger.info(f"L2({names}): {_l2_norm.item():.4E}", master=True)

    def operator_expected(
        self,
        h1e: Tensor,
        h2e: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        calculate <O> using different h1e, h2e, e.g. S_S+, H.

        Returns:
            state, prob, eloc, eloc-mean
        """
        if self.rank == 0:
            logger.info(f"{'*' * 30}Begin calculating <O>{'*' * 30}", master=True)

        if self.iPenalty:
            assert h1e.shape == self.sampler.h1e.shape
            assert h2e.shape == self.sampler.h2e.shape
            samples, probs, WF_LUT, n_samples = self.sampler.run(self.max_iter)
            result = Penalty_loc(
                samples,
                probs,
                h1e.to(self.device),
                h2e.to(self.device),
                self.model.module,
                self.sorb,
                self.nele,
                self.noa,
                self.nob,
                self.sampler.eloc_param,
                n_samples=n_samples,
                WF_LUT=WF_LUT,
                dtype=self.default_dtype,
            )
            if self.rank == 0:
                logger.info(f"<O>: {result.e_mean.real.tolist()}", master=True)
                logger.info(f"{'*' * 30}End <O>{'*' * 30}", master=True)
            return result.samples, result.probs, result.eloc, result.e_mean

        h1e_old = self.sampler.h1e
        assert h1e.shape == h1e_old.shape
        self.sampler.h1e = h1e.to(self.device)

        h2e_old = self.sampler.h2e
        assert h2e.shape == h2e_old.shape
        self.sampler.h2e = h2e.to(self.device)

        # not add <S-S+>
        h1e_spin_old = self.sampler.h1e_spin
        h2e_spin_old = self.sampler.h2e_spin
        use_spin_raising = self.sampler.use_spin_raising
        self.sampler.h1e_spin = None
        self.sampler.h2e_spin = None
        self.sampler.use_spin_raising = False

        # Sampling
        self.sampler.seed += 1  # change random seed
        epoch = self.max_iter
        state, state_prob, (eloc, sloc), (eloc_mean, sloc_mean) = self.sampler.run(epoch)
        sample_state = unpackbits(state, self.sorb)

        if self.rank == 0:
            logger.info(f"<O>: {eloc_mean.real.item():.10f}")

        # revise
        self.sampler.h1e = h1e_old
        self.sampler.h2e = h2e_old
        self.sampler.h1e_spin = h1e_spin_old
        self.sampler.h2e_spin = h2e_spin_old
        self.sampler.use_spin_raising = use_spin_raising

        if self.rank == 0:
            logger.info(f"{'*'* 30}End <O>{'*' * 30}", master=True)

        return sample_state, state_prob, eloc, eloc_mean

    def noise_tune(self, noise_lambda: float = None) -> None:
        """
        NoisyTune
        ref: https://aclanthology.org/2022.acl-short.76.pdf
        """
        if noise_lambda is None:
            noise_lambda = self.noise_lambda

        # avoid tensor.numel() == 1
        def _std(tensor: Tensor):
            if tensor.numel() > 1:
                return torch.std(tensor)
            else:
                return torch.zeros_like(tensor)

        if noise_lambda > 0.0:
            for name, para in self.model.named_parameters():
                dtype = para.dtype
                device = para.device
                self.model.state_dict()[name][:] += (
                    (torch.rand(para.size(), device=device, dtype=dtype) - 0.5) * noise_lambda * _std(para)
                )

    def pre_train(self, prefix: str = None) -> None:
        if isinstance(self.opt, AdamSR):
            raise NotImplementedError(
                "CI pre-training requires a separate optimizer; construct AdamSR afterwards"
            )
        if prefix is None:
            prefix = self.prefix
        if self.lr_scheduler is not None:
            if len(self.lr_scheduler) > 1:
                raise NotImplementedError
            lr_scheduler = self.lr_scheduler[0]
        else:
            lr_scheduler = None
        t = CITrain(
            self.model,
            self.opt,
            self.pre_CI,
            self.pre_train_info,
            self.sorb,
            self.default_dtype,
            lr_scheduler,
            self.exact,
        )

        # clip-grad using VMC-opt params
        t.max_grad_norm = self.max_grad_norm
        t.use_clip_grad = self.use_clip_grad
        t.start_clip_grad = self.start_clip_grad
        if self.rank == 0:
            logger.info(f"pre-train:\n{t}", master=True)
        t.train(prefix=prefix, electron_info=self.sampler.ele_info, sampler=self.sampler)

        if self.clean_opt_state:
            self.opt.state = collections.defaultdict(dict)
            if self.rank == 0:
                s = "Clean opt-state after pre-train"
                s += "*" * 100
                logger.info(s, master=True)
        # Add noise
        self.noise_tune(self.noise_lambda)
        del t
