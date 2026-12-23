import torch

from collections.abc import Callable
from typing import List, Union
from torch import nn, Tensor

from loguru import logger
from pynqs.distributed import all_reduce_tensor, get_rank, get_world_size


def nqs_to_nes(x: Tensor, K: int):
    """
    x: (K*nbatch,...) -> (nbatch,K,..)
    """
    nbatch = x.shape[0] // K
    return x.reshape(nbatch, K, -1)


def nes_to_nqs(x: Tensor, K: int):
    """
    x: (nbatch,K,...) -> (K*nbatch,...)
    """
    nbatch, _K = x.shape[:2]
    assert _K == K
    return x.reshape(nbatch * K, -1)


class Excitedwavefunctions(nn.Module):
    """
    Args:
        single_ansatz: The single-state ansatz (wavefunction model) with (nqubits,nele).
        K: Number of excited states to compute.
        nqubits: Number of spin orbitals for one state (i.e., per-state input dimension).
        nele: Number of electrons for one state.
    """

    def __init__(
        self,
        single_ansatz: nn.Module,
        K: int,
        # NN parameters
        nqubits: int,
        nele: int,
        dtype: str = torch.float64,
        device: str = "cpu",
        save_n_eloc: str | None = None,
    ) -> None:
        super(Excitedwavefunctions, self).__init__()
        self.single_ansatz = nn.ModuleList(single_ansatz)
        self.nqubits = nqubits
        self.nele = nele
        self.dtype = dtype
        self.device = device
        self.K = K
        self.save_n_eloc = save_n_eloc
        self._eloc_save_index = 0

        from pynqs.config import samples_topk_config

        if samples_topk_config.debug:
            raise ValueError(
                "Please call `from pynqs.config import samples_topk_config; samples_topk_config.apply(debug=False)`"
            )

    def extra_repr(self) -> str:
        single_num = [
            sum(p.numel() for p in self.single_ansatz[k].parameters() if p.requires_grad)
            for k in range(0, self.K, 1)
        ]
        return f"[NES] K: {self.K}, number of parameters: {single_num}"

    def log_eloc_samples(self, eloc_matrix: Tensor, eloc: Tensor) -> None:
        if get_rank() != 0:
            return
        logger.info(f"NES eloc matrix (KxK):\n{eloc_matrix}", master=True)
        if path := self.save_n_eloc:
            path = path.format(index=self._eloc_save_index) if "{index" in path else path
            self._eloc_save_index += 1
            eigvals = torch.sort(torch.linalg.eigvals(eloc).real, dim=-1).values.cpu()
            torch.save(eigvals, path)
            logger.info(f"Saved {eigvals.shape[0]} NES Eloc eigvalue samples to {path}", master=True)

    def forward(self, x: Tensor):
        """
        x: shape (K*nbatch,nqubits) or (nbatch,K,nqubits) or (nbatch,K*nqubits)
        """
        if self.K == 1:
            value = self.single_ansatz[0](x.reshape(-1, self.nqubits)).reshape(-1)
            return value[0] if value.numel() == 1 else value

        if x.dim() == 1:
            x = x[None, :]  # for vmap
        x = x.view(-1, self.K, self.nqubits)  # (nbatch, K, nqubits)

        cols = []
        for j in range(self.K):
            ansatz_ = self.single_ansatz[j]
            cols.append(
                torch.stack([ansatz_(x[:, k, :]).reshape(-1) for k in range(self.K)], dim=1)
            )  # (nbatch, K)

        Psi = torch.stack(cols, dim=2)  # (nbatch, K, K)
        # det = torch.linalg.det(Psi) # (nbatch)
        sign, vals = torch.linalg.slogdet(Psi)
        det = sign * torch.exp(vals)
        return det[0] if det.numel() == 1 else det

    @torch.no_grad
    def update_normalization(self, temp_L2):
        normalization = temp_L2 ** (1 / self.nele)
        normalization = normalization ** (1 / self.K)
        for k in range(0, self.K, 1):
            ansatz_ = self.single_ansatz[k]
            n0 = ansatz_.normalization + 0.0
            ansatz_.normalization /= normalization
        if get_rank() == 0:
            logger.info(f"Backflow normalization: {n0:.3e} -> {normalization:.3e}", master=True)


class Targetwavefunctions(nn.Module):
    """
    *** If the class of this part is unclear, please refer to the manual.
        At present, it is only used for NES calculations.

    Args:
        single_ansatz: The single-state ansatz (wavefunction model) with (nqubits,nele).
        c: coeff. of single_ansatz.
    """

    def __init__(
        self,
        single_ansatz: nn.Module,
        c: Union[Tensor, List[float], List[complex]] = None,
        dtype: str = torch.float64,
        device: str = "cpu",
    ) -> None:
        super(Targetwavefunctions, self).__init__()
        self.single_ansatz = nn.ModuleList(single_ansatz)
        if isinstance(c, list):
            self.c = torch.tensor(c, dtype=dtype, device=device)
        else:
            self.c = torch.as_tensor(c, dtype=dtype, device=device)

    def forward(self, x: Tensor):
        psi = self.c[0] * self.single_ansatz[0](x)
        for k in range(1, len(self.single_ansatz)):
            psi = psi + self.c[k] * self.single_ansatz[k](x)
        return psi

    def extra_repr(self) -> str:
        single_num = [
            sum(p.numel() for p in self.single_ansatz[k].parameters() if p.requires_grad)
            for k in range(0, len(self.single_ansatz), 1)
        ]
        return f"[single_ansatz] num: {len(self.single_ansatz)}, number of parameters: {single_num}, c = {self.c}"


# The following three functions ref. William A Wheeler et al 2024 Electron.Struct. 6 025001.
def wheeler_lambda_c(energies: Tensor | List[float], energy_weights: Tensor | List[float]) -> Tensor:
    """
    Return Wheeler's common critical overlap penalty.

    Energies must be ordered from low to high, with strictly decreasing weights whenever the corresponding energies differ.
    """
    energies = torch.as_tensor(energies, dtype=torch.float64)
    if torch.any(energies[1:] < energies[:-1]):
        raise ValueError("energies must be ordered from low to high")
    energy_weights = torch.as_tensor(energy_weights, dtype=torch.float64, device=energies.device)
    i, j = torch.triu_indices(energies.numel(), energies.numel(), offset=1, device=energies.device)
    gaps = energies[j] - energies[i]
    distinct = gaps > 0
    weight_gaps = energy_weights[i] - energy_weights[j]

    pair_critical = torch.zeros_like(gaps)
    pair_critical[distinct] = (
        gaps[distinct] * energy_weights[i[distinct]] * energy_weights[j[distinct]] / weight_gaps[distinct]
    )
    return pair_critical.max()


def wheeler_lambda_c_from_energies(energies: Tensor | List[float]) -> Tensor:
    """
    Return the first nonzero excitation gap used as Wheeler's lambda c.
    """
    energies = torch.as_tensor(energies, dtype=torch.float64)
    if torch.any(energies[1:] < energies[:-1]):
        raise ValueError("energies must be ordered from low to high")
    gaps = energies[1:] - energies[0]
    positive_gaps = gaps[gaps > 0]
    if positive_gaps.numel() == 0:
        raise ValueError(
            "States with identical energies cannot be computed using the penalty excited-state method."
        )
    return positive_gaps[0]


def wheeler_weights_from_lambda_c(
    energies: Tensor | List[float], lambda_c: Tensor | float, max_iter: int = 100
) -> Tensor:
    """
    Return normalized Wheeler weights wi from a chosen lambda c.
    """
    energies = torch.as_tensor(energies, dtype=torch.float64)
    if torch.any(energies[1:] < energies[:-1]):
        raise ValueError("energies must be ordered from low to high")
    lambda_c = torch.as_tensor(lambda_c, dtype=torch.float64, device=energies.device)

    gaps = energies - energies[0]
    w0 = energies.new_tensor(1.0 / energies.numel())
    for _ in range(max_iter):
        relative_weights = 1.0 / (1.0 + gaps * w0 / lambda_c)
        w0 = 1.0 / relative_weights.sum()
    weights = w0 / (1.0 + gaps * w0 / lambda_c)

    calculated_lambda_c = wheeler_lambda_c(energies, weights)
    if not torch.isclose(calculated_lambda_c, lambda_c, rtol=1.0e-10, atol=1.0e-12):
        raise RuntimeError("Wheeler weight iteration did not converge")
    return weights


class AdaptiveAlpha:
    """Szabo et al., JCTC 2024, Eq. (17), with current-batch EWM statistics.

    For i < j use the lower-index state's local-energy standard deviation.
    ema_rate is an implementation choice (not specified in the paper's main text).
    Controller history is excluded from wavefunction checkpoints; fresh runs only.
    """

    def __init__(
        self,
        K: int,
        alpha_tilde: float = 4.0,
        ema_rate: float = 0.05,
        device: torch.device | str = "cpu",
        alpha_init: float | None = None,
    ) -> None:
        if K < 1 or not 1 < alpha_tilde < float("inf") or not 0 < ema_rate <= 1:
            raise ValueError("Need K >= 1, finite alpha_tilde > 1 and 0 < ema_rate <= 1")
        if alpha_init is not None and not 0 < alpha_init < float("inf"):
            raise ValueError("alpha_init must be finite and positive")
        self.K, self.alpha_tilde, self.ema_rate = K, alpha_tilde, ema_rate
        self.alpha_init = alpha_init
        self.mean_energy = torch.zeros(K, dtype=torch.float64, device=device)
        self.mean_std = torch.zeros_like(self.mean_energy)
        self.alpha = (
            torch.ones(K, K, dtype=torch.float64, device=device)
            - torch.eye(K, dtype=torch.float64, device=device)
        ) * (alpha_init or 0.0)
        self.initialized = False

    def __call__(self, epoch: int) -> Tensor:
        return self.alpha

    @torch.no_grad()
    def observe(self, mean: Tensor, eloc: tuple[Tensor, ...], probs: tuple[Tensor, ...]) -> Tensor:
        mean = mean.real.to(self.mean_energy)
        variance = torch.stack(
            [(p * (e.real - mean[i]).square()).sum() for i, (e, p) in enumerate(zip(eloc, probs))]
        )
        all_reduce_tensor(variance)
        std = variance.clamp_min(0).sqrt().to(self.mean_std)
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("Nonfinite energy statistics for AdaptiveAlpha")
        first = not self.initialized
        if first:
            self.mean_energy.copy_(mean)
            self.mean_std.copy_(std)
            self.initialized = True
        else:
            self.mean_energy.lerp_(mean, self.ema_rate)
            self.mean_std.lerp_(std, self.ema_rate)
        gap = (self.mean_energy[:, None] - self.mean_energy[None, :]).abs()
        upper = torch.triu(self.alpha_tilde * torch.maximum(gap, self.mean_std[:, None]).clamp_min(1e-3), 1)
        target = upper + upper.T
        if self.alpha_init is None:
            self.alpha.copy_(target)
        elif not first:
            # Optional legacy warm start; the article-mode test leaves alpha_init=None.
            self.alpha.lerp_(target, self.ema_rate)
        return self.alpha


class Penaltywavefunctions(nn.Module):
    """
    Wave functions in ref.
        J. Chem. Theory Comput. 2024, 20, 7922−7935 (alpha_{ij})
        William A Wheeler et al 2024 Electron.Struct. 6 025001 (wi)

    Args:
        single_ansatz: List of single Ansätze.
        alpha: Symmetric (K, K) matrix with zero diagonal, or alpha(epoch) function.
        beta: Scalar spin-penalty coefficient, or beta(epoch) function.
        use_twoside: If False, only the higher state receives the gradient of each Sum alpha_ij |S_ij|^2 term.
        energy_weights: Positive K weights w_i, i=1,...,K. Defaults to equal weights.
        use_diag: Mix states with a (K, K) matrix updated by rediagonalization.
        c: Initial mixing matrix when use_diag=True; defaults to the identity.
        use_subspace: Replace the equal-weight energy sum by Tr(S^-1 H); keep the penalties.
        use_1sample: Sample sum_i |Psi_i|^2 once and reweight the common configurations for each state.
    """

    def __init__(
        self,
        single_ansatz: List[nn.Module],
        alpha: Tensor | List[List[float]] | Callable[[int], Tensor | List[List[float]]],
        beta: Tensor | float | Callable[[int], Tensor | float],
        nqubits: int,
        nele: int,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
        use_twoside: bool = False,
        energy_weights: Tensor | List[float] | None = None,
        use_diag: bool = False,
        c: Tensor | List[List[float]] | None = None,
        use_subspace: bool = False,
        use_1sample: bool = False,
    ) -> None:
        super(Penaltywavefunctions, self).__init__()

        if len({id(ansatz) for ansatz in single_ansatz}) != len(single_ansatz):
            raise ValueError("Penalty states must be distinct modules")

        self.single_ansatz = nn.ModuleList(single_ansatz)
        self.K = len(single_ansatz)
        self.nqubits = nqubits
        self.nele = nele
        self.dtype = dtype
        self.device = device
        self.use_twoside = bool(use_twoside)
        self.use_diag = bool(use_diag)
        self.use_subspace = bool(use_subspace)
        self.use_1sample = bool(use_1sample)
        if self.use_diag:
            c = (
                torch.eye(self.K, dtype=dtype, device=device)
                if c is None
                else torch.as_tensor(c, dtype=dtype, device=device).detach().clone()
            )  # (K, K)
            if c.shape != (self.K, self.K) or not torch.isfinite(c).all():
                raise ValueError(f"CHECK c shape ({self.K}, {self.K}), got {tuple(c.shape)}")
            self.c = c  # (K, K), supplied by the input; excluded from checkpoints

        self.alpha_schedule = alpha if callable(alpha) else None
        self.beta_schedule = beta if callable(beta) else None

        alpha = self.alpha_schedule(0) if self.alpha_schedule is not None else alpha
        beta = self.beta_schedule(0) if self.beta_schedule is not None else beta

        alpha = torch.as_tensor(alpha, dtype=torch.float64, device=device).detach().clone()
        beta = torch.as_tensor(beta, dtype=torch.float64, device=device).detach().clone()
        self.check_penalty_coefficients(alpha, beta)
        if energy_weights is None:
            energy_weights = torch.ones(self.K, dtype=torch.float64, device=device)
        energy_weights = torch.as_tensor(energy_weights, dtype=torch.float64, device=device).detach().clone()
        if energy_weights.shape != (self.K,) or not torch.isfinite(energy_weights).all():
            raise ValueError(f"energy_weights must be finite with shape ({self.K},)")
        if torch.any(energy_weights <= 0):
            raise ValueError("energy_weights must be positive")
        if self.use_subspace and not torch.allclose(energy_weights, torch.ones_like(energy_weights)):
            raise ValueError("use_subspace=True replaces sum_i E_i and requires energy_weights=1")

        self.alpha = alpha  # (K, K), supplied by the input; excluded from checkpoints
        self.beta = beta  # ()
        self.energy_weights = energy_weights  # (K,)

    def check_penalty_coefficients(self, alpha: Tensor, beta: Tensor) -> None:
        if alpha.shape != (self.K, self.K):
            raise ValueError(f"alpha must have shape ({self.K}, {self.K}), got {tuple(alpha.shape)}")

        if beta.ndim != 0:
            raise ValueError(f"beta must be a scalar, got shape {tuple(beta.shape)}")

        if not torch.isfinite(alpha).all() or not torch.isfinite(beta):
            raise ValueError("alpha and beta must be finite")

        if not torch.allclose(alpha, alpha.T):
            raise ValueError("alpha must be symmetric")

        if not torch.allclose(
            torch.diag(alpha),
            torch.zeros_like(torch.diag(alpha)),
        ):
            raise ValueError("alpha diagonal must be zero")

    @torch.no_grad()
    def update_penalty(self, epoch: int) -> None:
        """Set this step's coefficients before eloc, loss and gradient evaluation."""
        if self.alpha_schedule is None and self.beta_schedule is None:
            return
        alpha = self.alpha_schedule(epoch) if self.alpha_schedule is not None else self.alpha
        beta = self.beta_schedule(epoch) if self.beta_schedule is not None else self.beta
        alpha = torch.as_tensor(alpha, dtype=self.alpha.dtype, device=self.alpha.device)
        beta = torch.as_tensor(beta, dtype=self.beta.dtype, device=self.beta.device)
        self.check_penalty_coefficients(alpha, beta)
        self.alpha.copy_(alpha)
        self.beta.copy_(beta)
        if get_rank() == 0 and not isinstance(self.alpha_schedule, AdaptiveAlpha):
            logger.info(
                f"Penalty coefficients at epoch {epoch}: "
                f"alpha={self.alpha.tolist()}, beta={self.beta.item():.8e}",
                master=True,
            )

    def get_state(self, k: int) -> nn.Module:
        """Psi_k(x) = sum_l single_ansatz[l](x) * c[l, k]."""
        if not self.use_diag:
            return self.single_ansatz[k]
        # c[:, k] is a view: existing sampler wrappers see in-place matrix updates.
        return Targetwavefunctions(self.single_ansatz, self.c[:, k], dtype=self.c.dtype, device=self.c.device)

    @torch.no_grad()
    def update_diag(self, c: Tensor) -> None:
        """Compose eigenvectors in the current unnormalized-state basis."""
        if not self.use_diag:
            return
        if get_rank() == 0:
            if not self.c.is_complex() and c.is_complex() and c.imag.abs().max() > 1e-8:
                logger.warning(
                    "Penalty mixing unchanged: real ansatz received complex eigenvectors", master=True
                )
            else:
                c = c if self.c.is_complex() else c.real  # (K, K)
                self.c.copy_(self.c @ c.to(self.c))  # (K, K), original basis -> new states
        if get_world_size() > 1:
            torch.distributed.broadcast(self.c, src=0)

    def forward(self, x: List[Tensor]):
        if len(x) != self.K:
            raise ValueError(f"Expected {self.K} state samples, got {len(x)}")
        return tuple(self.get_state(k)(state) for k, state in enumerate(x))

    def sample(self, x: Tensor) -> Tensor:
        """Positive sampling amplitude with density sum_i |Psi_i(x)|^2."""
        values = torch.stack([self.get_state(k)(x).reshape(-1) for k in range(self.K)])
        return torch.linalg.vector_norm(values, dim=0)

    @torch.no_grad()
    def update_normalization(self, temp_L2):
        if self.use_diag:
            self.c.div_(temp_L2[None, :])  # (K, K), normalize mixed states column by column
            return
        normalization = temp_L2 ** (1 / self.nele)
        for k in range(self.K):
            self.single_ansatz[k].normalization /= normalization[k]
        if get_rank() == 0:
            logger.info(f"Penalty normalization factors: {normalization}", master=True)

    def extra_repr(self) -> str:
        nparams = [
            sum(p.numel() for p in self.single_ansatz[k].parameters() if p.requires_grad)
            for k in range(self.K)
        ]
        return (
            f"[Penalty] K: {self.K}, parameters: {nparams}, use_twoside: {self.use_twoside}, "
            f"use_diag: {self.use_diag}, use_subspace: {self.use_subspace}, use_1sample: {self.use_1sample}"
        )
