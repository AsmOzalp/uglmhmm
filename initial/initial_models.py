"""
Initial latent state distribution models pi_{i,k} = P(C_{i, a_i} = k | W_{i, a_i}).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..data import PanelDataset, PanelSequence


class BaseInitialModel(ABC):
    """Abstract base class for initial state distributions."""

    def __init__(self, n_states: int) -> None:
        if n_states < 1:
            raise ValueError("n_states must be >= 1.")
        self.n_states = int(n_states)

    @abstractmethod
    def initialize(
        self, dataset: PanelDataset, rng: np.random.Generator
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def log_probs(self, seq: PanelSequence) -> np.ndarray:
        """Return log P(C_{i, a_i} = k | W_{i, a_i}) of shape (K,)."""
        raise NotImplementedError

    @abstractmethod
    def m_step(
        self, dataset: PanelDataset, gamma_init: np.ndarray
    ) -> None:
        """Update parameters using entry-time posteriors gamma_init of shape (M, K)."""
        raise NotImplementedError

    @abstractmethod
    def reorder_states(self, order: np.ndarray) -> None:
        """Permute parameters according to new state ordering."""
        raise NotImplementedError
    def penalty(self) -> float:
        """Return total L2 penalty term subtracted in the initial-state M-step."""
        return 0.0
    @property
    @abstractmethod
    def n_parameters(self) -> int:
        raise NotImplementedError


class HomogeneousInitialModel(BaseInitialModel):
    """
    Homogeneous initial state distribution shared across all entities:
        pi_k = P(C_{i, a_i} = k),  sum_k pi_k = 1.
    """

    def __init__(self, n_states: int, min_prob: float = 1e-8) -> None:
        super().__init__(n_states)
        self.min_prob = float(min_prob)
        self.pi_: np.ndarray = np.full(self.n_states, 1.0 / self.n_states, dtype=float)

    def initialize(
        self, dataset: PanelDataset, rng: np.random.Generator
    ) -> None:
        if self.n_states == 1:
            self.pi_ = np.array([1.0], dtype=float)
            return
        raw = rng.uniform(0.7, 1.3, size=self.n_states)
        self.pi_ = raw / np.sum(raw)

    def log_probs(self, seq: PanelSequence) -> np.ndarray:
        return np.log(np.clip(self.pi_, self.min_prob, 1.0))

    def m_step(
        self, dataset: PanelDataset, gamma_init: np.ndarray
    ) -> None:
        if self.n_states == 1:
            self.pi_ = np.array([1.0], dtype=float)
            return
        pi_hat = np.mean(gamma_init, axis=0)
        pi_hat = np.maximum(pi_hat, self.min_prob)
        self.pi_ = pi_hat / np.sum(pi_hat)

    def reorder_states(self, order: np.ndarray) -> None:
        self.pi_ = self.pi_[order].copy()

    @property
    def n_parameters(self) -> int:
        return max(self.n_states - 1, 0)


class CovariateInitialModel(BaseInitialModel):
    """
    Entry-covariate-dependent multinomial logit initial state model:
        log (pi_{i,k} / pi_{i,K-1}) = W_{i, a_i}^T zeta_k,   k = 0, ..., K-2.

    State K-1 serves as the reference category (zeta_{K-1} = 0).
    """

    def __init__(
        self,
        n_states: int,
        l2_reg: float = 1e-4,
        penalize_intercept: bool = False,
        max_iter: int = 200,
    ) -> None:
        super().__init__(n_states)
        self.l2_reg = float(l2_reg)
        self.penalize_intercept = bool(penalize_intercept)
        self.max_iter = int(max_iter)
        self.zeta_: Optional[np.ndarray] = None  # shape (K - 1, p_init)
        self.p_init_: int = 0

    def _get_w(self, seq: PanelSequence) -> np.ndarray:
        if seq.W_init is not None:
            return seq.W_init
        # Fallback to first row of emission covariates X[0]
        return seq.X[0]

    def initialize(
        self, dataset: PanelDataset, rng: np.random.Generator
    ) -> None:
        w0 = self._get_w(dataset[0])
        self.p_init_ = int(w0.shape[0])
        if self.n_states == 1:
            self.zeta_ = np.zeros((0, self.p_init_), dtype=float)
            return
        self.zeta_ = rng.normal(0.0, 0.1, size=(self.n_states - 1, self.p_init_))

    def log_probs(self, seq: PanelSequence) -> np.ndarray:
        if self.n_states == 1:
            return np.array([0.0], dtype=float)
        assert self.zeta_ is not None
        w = self._get_w(seq)
        eta = np.zeros(self.n_states, dtype=float)
        eta[:-1] = np.clip(self.zeta_ @ w, -30.0, 30.0)
        return eta - float(logsumexp(eta))

    def m_step(
        self, dataset: PanelDataset, gamma_init: np.ndarray
    ) -> None:
        if self.n_states == 1:
            return
        assert self.zeta_ is not None

        W = np.vstack([self._get_w(seq) for seq in dataset])  # (M, p_init)
        M, p = W.shape
        K = self.n_states
        row_totals = np.sum(gamma_init, axis=1)  # (M,)

        reg_mask = np.ones(p, dtype=float)
        if not self.penalize_intercept and p > 0:
            reg_mask[0] = 0.0

        def obj_and_grad(params: np.ndarray):
            zeta = params.reshape(K - 1, p)
            eta = np.zeros((M, K), dtype=float)
            eta[:, :-1] = np.clip(W @ zeta.T, -30.0, 30.0)
            lse = logsumexp(eta, axis=1, keepdims=True)
            log_p = eta - lse
            probs = np.exp(log_p)

            nll = -float(np.sum(gamma_init * log_p))
            pen = 0.5 * self.l2_reg * float(np.sum((zeta ** 2) * reg_mask[None, :]))

            # Gradient w.r.t. eta[:, :-1]: w_i * pi_{i,k} - gamma_{i,k}
            diff = row_totals[:, None] * probs[:, :-1] - gamma_init[:, :-1]
            grad = diff.T @ W + self.l2_reg * (zeta * reg_mask[None, :])
            return nll + pen, grad.ravel()

        res = minimize(
            obj_and_grad,
            self.zeta_.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        if np.all(np.isfinite(res.x)):
            self.zeta_ = res.x.reshape(K - 1, p)

    def reorder_states(self, order: np.ndarray) -> None:
        if self.n_states == 1 or self.zeta_ is None:
            return
        full = np.vstack([self.zeta_, np.zeros((1, self.p_init_), dtype=float)])
        perm = full[order]
        self.zeta_ = (perm[:-1] - perm[-1:]).copy()
    def penalty(self) -> float:
        if self.n_states <= 1 or self.zeta_ is None or self.p_init_ == 0:
            return 0.0
        reg_mask = np.ones(self.p_init_, dtype=float)
        if not self.penalize_intercept:
            reg_mask[0] = 0.0
        return 0.5 * self.l2_reg * float(np.sum((self.zeta_ ** 2) * reg_mask[None, :]))
    @property
    def n_parameters(self) -> int:
        return max(self.n_states - 1, 0) * self.p_init_