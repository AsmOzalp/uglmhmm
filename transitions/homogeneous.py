"""Homogeneous time-invariant Markov transition model with closed-form M-step."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..data import PanelDataset, PanelSequence
from .base import BaseTransitionModel


class HomogeneousTransitionModel(BaseTransitionModel):
    """
    Homogeneous transition matrix Q with entries q_{l,k} = P(C_{i,t}=k | C_{i,t-1}=l).

    Parameters
    ----------
    n_states : int
        Number of hidden states K.
    min_prob : float, default=1e-8
        Numerical floor for transition probabilities to prevent log(0).
    discrete_gap_power : bool, default=False
        If True and integer observation gaps delta_t > 1 are present,
        computes Q^{delta_t} (Option B for multi-step discrete gaps).
        Note: closed-form M-step is exact when delta_t == 1.
    """

    def __init__(
        self,
        n_states: int,
        min_prob: float = 1e-8,
        discrete_gap_power: bool = False,
    ) -> None:
        super().__init__(n_states)
        self.min_prob = float(min_prob)
        self.discrete_gap_power = bool(discrete_gap_power)
        self.Q_: np.ndarray = np.eye(self.n_states, dtype=float)

    def initialize(
        self, dataset: PanelDataset, rng: np.random.Generator
    ) -> None:
        K = self.n_states
        if K == 1:
            self.Q_ = np.ones((1, 1), dtype=float)
            return
        # Sticky initialization favoring persistence along the diagonal
        Q = rng.uniform(0.05, 0.25, size=(K, K))
        np.fill_diagonal(Q, rng.uniform(0.6, 0.9, size=K))
        self.Q_ = Q / Q.sum(axis=1, keepdims=True)

    def log_transition_matrices(self, seq: PanelSequence) -> np.ndarray:
        T_i = seq.length
        K = self.n_states
        if T_i <= 1:
            return np.zeros((0, K, K), dtype=float)
        if K == 1:
            return np.zeros((T_i - 1, 1, 1), dtype=float)

        Q_safe = np.clip(self.Q_, self.min_prob, 1.0)
        Q_safe = Q_safe / Q_safe.sum(axis=1, keepdims=True)

        if not self.discrete_gap_power or np.allclose(seq.delta_t, 1.0):
            log_Q = np.log(Q_safe)
            return np.broadcast_to(log_Q[None, :, :], (T_i - 1, K, K)).copy()

        # Multi-step discrete gaps Q^{delta_t}
        out = np.empty((T_i - 1, K, K), dtype=float)
        for t, dt in enumerate(seq.delta_t):
            steps = max(1, int(round(float(dt))))
            Q_step = np.linalg.matrix_power(Q_safe, steps)
            Q_step = np.clip(Q_step, self.min_prob, 1.0)
            Q_step /= Q_step.sum(axis=1, keepdims=True)
            out[t] = np.log(Q_step)
        return out

    def m_step(
        self, dataset: PanelDataset, xi_list: List[np.ndarray]
    ) -> None:
        K = self.n_states
        if K == 1:
            self.Q_ = np.ones((1, 1), dtype=float)
            return

        counts = np.zeros((K, K), dtype=float)
        for xi in xi_list:
            if xi.shape[0] > 0:
                counts += np.sum(xi, axis=0)

        row_sums = counts.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 1e-12):
            # Keep previous row where no transitions were observed
            Q_new = self.Q_.copy()
            valid = (row_sums[:, 0] > 1e-12)
            Q_new[valid] = counts[valid] / row_sums[valid]
        else:
            Q_new = counts / row_sums

        Q_new = np.maximum(Q_new, self.min_prob)
        self.Q_ = Q_new / Q_new.sum(axis=1, keepdims=True)

    def reorder_states(
        self,
        order: np.ndarray,
        dataset: Optional[PanelDataset] = None,
        xi_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        self.Q_ = self.Q_[np.ix_(order, order)].copy()

    def expected_durations(self, z: Optional[np.ndarray] = None) -> np.ndarray:
        if self.n_states == 1:
            return np.array([np.inf], dtype=float)
        diag = np.clip(np.diag(self.Q_), 0.0, 1.0 - 1e-12)
        return 1.0 / (1.0 - diag)

    @property
    def n_parameters(self) -> int:
        return self.n_states * max(self.n_states - 1, 0)