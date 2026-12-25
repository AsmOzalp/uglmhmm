"""Abstract base class for HMM state transition models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from ..data import PanelDataset, PanelSequence


class BaseTransitionModel(ABC):
    """Base interface for homogeneous, heterogeneous, and autoregressive transitions."""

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
    def log_transition_matrices(self, seq: PanelSequence) -> np.ndarray:
        """
        Return log transition matrices of shape (max(T_i - 1, 0), K, K)
        where entry [t, l, k] = log P(C_{t+1} = k | C_t = l, Z_{i, t+1}).
        """
        raise NotImplementedError

    @abstractmethod
    def m_step(
        self, dataset: PanelDataset, xi_list: List[np.ndarray]
    ) -> None:
        """Update transition parameters from per-sequence posteriors xi_list."""
        raise NotImplementedError

    @abstractmethod
    def reorder_states(
        self,
        order: np.ndarray,
        dataset: Optional[PanelDataset] = None,
        xi_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        """Permute transition parameters to match a new state ordering."""
        raise NotImplementedError

    @abstractmethod
    def expected_durations(self, z: Optional[np.ndarray] = None) -> np.ndarray:
        """Return expected sojourn time 1 / (1 - q_{kk}) for each state."""
        raise NotImplementedError
    def penalty(self) -> float:
        """Return total L2 penalty term subtracted in the transition M-step."""
        return 0.0    
    @property
    @abstractmethod
    def n_parameters(self) -> int:
        raise NotImplementedError