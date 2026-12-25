"""Gaussian exponential family with identity link and state-specific variance."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import ExponentialFamily


class GaussianFamily(ExponentialFamily):
    name = "gaussian"
    has_dispersion = True
    eta_clip = (-1e6, 1e6)

    def __init__(self, min_variance: float = 1e-6) -> None:
        self.min_variance = float(min_variance)

    def default_dispersion(self) -> float:
        return 1.0

    def mean(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return eta if offset is None else eta + offset

    def dmu_deta(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return np.ones_like(eta, dtype=float)

    def variance_function(
        self,
        mu: np.ndarray,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return np.ones_like(mu, dtype=float)

    def log_prob(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 1.0,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        sigma2 = max(float(dispersion), self.min_variance)
        mu = self.mean(eta, offset=offset, trials=trials)
        return -0.5 * (np.log(2.0 * np.pi * sigma2) + ((y - mu) ** 2) / sigma2)

    def update_dispersion(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        weights: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
        current_dispersion: float = 1.0,
    ) -> float:
        w_sum = float(np.sum(weights))
        if w_sum < 1e-12:
            return max(float(current_dispersion), self.min_variance)
        mu = self.mean(eta, offset=offset, trials=trials)
        sigma2 = float(np.sum(weights * ((y - mu) ** 2))) / w_sum
        return max(sigma2, self.min_variance)

    def deviance(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: Optional[np.ndarray] = None,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> float:
        w = np.ones_like(y) if weights is None else weights
        return float(np.sum(w * ((y - mu) ** 2)))