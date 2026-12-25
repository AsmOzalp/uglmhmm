"""Poisson exponential family with log link and exposure offset support."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import gammaln

from .base import ExponentialFamily


class PoissonFamily(ExponentialFamily):
    name = "poisson"
    has_dispersion = False
    eta_clip = (-20.0, 20.0)

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y < 0):
            raise ValueError("PoissonFamily requires non-negative responses y >= 0.")

    def mean(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        total = eta if offset is None else eta + offset
        return np.exp(self._clip_eta(total))

    def dmu_deta(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return self.mean(eta, offset=offset, trials=trials)

    def variance_function(
        self,
        mu: np.ndarray,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return np.maximum(mu, 1e-12)

    def log_prob(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 1.0,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        mu = np.exp(total)
        return y * total - mu - gammaln(y + 1.0)

    def deviance(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: Optional[np.ndarray] = None,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> float:
        w = np.ones_like(y) if weights is None else weights
        mu_safe = np.maximum(mu, 1e-15)
        term = np.where(y > 0, y * np.log(np.maximum(y, 1e-15) / mu_safe), 0.0)
        unit_dev = 2.0 * (term - (y - mu_safe))
        return float(np.sum(w * np.maximum(unit_dev, 0.0)))