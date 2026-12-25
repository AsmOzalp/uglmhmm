"""
Inverse Gaussian exponential family with log link and closed-form MLE
dispersion phi > 0, where Var(Y) = phi * mu^3.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import ExponentialFamily


class InverseGaussianFamily(ExponentialFamily):
    name = "inverse_gaussian"
    has_dispersion = True
    eta_clip = (-20.0, 20.0)

    def __init__(self, min_dispersion: float = 1e-6) -> None:
        self.min_dispersion = float(min_dispersion)

    def default_dispersion(self) -> float:
        return 0.5

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y <= 0):
            raise ValueError("InverseGaussianFamily requires strictly positive responses y > 0.")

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
        dispersion: float = 0.5,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return np.maximum(mu ** 3, 1e-12)

    def log_prob(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 0.5,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        phi = max(float(dispersion), self.min_dispersion)
        mu = self.mean(eta, offset=offset, trials=trials)
        return -0.5 * np.log(2.0 * np.pi * phi * (y ** 3)) - ((y - mu) ** 2) / (
            2.0 * phi * (mu ** 2) * y
        )

    def update_dispersion(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        weights: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
        current_dispersion: float = 0.5,
    ) -> float:
        w_sum = float(np.sum(weights))
        if w_sum < 1e-12:
            return max(float(current_dispersion), self.min_dispersion)
        mu = self.mean(eta, offset=offset, trials=trials)
        phi_hat = float(np.sum(weights * ((y - mu) ** 2) / ((mu ** 2) * y))) / w_sum
        return max(phi_hat, self.min_dispersion)

    def deviance(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: Optional[np.ndarray] = None,
        dispersion: float = 0.5,
        trials: Optional[np.ndarray] = None,
    ) -> float:
        w = np.ones_like(y) if weights is None else weights
        mu_safe = np.maximum(mu, 1e-15)
        unit_dev = ((y - mu_safe) ** 2) / ((mu_safe ** 2) * y)
        return float(np.sum(w * np.maximum(unit_dev, 0.0)))