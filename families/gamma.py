"""
Gamma exponential family with log link and state-specific dispersion phi = 1/shape,
where Var(Y) = phi * mu^2.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from .base import ExponentialFamily


class GammaFamily(ExponentialFamily):
    name = "gamma"
    has_dispersion = True
    eta_clip = (-20.0, 20.0)

    def __init__(self, min_dispersion: float = 1e-4, max_dispersion: float = 100.0) -> None:
        self.min_dispersion = float(min_dispersion)
        self.max_dispersion = float(max_dispersion)

    def default_dispersion(self) -> float:
        return 0.5

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y <= 0):
            raise ValueError("GammaFamily requires strictly positive responses y > 0.")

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
        return np.maximum(mu ** 2, 1e-12)

    def log_prob(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 0.5,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        nu = 1.0 / phi
        total = self._clip_eta(eta if offset is None else eta + offset)
        mu = np.exp(total)
        return (
            nu * np.log(nu)
            - gammaln(nu)
            + (nu - 1.0) * np.log(y)
            - nu * total
            - nu * (y / mu)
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
            return float(current_dispersion)

        total = self._clip_eta(eta if offset is None else eta + offset)
        mu = np.exp(total)
        # Sufficient statistic: average deviance / 2 = E[(y/mu - 1) - log(y/mu)]
        s_bar = float(np.sum(weights * ((y / mu) - np.log(y) + total))) / w_sum

        def neg_profile_ll(log_nu: float) -> float:
            nu = float(np.exp(log_nu))
            return -(nu * np.log(nu) - gammaln(nu) - nu * s_bar)

        res = minimize_scalar(
            neg_profile_ll,
            bounds=(np.log(1.0 / self.max_dispersion), np.log(1.0 / self.min_dispersion)),
            method="bounded",
        )
        if res.success and np.isfinite(res.x):
            nu_hat = float(np.exp(res.x))
            return float(1.0 / nu_hat)
        return float(current_dispersion)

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
        unit_dev = 2.0 * (-np.log(y / mu_safe) + (y - mu_safe) / mu_safe)
        return float(np.sum(w * np.maximum(unit_dev, 0.0)))