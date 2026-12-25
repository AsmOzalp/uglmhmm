"""
Negative Binomial (NB2) family with log link and state-specific
overdispersion parameter alpha > 0, where Var(Y) = mu + alpha * mu^2.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from .base import ExponentialFamily


class NegativeBinomialFamily(ExponentialFamily):
    name = "negative_binomial"
    has_dispersion = True
    eta_clip = (-20.0, 20.0)

    def __init__(
        self,
        min_alpha: float = 1e-5,
        max_alpha: float = 100.0,
        fixed_alpha: Optional[float] = None,
    ) -> None:
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.fixed_alpha = None if fixed_alpha is None else float(fixed_alpha)
        if self.fixed_alpha is not None:
            self.has_dispersion = False

    def default_dispersion(self) -> float:
        return self.fixed_alpha if self.fixed_alpha is not None else 0.5

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y < 0):
            raise ValueError("NegativeBinomialFamily requires non-negative responses y >= 0.")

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
        alpha = max(float(dispersion), self.min_alpha)
        # Note: in base.fit_weighted, w_star divides by disp; for NB2,
        # Var(Y) = mu + alpha * mu^2 is NOT linear in alpha, so we return
        # (mu + alpha * mu^2) / alpha so that disp * V(mu) == mu + alpha * mu^2.
        return np.maximum((mu + alpha * (mu ** 2)) / alpha, 1e-12)

    def log_prob(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 0.5,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        alpha = float(np.clip(dispersion, self.min_alpha, self.max_alpha))
        r = 1.0 / alpha
        mu = self.mean(eta, offset=offset, trials=trials)
        log_r_plus_mu = np.log(r + mu)
        return (
            gammaln(y + r)
            - gammaln(r)
            - gammaln(y + 1.0)
            + r * (np.log(r) - log_r_plus_mu)
            + y * (np.log(np.maximum(mu, 1e-15)) - log_r_plus_mu)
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
        if self.fixed_alpha is not None:
            return self.fixed_alpha

        mu = self.mean(eta, offset=offset, trials=trials)
        log_mu = np.log(np.maximum(mu, 1e-15))
        gammaln_y1 = gammaln(y + 1.0)

        def neg_weighted_ll(log_alpha: float) -> float:
            alpha = float(np.exp(log_alpha))
            r = 1.0 / alpha
            log_r_mu = np.log(r + mu)
            ll = (
                gammaln(y + r)
                - gammaln(r)
                - gammaln_y1
                + r * (np.log(r) - log_r_mu)
                + y * (log_mu - log_r_mu)
            )
            return -float(np.sum(weights * ll))

        res = minimize_scalar(
            neg_weighted_ll,
            bounds=(np.log(self.min_alpha), np.log(self.max_alpha)),
            method="bounded",
        )
        if res.success and np.isfinite(res.x):
            return float(np.exp(res.x))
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
        alpha = max(float(dispersion), self.min_alpha)
        mu_safe = np.maximum(mu, 1e-15)
        t1 = np.where(y > 0, y * np.log(np.maximum(y, 1e-15) / mu_safe), 0.0)
        t2 = (y + 1.0 / alpha) * np.log((1.0 + alpha * y) / (1.0 + alpha * mu_safe))
        unit_dev = 2.0 * (t1 - t2)
        return float(np.sum(w * np.maximum(unit_dev, 0.0)))