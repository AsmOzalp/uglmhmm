"""Binomial / Bernoulli exponential family with logit link."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import expit, gammaln

from .base import ExponentialFamily


class BinomialFamily(ExponentialFamily):
    name = "binomial"
    has_dispersion = False
    eta_clip = (-30.0, 30.0)

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        n = np.ones_like(y) if trials is None else trials
        if np.any(y < 0) or np.any(y > n + 1e-9):
            raise ValueError("BinomialFamily requires 0 <= y <= trials.")

    def mean(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        n = 1.0 if trials is None else trials
        return n * expit(total)

    def dmu_deta(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        p = expit(total)
        n = 1.0 if trials is None else trials
        return n * p * (1.0 - p)

    def variance_function(
        self,
        mu: np.ndarray,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n = np.ones_like(mu) if trials is None else trials
        p = np.clip(mu / n, 1e-12, 1.0 - 1e-12)
        return n * p * (1.0 - p)

    def log_prob(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 1.0,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        n = np.ones_like(y) if trials is None else trials
        # Stable log(p) and log(1 - p) via logaddexp
        log_p = -np.logaddexp(0.0, -total)
        log_1mp = -np.logaddexp(0.0, total)
        log_comb = gammaln(n + 1.0) - gammaln(y + 1.0) - gammaln(n - y + 1.0)
        return log_comb + y * log_p + (n - y) * log_1mp

    def deviance(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: Optional[np.ndarray] = None,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> float:
        w = np.ones_like(y) if weights is None else weights
        n = np.ones_like(y) if trials is None else trials
        mu_safe = np.clip(mu, 1e-15, n - 1e-15)
        t1 = np.where(y > 0, y * np.log(np.maximum(y, 1e-15) / mu_safe), 0.0)
        t2 = np.where(
            n - y > 0,
            (n - y) * np.log(np.maximum(n - y, 1e-15) / np.maximum(n - mu_safe, 1e-15)),
            0.0,
        )
        return float(np.sum(w * np.maximum(2.0 * (t1 + t2), 0.0)))