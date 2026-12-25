"""
Compound Poisson-Gamma Tweedie family (1 < p < 2) with log link and
exact Dunn-Smyth (2005) series log-density evaluation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp

from .base import ExponentialFamily


class TweedieFamily(ExponentialFamily):
    """
    Compound Poisson-Gamma Tweedie distribution for zero-inflated continuous
    non-negative data (e.g., aggregate insurance loss, precipitation, spend).

    Parameters
    ----------
    power : float, default=1.5
        Variance power parameter p in (1, 2), where Var(Y) = phi * mu^p.
    min_dispersion : float, default=1e-4
    max_dispersion : float, default=100.0
    """

    name = "tweedie"
    has_dispersion = True
    eta_clip = (-18.0, 18.0)

    def __init__(
        self,
        power: float = 1.5,
        min_dispersion: float = 1e-4,
        max_dispersion: float = 100.0,
    ) -> None:
        if not (1.0 < power < 2.0):
            raise ValueError("TweedieFamily requires variance power 1 < p < 2.")
        self.power = float(power)
        self.min_dispersion = float(min_dispersion)
        self.max_dispersion = float(max_dispersion)

    def default_dispersion(self) -> float:
        return 1.0

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y < 0):
            raise ValueError("TweedieFamily requires non-negative responses y >= 0.")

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
        return np.maximum(mu ** self.power, 1e-12)

    def _log_series_a(self, y_pos: np.ndarray, phi: float) -> np.ndarray:
        """
        Evaluate log a(y, phi, p) for y > 0 via Dunn & Smyth (2005)
        log-space series summation centered at j_max = y^(2-p) / (phi * (2-p)).
        """
        p = self.power
        gamma_shape = (2.0 - p) / (p - 1.0)
        c_const = (
            -(1.0 / (p - 1.0)) * np.log(phi)
            - np.log(2.0 - p)
            - gamma_shape * np.log(p - 1.0)
        )
        log_y = np.log(y_pos)
        log_z = gamma_shape * log_y + c_const  # per-observation constant inside j*[...]

        j_max_arr = np.maximum(1, np.rint((y_pos ** (2.0 - p)) / (phi * (2.0 - p))).astype(int))
        out = np.empty_like(y_pos, dtype=float)

        for idx in range(y_pos.shape[0]):
            jm = int(j_max_arr[idx])
            lz = float(log_z[idx])

            def log_w(j_arr: np.ndarray) -> np.ndarray:
                return j_arr * lz - gammaln(j_arr + 1.0) - gammaln(j_arr * gamma_shape)

            lw_max = float(log_w(np.array([jm], dtype=float))[0])

            # Expand left and right until terms fall below machine precision (exp(-37))
            step = max(5, int(np.sqrt(jm)) + 2)
            j_low = max(1, jm - step)
            while j_low > 1 and float(log_w(np.array([j_low], dtype=float))[0]) > lw_max - 37.0:
                step *= 2
                j_low = max(1, j_low - step)

            step = max(5, int(np.sqrt(jm)) + 2)
            j_high = jm + step
            while float(log_w(np.array([j_high], dtype=float))[0]) > lw_max - 37.0:
                step *= 2
                j_high = j_high + step
                if j_high - jm > 50_000:
                    break

            js = np.arange(j_low, j_high + 1, dtype=float)
            out[idx] = float(logsumexp(log_w(js))) - log_y[idx]

        return out

    def log_prob(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 1.0,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        p = self.power
        mu = self.mean(eta, offset=offset, trials=trials)

        ll = np.empty_like(y, dtype=float)
        zero_mask = y == 0.0
        pos_mask = ~zero_mask

        if np.any(zero_mask):
            ll[zero_mask] = -(mu[zero_mask] ** (2.0 - p)) / (phi * (2.0 - p))

        if np.any(pos_mask):
            y_pos = y[pos_mask]
            mu_pos = mu[pos_mask]
            theta_part = (
                (y_pos * (mu_pos ** (1.0 - p))) / (1.0 - p)
                - (mu_pos ** (2.0 - p)) / (2.0 - p)
            ) / phi
            ll[pos_mask] = theta_part + self._log_series_a(y_pos, phi)

        return ll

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
            return float(current_dispersion)

        def neg_weighted_ll(log_phi: float) -> float:
            phi = float(np.exp(log_phi))
            ll = self.log_prob(y, eta, dispersion=phi, offset=offset, trials=trials)
            return -float(np.sum(weights * ll))

        res = minimize_scalar(
            neg_weighted_ll,
            bounds=(np.log(self.min_dispersion), np.log(self.max_dispersion)),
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
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> float:
        w = np.ones_like(y) if weights is None else weights
        p = self.power
        mu_safe = np.maximum(mu, 1e-15)
        t1 = np.where(y > 0, (np.maximum(y, 1e-15) ** (2.0 - p)) / ((1.0 - p) * (2.0 - p)), 0.0)
        t2 = -y * (mu_safe ** (1.0 - p)) / (1.0 - p)
        t3 = (mu_safe ** (2.0 - p)) / (2.0 - p)
        unit_dev = 2.0 * (t1 + t2 + t3)
        return float(np.sum(w * np.maximum(unit_dev, 0.0)))