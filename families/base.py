"""
Abstract Exponential Family interface and generic posterior-weighted IRLS
solver for U-GLM-HMM emission M-steps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np


class ExponentialFamily(ABC):
    """
    Base class for univariate exponential-family emission distributions
    with dispersion parameter phi and optional prior weights / offsets.
    """

    name: str = "base"
    has_dispersion: bool = False
    supports_offset: bool = True
    eta_clip: Tuple[float, float] = (-20.0, 20.0)

    def _clip_eta(self, eta: np.ndarray) -> np.ndarray:
        return np.clip(eta, self.eta_clip[0], self.eta_clip[1])

    def default_dispersion(self) -> float:
        return 1.0

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        """Validate response domain for the family."""
        if np.any(~np.isfinite(y)):
            raise ValueError(f"{self.name}: response y contains NaN or Inf.")

    @abstractmethod
    def log_prob(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 1.0,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return elementwise log probability mass or density."""
        raise NotImplementedError

    @abstractmethod
    def mean(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return conditional expectation mu = g^{-1}(eta + offset)."""
        raise NotImplementedError

    @abstractmethod
    def dmu_deta(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return derivative d(mu)/d(eta)."""
        raise NotImplementedError

    @abstractmethod
    def variance_function(
        self,
        mu: np.ndarray,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return GLM variance function V(mu) (excluding global dispersion phi)."""
        raise NotImplementedError

    @abstractmethod
    def deviance(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: Optional[np.ndarray] = None,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> float:
        """Return weighted total unit deviance for model evaluation."""
        raise NotImplementedError

    def variance(
        self,
        mu: np.ndarray,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return conditional variance Var(Y | C=k, X)."""
        return dispersion * self.variance_function(mu, dispersion=dispersion, trials=trials)

    def update_dispersion(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        weights: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
        current_dispersion: float = 1.0,
    ) -> float:
        """Estimate state-specific dispersion parameter phi_k via weighted MLE."""
        return current_dispersion

    def fit_weighted(
        self,
        y: np.ndarray,
        X: np.ndarray,
        weights: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
        initial_beta: Optional[np.ndarray] = None,
        dispersion: float = 1.0,
        l2_reg: float = 1e-6,
        penalize_intercept: bool = False,
        max_iter: int = 50,
        tol: float = 1e-7,
    ) -> Tuple[np.ndarray, float]:
        """
        Maximize posterior-weighted penalized GLM log-likelihood using
        damped Iteratively Reweighted Least Squares (Fisher scoring)
        with backtracking line search.

        Parameters
        ----------
        y : ndarray of shape (N,)
        X : ndarray of shape (N, p)
        weights : ndarray of shape (N,)
            Effective weights (gamma_{i,t,k} * prior_weights_{i,t}).
        offset : ndarray of shape (N,), optional
        trials : ndarray of shape (N,), optional
        initial_beta : ndarray of shape (p,), optional
        dispersion : float
        l2_reg : float
            Small L2 penalty for numerical stability when state mass is small.
        penalize_intercept : bool
            Whether to include column 0 in L2 regularization.

        Returns
        -------
        beta : ndarray of shape (p,)
        new_dispersion : float
        """
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        w = np.asarray(weights, dtype=float)
        N, p = X.shape

        if offset is None:
            offset = np.zeros(N, dtype=float)
        if trials is None:
            trials = np.ones(N, dtype=float)

        w_sum = float(np.sum(w))
        if w_sum < 1e-12:
            beta_out = (
                np.zeros(p, dtype=float)
                if initial_beta is None
                else np.asarray(initial_beta, dtype=float).copy()
            )
            return beta_out, dispersion

        beta = (
            np.zeros(p, dtype=float)
            if initial_beta is None
            else np.asarray(initial_beta, dtype=float).copy()
        )

        # Diagonal L2 penalty matrix (skip intercept column 0 by default)
        reg_diag = np.full(p, l2_reg, dtype=float)
        if not penalize_intercept and p > 0:
            reg_diag[0] = 0.0
        reg_mat = np.diag(reg_diag)

        def penalized_obj(b: np.ndarray, disp: float) -> float:
            eta_lin = X @ b
            ll = self.log_prob(y, eta_lin, dispersion=disp, offset=offset, trials=trials)
            pen = 0.5 * float(np.sum(reg_diag * (b ** 2)))
            return float(np.sum(w * ll)) - pen

        disp = float(dispersion)
        obj_curr = penalized_obj(beta, disp)

        for _ in range(max_iter):
            eta_lin = X @ beta
            eta_tot = self._clip_eta(eta_lin + offset)
            mu = self.mean(eta_lin, offset=offset, trials=trials)
            dmu = np.maximum(self.dmu_deta(eta_lin, offset=offset, trials=trials), 1e-12)
            v_mu = np.maximum(
                self.variance_function(mu, dispersion=disp, trials=trials), 1e-12
            )

            # Working weights W* and working response adjusted for offset
            # Note: scale factor 1/disp cancels in unpenalized IRLS; include it
            # so L2 penalty scales consistently with log-likelihood.
            w_star = w * (dmu ** 2) / (v_mu * max(disp, 1e-12))
            z_minus_offset = (eta_tot - offset) + (y - mu) / dmu

            # Weighted normal equations: (X^T W* X + Lambda) beta_cand = X^T W* (z - offset)
            XtW = X.T * w_star[None, :]
            hess = XtW @ X + reg_mat
            rhs = XtW @ z_minus_offset

            try:
                beta_cand = np.linalg.solve(hess, rhs)
            except np.linalg.LinAlgError:
                beta_cand, *_ = np.linalg.lstsq(hess, rhs, rcond=None)

            direction = beta_cand - beta
            if not np.all(np.isfinite(direction)):
                break

            # Backtracking line search for guaranteed monotonic ascent
            step = 1.0
            accepted = False
            for _ls in range(15):
                beta_try = beta + step * direction
                obj_try = penalized_obj(beta_try, disp)
                if np.isfinite(obj_try) and obj_try >= obj_curr - 1e-10:
                    beta = beta_try
                    accepted = True
                    break
                step *= 0.5

            if not accepted:
                break

            rel_change = float(np.linalg.norm(step * direction)) / (
                float(np.linalg.norm(beta)) + 1e-8
            )
            obj_diff = abs(obj_try - obj_curr)
            obj_curr = obj_try

            if rel_change < tol or obj_diff < tol * (abs(obj_curr) + 1.0):
                break

        if self.has_dispersion:
            disp = self.update_dispersion(
                y=y,
                eta=X @ beta,
                weights=w,
                offset=offset,
                trials=trials,
                current_dispersion=disp,
            )

        return beta, disp