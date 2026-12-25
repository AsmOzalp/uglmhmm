"""
Shared-parameter informative exit / dropout logistic submodel for U-GLM-HMM.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .data import PanelDataset, PanelSequence

_DROPOUT_COV_ATTRS = (
    "X_dropout",
    "X_drop",
    "dropout_cov",
    "dropout_covariates",
    "dropout_X",
    "U_dropout",
    "Z_dropout",
    "W_dropout",
    "X_exit",
    "exit_cov",
    "U",
)


class InformativeDropoutModel:
    """
    State-dependent logistic exit hazard model:
        h_{i,t,k} = P(D_{i,t} = 1 | C_{i,t} = k, u_{i,t}) = expit(u_{i,t}^T omega_k)
    with L2 slope stabilization and exact past-survival log-probabilities
    for leak-free causal filtering.
    """

    def __init__(
        self,
        n_states: int,
        l2_reg: float = 1e-4,
        penalize_intercept: bool = False,
        max_iter: int = 200,
    ) -> None:
        self.n_states = int(n_states)
        self.l2_reg = float(l2_reg)
        self.penalize_intercept = bool(penalize_intercept)
        self.max_iter = int(max_iter)

        self.p_drop_: int = 0
        self.feature_names_: List[str] = []
        self.omegas_: Optional[np.ndarray] = None  # shape (K, p_drop_)
        self._prepends_intercept_: bool = False
        self._cov_attr_: Optional[str] = None

    def _get_raw_cov(self, seq: PanelSequence) -> Optional[np.ndarray]:
        if self._cov_attr_ is not None:
            return getattr(seq, self._cov_attr_, None)
        for attr in _DROPOUT_COV_ATTRS:
            if hasattr(seq, attr):
                val = getattr(seq, attr)
                if val is not None:
                    self._cov_attr_ = attr
                    return val
        return None

    def _get_design(self, seq: PanelSequence) -> np.ndarray:
        """Return (T_i, p_drop) exit covariate matrix with intercept in column 0."""
        T_i = seq.length
        raw_U = self._get_raw_cov(seq)
        if raw_U is None:
            return np.ones((T_i, 1), dtype=float)
        U = np.asarray(raw_U, dtype=float)
        if U.ndim == 1:
            U = U[:, None]
        if self._prepends_intercept_:
            return np.column_stack([np.ones(T_i, dtype=float), U])
        return U

    def initialize(self, dataset: PanelDataset, rng: np.random.Generator) -> None:
        sample_seq = dataset[0]
        self._cov_attr_ = None
        raw_U = self._get_raw_cov(sample_seq)

        feat_names_ds = getattr(dataset, "feature_names_dropout", None)
        if raw_U is None and feat_names_ds:
            raise AttributeError(
                "Could not locate dropout covariate matrix on PanelSequence. "
                f"Available attributes: {list(vars(sample_seq).keys())}"
            )

        if raw_U is None:
            self._prepends_intercept_ = False
            self.p_drop_ = 1
            self.feature_names_ = ["intercept"]
        else:
            U0 = np.asarray(raw_U, dtype=float)
            if U0.ndim == 1:
                U0 = U0[:, None]
            has_const = U0.shape[1] > 0 and bool(np.allclose(U0[:, 0], 1.0))
            self._prepends_intercept_ = not has_const
            self.p_drop_ = U0.shape[1] + (1 if self._prepends_intercept_ else 0)

            raw_names = (
                list(feat_names_ds)
                if feat_names_ds is not None
                else [f"u_{j}" for j in range(U0.shape[1])]
            )
            if self._prepends_intercept_:
                self.feature_names_ = ["intercept"] + raw_names
            else:
                self.feature_names_ = raw_names
            if len(self.feature_names_) != self.p_drop_:
                self.feature_names_ = ["intercept"] + [f"u_{j}" for j in range(1, self.p_drop_)]

        d_list = [s.dropout for s in dataset if s.dropout is not None]
        if d_list:
            rate = float(np.clip(np.mean(np.concatenate(d_list)), 1e-3, 1.0 - 1e-3))
        else:
            rate = 0.1
        base_logit = float(np.log(rate / (1.0 - rate)))

        self.omegas_ = np.zeros((self.n_states, self.p_drop_), dtype=float)
        if self.n_states == 1:
            self.omegas_[0, 0] = base_logit
        else:
            shifts = np.linspace(-0.5, 0.5, self.n_states)
            self.omegas_[:, 0] = base_logit + shifts + rng.normal(0.0, 0.05, size=self.n_states)
            if self.p_drop_ > 1:
                self.omegas_[:, 1:] = rng.normal(0.0, 0.05, size=(self.n_states, self.p_drop_ - 1))

    def log_prob_matrix(self, seq: PanelSequence) -> np.ndarray:
        """Return (T_i, K) matrix of log P(D_{i,t} | C_{i,t} = k, u_{i,t})."""
        if self.omegas_ is None or seq.dropout is None:
            return np.zeros((seq.length, self.n_states), dtype=float)
        U = self._get_design(seq)
        d = np.asarray(seq.dropout, dtype=float)
        out = np.empty((seq.length, self.n_states), dtype=float)
        for k in range(self.n_states):
            eta = np.clip(U @ self.omegas_[k], -30.0, 30.0)
            out[:, k] = d * eta - np.logaddexp(0.0, eta)
        return out

    def log_survival_matrix(self, seq: PanelSequence) -> np.ndarray:
        """
        Return (T_i, K) matrix of log P(D_{i,t} = 0 | C_{i,t} = k, u_{i,t})
        for leak-free causal filtering of past survival (D_{i,s} = 0, s < t).
        """
        if self.omegas_ is None:
            return np.zeros((seq.length, self.n_states), dtype=float)
        U = self._get_design(seq)
        out = np.empty((seq.length, self.n_states), dtype=float)
        for k in range(self.n_states):
            eta = np.clip(U @ self.omegas_[k], -30.0, 30.0)
            out[:, k] = -np.logaddexp(0.0, eta)
        return out

    def m_step(self, dataset: PanelDataset, gamma_stacked: np.ndarray) -> None:
        """Update state-specific logistic exit parameters via L2-penalized weighted MLE."""
        if self.omegas_ is None:
            return

        U_chunks: List[np.ndarray] = []
        d_chunks: List[np.ndarray] = []
        g_chunks: List[np.ndarray] = []
        idx = 0
        for seq in dataset:
            T_i = seq.length
            g_i = gamma_stacked[idx : idx + T_i]
            idx += T_i
            if seq.dropout is not None:
                U_chunks.append(self._get_design(seq))
                d_chunks.append(np.asarray(seq.dropout, dtype=float))
                g_chunks.append(g_i)

        if not U_chunks:
            return

        U_all = np.vstack(U_chunks)
        d_all = np.concatenate(d_chunks)
        g_all = np.vstack(g_chunks)

        reg_mask = np.ones(self.p_drop_, dtype=float)
        if not self.penalize_intercept and self.p_drop_ > 0:
            reg_mask[0] = 0.0

        for k in range(self.n_states):
            wk = g_all[:, k]
            if float(np.sum(wk)) < 1e-12:
                continue

            init_w = self.omegas_[k].copy()

            def obj_and_grad(w_vec: np.ndarray):
                eta = np.clip(U_all @ w_vec, -30.0, 30.0)
                nll = -float(np.sum(wk * (d_all * eta - np.logaddexp(0.0, eta))))
                pen = 0.5 * self.l2_reg * float(np.sum((w_vec ** 2) * reg_mask))
                p_hat = 1.0 / (1.0 + np.exp(-eta))
                grad = U_all.T @ (wk * (p_hat - d_all)) + self.l2_reg * (w_vec * reg_mask)
                return nll + pen, grad

            res = minimize(
                obj_and_grad,
                init_w,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": self.max_iter},
            )
            if np.all(np.isfinite(res.x)):
                self.omegas_[k] = res.x.copy()

    def reorder_states(self, order: np.ndarray) -> None:
        if self.omegas_ is not None:
            self.omegas_ = self.omegas_[order].copy()

    def summary_table(self) -> pd.DataFrame:
        if self.omegas_ is None:
            return pd.DataFrame()
        return pd.DataFrame(
            self.omegas_.T,
            index=self.feature_names_,
            columns=[f"state_{k}" for k in range(self.n_states)],
        )

    def penalty(self) -> float:
        if self.omegas_ is None or self.p_drop_ == 0:
            return 0.0
        reg_mask = np.ones(self.p_drop_, dtype=float)
        if not self.penalize_intercept:
            reg_mask[0] = 0.0
        return 0.5 * self.l2_reg * float(np.sum((self.omegas_ ** 2) * reg_mask[None, :]))

    @property
    def n_parameters(self) -> int:
        return self.n_states * self.p_drop_