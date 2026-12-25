"""
Covariate-dependent (heterogeneous) multinomial logit transition models
supporting three parameterizations:
  - "diagonal_reference": permutation-invariant stay-vs-switch parsimonious logit
        eta_{i,t,l,l} = 0,  eta_{i,t,l,k} = a_{l,k} + Z_{i,t}^T delta_l  (k != l)
  - "source_shared": fixed-reference-K parsimonious logit (legacy Basic)
        eta_{i,t,l,K-1} = 0, eta_{i,t,l,k} = a_{l,k} + Z_{i,t}^T delta_l (k < K-1)
  - "source_target": fully flexible source-target logit (Extended)
        eta_{i,t,l,K-1} = 0, eta_{i,t,l,k} = a_{l,k} + Z_{i,t}^T delta_{l,k}
plus optional log(Delta_{i,t}) gap terms.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..data import PanelDataset, PanelSequence
from .base import BaseTransitionModel

VALID_PARAMETERIZATIONS = ("diagonal_reference", "source_shared", "source_target")


class HeterogeneousTransitionModel(BaseTransitionModel):
    """
    Multinomial logit transition model with L2 slope stabilization.

    Parameters
    ----------
    n_states : int
        Number of latent states K.
    parameterization : {"diagonal_reference", "source_shared", "source_target"},
                       default="diagonal_reference"
        - "diagonal_reference" (Permutation-Invariant Basic):
              eta_{i,t,l,l} = 0;  eta_{i,t,l,k} = a_{l,k} + Z_{i,t}^T delta_l for k != l.
          Invariant to any state-label permutation for all K >= 2; exp(delta_{l,j})
          is the exact regime-switching (leave vs. stay) odds ratio from state l.
        - "source_shared" (Fixed-Reference Basic):
              eta_{i,t,l,K-1} = 0; eta_{i,t,l,k} = a_{l,k} + Z_{i,t}^T delta_l for k < K-1.
        - "source_target" (Extended):
              eta_{i,t,l,K-1} = 0; eta_{i,t,l,k} = a_{l,k} + Z_{i,t}^T delta_{l,k}.
    include_log_delta_t : bool, default=False
        Append log(delta_t) to transition covariates for irregular observation intervals.
    l2_reg : float, default=1e-3
        L2 regularization penalty on non-intercept transition slopes.
    max_iter : int, default=200
        Maximum L-BFGS-B iterations per source state in the M-step.
    """

    def __init__(
        self,
        n_states: int,
        parameterization: str = "diagonal_reference",
        include_log_delta_t: bool = False,
        l2_reg: float = 1e-3,
        max_iter: int = 200,
    ) -> None:
        super().__init__(n_states)
        if parameterization not in VALID_PARAMETERIZATIONS:
            raise ValueError(
                f"parameterization must be one of {VALID_PARAMETERIZATIONS}, got '{parameterization}'."
            )
        self.parameterization = parameterization
        self.include_log_delta_t = bool(include_log_delta_t)
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)

        self.p_z_: int = 0
        self.feature_names_: List[str] = []
        # Intercepts a_{l, :}: shape (K, K-1)
        #   diagonal_reference: columns correspond to off-diagonal targets k != l (ascending)
        #   source_shared / source_target: columns correspond to targets k = 0..K-2
        self.intercepts_: Optional[np.ndarray] = None
        # Slopes:
        #   diagonal_reference / source_shared: shape (K, p_z)
        #   source_target: shape (K, K-1, p_z)
        self.slopes_: Optional[np.ndarray] = None

    def _off_diag(self, l: int) -> List[int]:
        return [k for k in range(self.n_states) if k != l]

    def _build_transition_covariates(self, seq: PanelSequence) -> np.ndarray:
        """
        Build transition design matrix Z_i of shape (T_i - 1, p_z)
        aligned with transitions t-1 -> t (i.e., rows 1 .. T_i - 1).
        """
        T_i = seq.length
        if T_i <= 1:
            return np.empty((0, self.p_z_), dtype=float)

        parts: List[np.ndarray] = []
        if seq.X_trans is not None:
            parts.append(seq.X_trans[1:])
        elif seq.X.shape[1] > 1:
            parts.append(seq.X[1:, 1:])

        if self.include_log_delta_t:
            parts.append(np.log(np.maximum(seq.delta_t, 1e-12))[:, None])

        if not parts:
            return np.empty((T_i - 1, 0), dtype=float)
        return np.hstack(parts)

    def _resolve_feature_names(self, dataset: PanelDataset) -> List[str]:
        names: List[str] = []
        if dataset.feature_names_trans is not None:
            names.extend(dataset.feature_names_trans)
        elif dataset[0].X_trans is not None:
            names.extend([f"z_{j}" for j in range(dataset[0].X_trans.shape[1])])
        elif dataset[0].X.shape[1] > 1:
            names.extend(dataset.feature_names_emit[1:])
        if self.include_log_delta_t:
            names.append("log_delta_t")
        return names

    def _infer_p_z(self, dataset: PanelDataset) -> int:
        for seq in dataset:
            if seq.length > 1:
                return int(self._build_transition_covariates(seq).shape[1])
        return len(self._resolve_feature_names(dataset))

    def initialize(
        self, dataset: PanelDataset, rng: np.random.Generator
    ) -> None:
        self.p_z_ = self._infer_p_z(dataset)
        self.feature_names_ = self._resolve_feature_names(dataset)
        if len(self.feature_names_) != self.p_z_:
            self.feature_names_ = [f"z_{j}" for j in range(self.p_z_)]

        K = self.n_states
        if K == 1:
            self.intercepts_ = np.zeros((1, 0), dtype=float)
            self.slopes_ = np.zeros((1, 0), dtype=float)
            return

        if self.parameterization == "diagonal_reference":
            # Negative off-diagonal intercepts imply sticky diagonal persistence
            self.intercepts_ = -1.2 + rng.normal(0.0, 0.2, size=(K, K - 1))
            self.slopes_ = rng.normal(0.0, 0.05, size=(K, self.p_z_))
            return

        # Sticky baseline intercepts for fixed-reference K-1 parameterizations
        self.intercepts_ = rng.normal(0.0, 0.2, size=(K, K - 1))
        for l in range(K - 1):
            self.intercepts_[l, l] += 1.2
        self.intercepts_[K - 1, :] -= 1.2

        if self.parameterization == "source_shared":
            self.slopes_ = rng.normal(0.0, 0.05, size=(K, self.p_z_))
        else:
            self.slopes_ = rng.normal(0.0, 0.05, size=(K, K - 1, self.p_z_))

    def _log_trans_from_Z(self, Z: np.ndarray) -> np.ndarray:
        """Compute log transition array of shape (N, K, K) from covariate matrix Z (N, p_z)."""
        N = Z.shape[0]
        K = self.n_states
        if N == 0:
            return np.zeros((0, K, K), dtype=float)
        if K == 1:
            return np.zeros((N, 1, 1), dtype=float)

        assert self.intercepts_ is not None and self.slopes_ is not None
        eta = np.zeros((N, K, K), dtype=float)

        if self.parameterization == "diagonal_reference":
            lin = Z @ self.slopes_.T if self.p_z_ > 0 else np.zeros((N, K), dtype=float)
            for l in range(K):
                off = self._off_diag(l)
                eta[:, l, off] = self.intercepts_[l][None, :] + lin[:, l : l + 1]
        elif self.parameterization == "source_shared":
            lin = Z @ self.slopes_.T if self.p_z_ > 0 else np.zeros((N, K), dtype=float)
            eta[:, :, :-1] = self.intercepts_[None, :, :] + lin[:, :, None]
        else:
            if self.p_z_ > 0:
                lin = np.einsum("np,lkp->nlk", Z, self.slopes_)
            else:
                lin = np.zeros((N, K, K - 1), dtype=float)
            eta[:, :, :-1] = self.intercepts_[None, :, :] + lin

        eta = np.clip(eta, -30.0, 30.0)
        return eta - logsumexp(eta, axis=2, keepdims=True)

    def log_transition_matrices(self, seq: PanelSequence) -> np.ndarray:
        T_i = seq.length
        K = self.n_states
        if T_i <= 1:
            return np.zeros((0, K, K), dtype=float)
        if K == 1:
            return np.zeros((T_i - 1, 1, 1), dtype=float)
        Z = self._build_transition_covariates(seq)
        return self._log_trans_from_Z(Z)

    def _fit_diagonal_reference(
        self, l: int, Z: np.ndarray, xi_l: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Optimize off-diagonal intercepts a_{l, k} (k != l) and switching slope delta_l."""
        assert self.intercepts_ is not None and self.slopes_ is not None
        K = self.n_states
        p = self.p_z_
        N = Z.shape[0]
        off = self._off_diag(l)
        row_totals = np.sum(xi_l, axis=1)

        init_vec = np.concatenate([self.intercepts_[l], self.slopes_[l]])

        def obj_and_grad(params: np.ndarray):
            a = params[: K - 1]
            delta = params[K - 1 :]

            lin = Z @ delta if p > 0 else np.zeros(N, dtype=float)
            eta = np.zeros((N, K), dtype=float)
            eta[:, off] = np.clip(a[None, :] + lin[:, None], -30.0, 30.0)

            lse = logsumexp(eta, axis=1, keepdims=True)
            log_q = eta - lse
            q = np.exp(log_q)

            nll = -float(np.sum(xi_l * log_q))
            pen = 0.5 * self.l2_reg * float(np.sum(delta ** 2))

            r_off = row_totals[:, None] * q[:, off] - xi_l[:, off]  # (N, K-1)
            grad_a = np.sum(r_off, axis=0)
            if p > 0:
                r_sum = np.sum(r_off, axis=1)
                grad_delta = Z.T @ r_sum + self.l2_reg * delta
            else:
                grad_delta = np.empty(0, dtype=float)

            return nll + pen, np.concatenate([grad_a, grad_delta])

        res = minimize(
            obj_and_grad,
            init_vec,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        if np.all(np.isfinite(res.x)):
            return res.x[: K - 1].copy(), res.x[K - 1 :].copy()
        return self.intercepts_[l].copy(), self.slopes_[l].copy()

    def _fit_source_shared(
        self, l: int, Z: np.ndarray, xi_l: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Optimize intercepts a_{l, :} and shared slope delta_l for source state l."""
        assert self.intercepts_ is not None and self.slopes_ is not None
        K = self.n_states
        p = self.p_z_
        N = Z.shape[0]
        row_totals = np.sum(xi_l, axis=1)

        init_vec = np.concatenate([self.intercepts_[l], self.slopes_[l]])

        def obj_and_grad(params: np.ndarray):
            a = params[: K - 1]
            delta = params[K - 1 :]

            lin = Z @ delta if p > 0 else np.zeros(N, dtype=float)
            eta = np.zeros((N, K), dtype=float)
            eta[:, :-1] = np.clip(a[None, :] + lin[:, None], -30.0, 30.0)

            lse = logsumexp(eta, axis=1, keepdims=True)
            log_q = eta - lse
            q = np.exp(log_q)

            nll = -float(np.sum(xi_l * log_q))
            pen = 0.5 * self.l2_reg * float(np.sum(delta ** 2))

            r = row_totals[:, None] * q[:, :-1] - xi_l[:, :-1]
            grad_a = np.sum(r, axis=0)
            if p > 0:
                r_sum = np.sum(r, axis=1)
                grad_delta = Z.T @ r_sum + self.l2_reg * delta
            else:
                grad_delta = np.empty(0, dtype=float)

            return nll + pen, np.concatenate([grad_a, grad_delta])

        res = minimize(
            obj_and_grad,
            init_vec,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        if np.all(np.isfinite(res.x)):
            return res.x[: K - 1].copy(), res.x[K - 1 :].copy()
        return self.intercepts_[l].copy(), self.slopes_[l].copy()

    def _fit_source_target(
        self, l: int, Z: np.ndarray, xi_l: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Optimize intercepts a_{l, k} and slopes delta_{l, k} for source state l."""
        assert self.intercepts_ is not None and self.slopes_ is not None
        K = self.n_states
        p = self.p_z_
        N = Z.shape[0]
        row_totals = np.sum(xi_l, axis=1)

        Z_aug = (
            np.column_stack([np.ones(N, dtype=float), Z])
            if p > 0
            else np.ones((N, 1), dtype=float)
        )
        theta_init = np.column_stack([self.intercepts_[l][:, None], self.slopes_[l]])

        reg_mask = np.ones(1 + p, dtype=float)
        reg_mask[0] = 0.0

        def obj_and_grad(params: np.ndarray):
            theta = params.reshape(K - 1, 1 + p)
            eta = np.zeros((N, K), dtype=float)
            eta[:, :-1] = np.clip(Z_aug @ theta.T, -30.0, 30.0)

            lse = logsumexp(eta, axis=1, keepdims=True)
            log_q = eta - lse
            q = np.exp(log_q)

            nll = -float(np.sum(xi_l * log_q))
            pen = 0.5 * self.l2_reg * float(np.sum((theta ** 2) * reg_mask[None, :]))

            r = row_totals[:, None] * q[:, :-1] - xi_l[:, :-1]
            grad = r.T @ Z_aug + self.l2_reg * (theta * reg_mask[None, :])
            return nll + pen, grad.ravel()

        res = minimize(
            obj_and_grad,
            theta_init.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        if np.all(np.isfinite(res.x)):
            theta_hat = res.x.reshape(K - 1, 1 + p)
            return theta_hat[:, 0].copy(), theta_hat[:, 1:].copy()
        return self.intercepts_[l].copy(), self.slopes_[l].copy()

    def m_step(
        self, dataset: PanelDataset, xi_list: List[np.ndarray]
    ) -> None:
        K = self.n_states
        if K == 1:
            return
        assert self.intercepts_ is not None and self.slopes_ is not None

        Z_chunks: List[np.ndarray] = []
        xi_chunks: List[np.ndarray] = []
        for seq, xi in zip(dataset, xi_list):
            if seq.length > 1 and xi.shape[0] > 0:
                Z_chunks.append(self._build_transition_covariates(seq))
                xi_chunks.append(xi)

        if not Z_chunks:
            return

        Z_all = np.vstack(Z_chunks)
        xi_all = np.concatenate(xi_chunks, axis=0)

        for l in range(K):
            xi_l = xi_all[:, l, :]
            if float(np.sum(xi_l)) < 1e-12:
                continue
            if self.parameterization == "diagonal_reference":
                a_l, delta_l = self._fit_diagonal_reference(l, Z_all, xi_l)
            elif self.parameterization == "source_shared":
                a_l, delta_l = self._fit_source_shared(l, Z_all, xi_l)
            else:
                a_l, delta_l = self._fit_source_target(l, Z_all, xi_l)
            self.intercepts_[l] = a_l
            self.slopes_[l] = delta_l

    def reorder_states(
        self,
        order: np.ndarray,
        dataset: Optional[PanelDataset] = None,
        xi_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        K = self.n_states
        if K == 1 or self.intercepts_ is None or self.slopes_ is None:
            return

        if self.parameterization == "diagonal_reference":
            # Exact algebraic invariance under any permutation of {0, ..., K-1}
            new_a = np.empty_like(self.intercepts_)
            new_s = self.slopes_[order].copy()
            for new_l, old_l in enumerate(order):
                old_off = self._off_diag(int(old_l))
                old_map = {
                    old_k: self.intercepts_[int(old_l), idx]
                    for idx, old_k in enumerate(old_off)
                }
                new_off = self._off_diag(new_l)
                for idx, new_k in enumerate(new_off):
                    old_k = int(order[new_k])
                    new_a[new_l, idx] = old_map[old_k]
            self.intercepts_ = new_a
            self.slopes_ = new_s
            return

        if self.parameterization == "source_target":
            new_a = np.empty_like(self.intercepts_)
            new_s = np.empty_like(self.slopes_)
            for new_l, old_l in enumerate(order):
                full_a = np.append(self.intercepts_[old_l], 0.0)
                full_s = np.vstack([self.slopes_[old_l], np.zeros((1, self.p_z_))])
                perm_a = full_a[order]
                perm_s = full_s[order]
                new_a[new_l] = perm_a[:-1] - perm_a[-1]
                new_s[new_l] = perm_s[:-1] - perm_s[-1:]
            self.intercepts_ = new_a
            self.slopes_ = new_s
            return

        # source_shared parameterization
        if K == 2:
            if order[0] == 1 and order[1] == 0:
                self.intercepts_ = -self.intercepts_[order].copy()
                self.slopes_ = -self.slopes_[order].copy()
            return

        if order[-1] == K - 1:
            sub_order = order[:-1]
            self.intercepts_ = self.intercepts_[np.ix_(order, sub_order)].copy()
            self.slopes_ = self.slopes_[order].copy()
        elif dataset is not None and xi_list is not None:
            perm_xi = [
                xi[:, order, :][:, :, order] if xi.shape[0] > 0 else xi
                for xi in xi_list
            ]
            self.m_step(dataset, perm_xi)

    def transition_matrix_at(self, z: Optional[np.ndarray] = None) -> np.ndarray:
        """Evaluate the K x K transition matrix Q(z) at a single covariate vector z."""
        if self.n_states == 1:
            return np.ones((1, 1), dtype=float)
        if z is None:
            z_arr = np.zeros((1, self.p_z_), dtype=float)
        else:
            z_arr = np.asarray(z, dtype=float).reshape(1, self.p_z_)
        return np.exp(self._log_trans_from_Z(z_arr)[0])

    def expected_durations(self, z: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute local implied state duration 1 / (1 - q_{kk}(z)) under constant z."""
        if self.n_states == 1:
            return np.array([np.inf], dtype=float)
        Q_z = self.transition_matrix_at(z)
        diag = np.clip(np.diag(Q_z), 0.0, 1.0 - 1e-12)
        return 1.0 / (1.0 - diag)

    def odds_ratios(self) -> pd.DataFrame:
        """
        Return interpretable transition coefficients and odds ratios exp(delta).
        Under diagonal_reference, exp(delta_{l,j}) is the switching (leave vs. stay)
        odds ratio for source state l.
        """
        if self.n_states == 1 or self.slopes_ is None:
            return pd.DataFrame()

        K = self.n_states
        rows = []
        if self.parameterization == "diagonal_reference":
            for l in range(K):
                for j, fname in enumerate(self.feature_names_):
                    coef = float(self.slopes_[l, j])
                    rows.append(
                        {
                            "source_state": l,
                            "target_state": f"switch (vs stay {l})",
                            "feature": fname,
                            "coef": coef,
                            "odds_ratio": float(np.exp(np.clip(coef, -30.0, 30.0))),
                        }
                    )
        elif self.parameterization == "source_shared":
            for l in range(K):
                for j, fname in enumerate(self.feature_names_):
                    coef = float(self.slopes_[l, j])
                    rows.append(
                        {
                            "source_state": l,
                            "target_state": f"non_ref (vs {K - 1})",
                            "feature": fname,
                            "coef": coef,
                            "odds_ratio": float(np.exp(np.clip(coef, -30.0, 30.0))),
                        }
                    )
        else:
            for l in range(K):
                for k in range(K - 1):
                    for j, fname in enumerate(self.feature_names_):
                        coef = float(self.slopes_[l, k, j])
                        rows.append(
                            {
                                "source_state": l,
                                "target_state": f"{k} (vs {K - 1})",
                                "feature": fname,
                                "coef": coef,
                                "odds_ratio": float(np.exp(np.clip(coef, -30.0, 30.0))),
                            }
                        )
        return pd.DataFrame(rows)

    def penalty(self) -> float:
        if self.n_states <= 1 or self.slopes_ is None or self.slopes_.size == 0:
            return 0.0
        return 0.5 * self.l2_reg * float(np.sum(self.slopes_ ** 2))

    @property
    def n_parameters(self) -> int:
        K = self.n_states
        if K <= 1:
            return 0
        n_intercepts = K * (K - 1)
        if self.parameterization in ("diagonal_reference", "source_shared"):
            return n_intercepts + K * self.p_z_
        return n_intercepts + K * (K - 1) * self.p_z_