"""
Core Unbalanced Generalized Linear Model-Hidden Markov Model (U-GLM-HMM)
estimation engine and convenience wrappers.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import expit

from .data import PanelDataset, PanelSequence
from .dropout import InformativeDropoutModel
from .families import ExponentialFamily, get_family
from .inference import filter_predict_log, forward_backward_log, viterbi_log
from .initial import (
    BaseInitialModel,
    CovariateInitialModel,
    HomogeneousInitialModel,
)
from .transitions import (
    AutoregressiveTransitionModel,
    BaseTransitionModel,
    HeterogeneousTransitionModel,
    HomogeneousTransitionModel,
)


class UnbalancedGLMHMM:
    """
    Unbalanced Generalized Linear Model-Hidden Markov Model (U-GLM-HMM).

    Combines variable-length longitudinal panels, log-space Forward-Backward EM,
    general exponential-family weighted GLM emissions, flexible initial/transition
    submodels, and optional informative exit modeling.
    """

    def __init__(
        self,
        n_states: int = 2,
        family: Union[str, ExponentialFamily] = "poisson",
        family_kwargs: Optional[Dict[str, Any]] = None,
        transition_model: Optional[BaseTransitionModel] = None,
        initial_model: Optional[BaseInitialModel] = None,
        informative_dropout: bool = False,
        dropout_l2_reg: float = 1e-4,
        emission_l2_reg: float = 1e-6,
        penalize_intercept: bool = False,
        max_iter: int = 300,
        tol: float = 1e-6,
        n_init: int = 3,
        order_states: bool = True,
        random_state: Optional[int] = 42,
        verbose: bool = False,
    ) -> None:
        if n_states < 1:
            raise ValueError("n_states must be >= 1.")
        self.n_states = int(n_states)
        self.family: ExponentialFamily = get_family(family, **(family_kwargs or {}))
        self.transition_model: BaseTransitionModel = (
            transition_model
            if transition_model is not None
            else HomogeneousTransitionModel(self.n_states)
        )
        self.initial_model: BaseInitialModel = (
            initial_model
            if initial_model is not None
            else HomogeneousInitialModel(self.n_states)
        )
        self.informative_dropout = bool(informative_dropout)
        self.dropout_model: Optional[InformativeDropoutModel] = (
            InformativeDropoutModel(self.n_states, l2_reg=dropout_l2_reg)
            if self.informative_dropout
            else None
        )

        self.emission_l2_reg = float(emission_l2_reg)
        self.penalize_intercept = bool(penalize_intercept)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = max(1, int(n_init))
        self.order_states = bool(order_states)
        self.random_state = random_state
        self.verbose = bool(verbose)

        # Fitted attributes
        self.betas_: Optional[np.ndarray] = None
        self.dispersions_: Optional[np.ndarray] = None
        self.loglik_: float = -np.inf
        self.penalized_loglik_: float = -np.inf
        self.loglik_history_: List[float] = []
        self.penalized_loglik_history_: List[float] = []
        self.converged_: bool = False
        self.n_iter_: int = 0
        self.feature_names_emit_: List[str] = []
        self.reference_x_: Optional[np.ndarray] = None
        self.reference_u_: Optional[np.ndarray] = None
        self._is_fitted: bool = False

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self.betas_ is None or self.dispersions_ is None:
            raise RuntimeError("Model is not fitted yet. Call .fit(dataset) first.")

    def _compute_total_penalty(
        self,
        betas: np.ndarray,
        initial_model: BaseInitialModel,
        transition_model: BaseTransitionModel,
        dropout_model: Optional[InformativeDropoutModel],
    ) -> float:
        """Exact sum of L2 penalties matching all M-step subproblems."""
        p_emit = betas.shape[1]
        reg_mask = np.ones(p_emit, dtype=float)
        if not self.penalize_intercept and p_emit > 0:
            reg_mask[0] = 0.0
        emit_pen = 0.5 * self.emission_l2_reg * float(np.sum((betas ** 2) * reg_mask[None, :]))
        init_pen = initial_model.penalty()
        trans_pen = transition_model.penalty()
        drop_pen = dropout_model.penalty() if dropout_model is not None else 0.0
        return emit_pen + init_pen + trans_pen + drop_pen

    def _compute_log_emissions(
        self,
        seq: PanelSequence,
        betas: np.ndarray,
        dispersions: np.ndarray,
        dropout_model: Optional[InformativeDropoutModel] = None,
        include_dropout: bool = True,
    ) -> np.ndarray:
        """Compute (T_i, K) log emission (plus optional log exit) probabilities."""
        T_i = seq.length
        K = self.n_states
        log_emit = np.empty((T_i, K), dtype=float)

        for k in range(K):
            eta_k = seq.X @ betas[k]
            ll_k = self.family.log_prob(
                y=seq.y,
                eta=eta_k,
                dispersion=float(dispersions[k]),
                offset=seq.offset,
                trials=seq.trials,
            )
            log_emit[:, k] = seq.weights * ll_k

        if include_dropout and dropout_model is not None and seq.dropout is not None:
            log_emit += dropout_model.log_prob_matrix(seq)

        return log_emit

    def _initialize_emissions(
        self,
        y_all: np.ndarray,
        X_all: np.ndarray,
        offset_all: np.ndarray,
        weights_all: np.ndarray,
        trials_all: np.ndarray,
        rng: np.random.Generator,
        restart_idx: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Initialize state-specific GLMs around a pooled baseline fit."""
        K = self.n_states
        p = X_all.shape[1]

        beta_pool, disp_pool = self.family.fit_weighted(
            y=y_all,
            X=X_all,
            weights=weights_all,
            offset=offset_all,
            trials=trials_all,
            dispersion=self.family.default_dispersion(),
            l2_reg=max(self.emission_l2_reg, 1e-4),
            penalize_intercept=self.penalize_intercept,
            max_iter=30,
        )

        if K == 1:
            return beta_pool[None, :], np.array([disp_pool], dtype=float)

        betas = np.tile(beta_pool, (K, 1))
        if self.family.name == "gaussian":
            scale = max(float(np.sqrt(disp_pool)), 0.5)
            shifts = np.linspace(-scale, scale, K)
        else:
            shifts = np.linspace(-0.7, 0.7, K)

        noise_scale = 0.05 if restart_idx == 0 else 0.15
        betas[:, 0] += shifts + rng.normal(0.0, noise_scale, size=K)
        if p > 1:
            betas[:, 1:] += rng.normal(0.0, noise_scale, size=(K, p - 1))

        dispersions = np.full(K, disp_pool, dtype=float)
        if self.family.has_dispersion:
            dispersions *= rng.uniform(0.8, 1.25, size=K)

        return betas, dispersions

    def _e_step(
        self,
        dataset: PanelDataset,
        betas: np.ndarray,
        dispersions: np.ndarray,
        initial_model: BaseInitialModel,
        transition_model: BaseTransitionModel,
        dropout_model: Optional[InformativeDropoutModel],
    ) -> Tuple[float, List[np.ndarray], List[np.ndarray]]:
        total_loglik = 0.0
        gamma_list: List[np.ndarray] = []
        xi_list: List[np.ndarray] = []

        for seq in dataset:
            log_pi = initial_model.log_probs(seq)
            log_emit = self._compute_log_emissions(
                seq, betas, dispersions, dropout_model=dropout_model, include_dropout=True
            )
            log_trans = transition_model.log_transition_matrices(seq)
            ll, gamma, xi = forward_backward_log(log_pi, log_emit, log_trans)
            total_loglik += ll
            gamma_list.append(gamma)
            xi_list.append(xi)

        return total_loglik, gamma_list, xi_list

    def _run_single_em(
        self,
        dataset: PanelDataset,
        stacked: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        rng: np.random.Generator,
        restart_idx: int,
    ) -> Dict[str, Any]:
        y_all, X_all, offset_all, weights_all, trials_all = stacked
        K = self.n_states

        init_mod = copy.deepcopy(self.initial_model)
        trans_mod = copy.deepcopy(self.transition_model)
        drop_mod = copy.deepcopy(self.dropout_model) if self.dropout_model is not None else None

        init_mod.initialize(dataset, rng)
        trans_mod.initialize(dataset, rng)
        if drop_mod is not None:
            drop_mod.initialize(dataset, rng)

        betas, dispersions = self._initialize_emissions(
            y_all, X_all, offset_all, weights_all, trials_all, rng, restart_idx
        )

        # Degenerate K == 1 case: exact single-state GLM
        if K == 1:
            betas[0], dispersions[0] = self.family.fit_weighted(
                y=y_all,
                X=X_all,
                weights=weights_all,
                offset=offset_all,
                trials=trials_all,
                initial_beta=betas[0],
                dispersion=float(dispersions[0]),
                l2_reg=self.emission_l2_reg,
                penalize_intercept=self.penalize_intercept,
            )
            if drop_mod is not None:
                drop_mod.m_step(dataset, np.ones((y_all.shape[0], 1), dtype=float))
            ll, _, xi_list = self._e_step(
                dataset, betas, dispersions, init_mod, trans_mod, drop_mod
            )
            pen_ll = ll - self._compute_total_penalty(betas, init_mod, trans_mod, drop_mod)
            return {
                "betas": betas,
                "dispersions": dispersions,
                "initial_model": init_mod,
                "transition_model": trans_mod,
                "dropout_model": drop_mod,
                "loglik": ll,
                "penalized_loglik": pen_ll,
                "history": [ll],
                "pen_history": [pen_ll],
                "converged": True,
                "n_iter": 1,
                "xi_list": xi_list,
            }

        history: List[float] = []
        pen_history: List[float] = []
        converged = False
        prev_pen_ll = -np.inf
        xi_list: List[np.ndarray] = []

        for iteration in range(1, self.max_iter + 1):
            ll, gamma_list, xi_list = self._e_step(
                dataset, betas, dispersions, init_mod, trans_mod, drop_mod
            )
            pen = self._compute_total_penalty(betas, init_mod, trans_mod, drop_mod)
            pen_ll = ll - pen
            history.append(ll)
            pen_history.append(pen_ll)

            if self.verbose and (iteration == 1 or iteration % 20 == 0):
                print(
                    f"[restart {restart_idx + 1} | iter {iteration:3d}] "
                    f"pen_ll = {pen_ll:.6f} (ll = {ll:.6f})"
                )

            if iteration > 1:
                if abs(pen_ll - prev_pen_ll) <= self.tol * (1.0 + abs(prev_pen_ll)):
                    converged = True
                    break
            prev_pen_ll = pen_ll

            # M-step 1: Initial state model
            gamma_init = np.vstack([g[0] for g in gamma_list])
            init_mod.m_step(dataset, gamma_init)

            # M-step 2: Transition model
            trans_mod.m_step(dataset, xi_list)

            # M-step 3: State-specific weighted GLM emissions
            gamma_stacked = np.vstack(gamma_list)
            for k in range(K):
                eff_weights = gamma_stacked[:, k] * weights_all
                beta_k, disp_k = self.family.fit_weighted(
                    y=y_all,
                    X=X_all,
                    weights=eff_weights,
                    offset=offset_all,
                    trials=trials_all,
                    initial_beta=betas[k],
                    dispersion=float(dispersions[k]),
                    l2_reg=self.emission_l2_reg,
                    penalize_intercept=self.penalize_intercept,
                )
                betas[k] = beta_k
                dispersions[k] = disp_k

            # M-step 4: Optional informative dropout model
            if drop_mod is not None:
                drop_mod.m_step(dataset, gamma_stacked)

        # Final E-step at final parameters
        final_ll, _, xi_list = self._e_step(
            dataset, betas, dispersions, init_mod, trans_mod, drop_mod
        )
        final_pen_ll = final_ll - self._compute_total_penalty(
            betas, init_mod, trans_mod, drop_mod
        )
        if not pen_history or abs(final_pen_ll - pen_history[-1]) > 1e-12:
            history.append(final_ll)
            pen_history.append(final_pen_ll)

        return {
            "betas": betas,
            "dispersions": dispersions,
            "initial_model": init_mod,
            "transition_model": trans_mod,
            "dropout_model": drop_mod,
            "loglik": final_ll,
            "penalized_loglik": final_pen_ll,
            "history": history,
            "pen_history": pen_history,
            "converged": converged,
            "n_iter": len(pen_history),
            "xi_list": xi_list,
        }

    def _apply_state_ordering(
        self,
        dataset: PanelDataset,
        xi_list: List[np.ndarray],
        ref_x: np.ndarray,
        ref_u: Optional[np.ndarray] = None,
    ) -> None:
        """
        Lexicographic canonical state ordering by (mu_k(x_bar), phi_k, h_k(u_bar))
        to resolve label switching even when state means coincide.
        """
        assert self.betas_ is not None and self.dispersions_ is not None
        if self.n_states <= 1:
            return

        keys = []
        for k in range(self.n_states):
            mu_k = float(self.family.mean(np.array([float(ref_x @ self.betas_[k])]))[0])
            disp_k = float(self.dispersions_[k])
            if (
                self.dropout_model is not None
                and self.dropout_model.omegas_ is not None
                and ref_u is not None
            ):
                exit_k = float(expit(np.clip(float(ref_u @ self.dropout_model.omegas_[k]), -30.0, 30.0)))
            else:
                exit_k = 0.0
            keys.append((round(mu_k, 10), round(disp_k, 10), round(exit_k, 10), k))

        order = np.array([item[3] for item in sorted(keys)], dtype=int)
        if np.array_equal(order, np.arange(self.n_states)):
            return

        self.betas_ = self.betas_[order].copy()
        self.dispersions_ = self.dispersions_[order].copy()
        self.initial_model.reorder_states(order)
        self.transition_model.reorder_states(order, dataset=dataset, xi_list=xi_list)
        if self.dropout_model is not None:
            self.dropout_model.reorder_states(order)

        self.loglik_, _, _ = self._e_step(
            dataset,
            self.betas_,
            self.dispersions_,
            self.initial_model,
            self.transition_model,
            self.dropout_model,
        )
        self.penalized_loglik_ = self.loglik_ - self._compute_total_penalty(
            self.betas_, self.initial_model, self.transition_model, self.dropout_model
        )

    def fit(self, dataset: PanelDataset) -> "UnbalancedGLMHMM":
        """Fit the U-GLM-HMM model to an unbalanced PanelDataset via penalized log-space U-EM."""
        stacked = dataset.stacked_emission_arrays()
        y_all, X_all, _, _, trials_all = stacked
        self.family.validate_response(y_all, trials=trials_all)

        rng = np.random.default_rng(self.random_state)
        best_result: Optional[Dict[str, Any]] = None
        n_restarts = 1 if self.n_states == 1 else self.n_init

        for r in range(n_restarts):
            try:
                res = self._run_single_em(dataset, stacked, rng, restart_idx=r)
                if (
                    best_result is None
                    or res["penalized_loglik"] > best_result["penalized_loglik"]
                ):
                    best_result = res
            except FloatingPointError:
                if self.verbose:
                    print(f"[restart {r + 1}] Numerical failure; skipping restart.")
                continue

        if best_result is None:
            raise RuntimeError("All EM restarts failed due to numerical errors.")

        self.betas_ = best_result["betas"]
        self.dispersions_ = best_result["dispersions"]
        self.initial_model = best_result["initial_model"]
        self.transition_model = best_result["transition_model"]
        self.dropout_model = best_result["dropout_model"]
        self.loglik_ = float(best_result["loglik"])
        self.penalized_loglik_ = float(best_result["penalized_loglik"])
        self.loglik_history_ = best_result["history"]
        self.penalized_loglik_history_ = best_result["pen_history"]
        self.converged_ = bool(best_result["converged"])
        self.n_iter_ = int(best_result["n_iter"])
        self.feature_names_emit_ = list(dataset.feature_names_emit)
        self.reference_x_ = np.mean(X_all, axis=0)

        if self.dropout_model is not None:
            u_all = np.vstack([self.dropout_model._get_design(s) for s in dataset])
            self.reference_u_ = np.mean(u_all, axis=0)
        else:
            self.reference_u_ = None

        self._is_fitted = True

        if self.order_states and self.n_states > 1:
            self._apply_state_ordering(
                dataset, best_result["xi_list"], self.reference_x_, self.reference_u_
            )

        return self

    @property
    def n_parameters(self) -> int:
        """Total number of free model parameters (for AIC/BIC)."""
        self._check_is_fitted()
        assert self.betas_ is not None
        p_emit = self.betas_.shape[1]
        n_emit = self.n_states * p_emit + (self.n_states if self.family.has_dispersion else 0)
        n_drop = self.dropout_model.n_parameters if self.dropout_model is not None else 0
        return (
            n_emit
            + self.initial_model.n_parameters
            + self.transition_model.n_parameters
            + n_drop
        )

    def score(self, dataset: PanelDataset, include_dropout: bool = True) -> float:
        """Evaluate total unpenalized marginal log-likelihood on a PanelDataset."""
        self._check_is_fitted()
        assert self.betas_ is not None and self.dispersions_ is not None
        total_ll = 0.0
        for seq in dataset:
            log_pi = self.initial_model.log_probs(seq)
            log_emit = self._compute_log_emissions(
                seq,
                self.betas_,
                self.dispersions_,
                dropout_model=self.dropout_model,
                include_dropout=include_dropout,
            )
            log_trans = self.transition_model.log_transition_matrices(seq)
            ll, _, _ = forward_backward_log(log_pi, log_emit, log_trans)
            total_ll += ll
        return float(total_ll)

    def aic(self, dataset: Optional[PanelDataset] = None) -> float:
        ll = self.loglik_ if dataset is None else self.score(dataset)
        return float(-2.0 * ll + 2.0 * self.n_parameters)

    def bic(self, dataset: PanelDataset) -> float:
        ll = self.score(dataset)
        return float(-2.0 * ll + self.n_parameters * np.log(max(dataset.n_obs, 1)))

    def predict_posterior(
        self, dataset: PanelDataset, include_dropout: bool = True
    ) -> List[Dict[str, Any]]:
        self._check_is_fitted()
        assert self.betas_ is not None and self.dispersions_ is not None
        results: List[Dict[str, Any]] = []
        for seq in dataset:
            log_pi = self.initial_model.log_probs(seq)
            log_emit = self._compute_log_emissions(
                seq,
                self.betas_,
                self.dispersions_,
                dropout_model=self.dropout_model,
                include_dropout=include_dropout,
            )
            log_trans = self.transition_model.log_transition_matrices(seq)
            ll, gamma, xi = forward_backward_log(log_pi, log_emit, log_trans)
            results.append(
                {
                    "entity_id": seq.entity_id,
                    "loglik": ll,
                    "gamma": gamma,
                    "xi": xi,
                }
            )
        return results

    def predict_states(
        self,
        dataset: PanelDataset,
        method: str = "viterbi",
        include_dropout: bool = True,
    ) -> List[np.ndarray]:
        self._check_is_fitted()
        assert self.betas_ is not None and self.dispersions_ is not None
        if method not in ("viterbi", "posterior"):
            raise ValueError("method must be 'viterbi' or 'posterior'.")

        decoded: List[np.ndarray] = []
        for seq in dataset:
            log_pi = self.initial_model.log_probs(seq)
            log_emit = self._compute_log_emissions(
                seq,
                self.betas_,
                self.dispersions_,
                dropout_model=self.dropout_model,
                include_dropout=include_dropout,
            )
            log_trans = self.transition_model.log_transition_matrices(seq)
            if method == "viterbi":
                states, _ = viterbi_log(log_pi, log_emit, log_trans)
            else:
                _, gamma, _ = forward_backward_log(log_pi, log_emit, log_trans)
                states = np.argmax(gamma, axis=1).astype(int)
            decoded.append(states)
        return decoded

    def state_expected_means(self, seq: PanelSequence) -> np.ndarray:
        self._check_is_fitted()
        assert self.betas_ is not None
        mu_mat = np.empty((seq.length, self.n_states), dtype=float)
        for k in range(self.n_states):
            eta_k = seq.X @ self.betas_[k]
            mu_mat[:, k] = self.family.mean(eta_k, offset=seq.offset, trials=seq.trials)
        return mu_mat

    def predict(
        self,
        dataset: PanelDataset,
        mode: str = "predicted",
        include_dropout: bool = False,
        include_past_survival: bool = True,
    ) -> List[np.ndarray]:
        """
        Predict conditional means under 'predicted' (one-step-ahead causal),
        'filtered', or 'smoothed' state weights.

        When mode='predicted' and include_past_survival=True, past survival
        (D_{i,s} = 0 for s < t) is incorporated causally into the filter update
        without leaking the target-period exit indicator D_{i,t}.
        """
        self._check_is_fitted()
        assert self.betas_ is not None and self.dispersions_ is not None
        if mode not in ("predicted", "filtered", "smoothed"):
            raise ValueError("mode must be 'predicted', 'filtered', or 'smoothed'.")

        preds: List[np.ndarray] = []
        for seq in dataset:
            mu_mat = self.state_expected_means(seq)
            log_pi = self.initial_model.log_probs(seq)
            log_emit = self._compute_log_emissions(
                seq,
                self.betas_,
                self.dispersions_,
                dropout_model=self.dropout_model,
                include_dropout=(include_dropout if mode == "smoothed" else False),
            )
            if mode != "smoothed" and include_past_survival and self.dropout_model is not None:
                log_emit = log_emit + self.dropout_model.log_survival_matrix(seq)

            log_trans = self.transition_model.log_transition_matrices(seq)

            if mode == "smoothed":
                _, weights, _ = forward_backward_log(log_pi, log_emit, log_trans)
            else:
                filtered, predicted = filter_predict_log(log_pi, log_emit, log_trans)
                weights = predicted if mode == "predicted" else filtered

            preds.append(np.sum(weights * mu_mat, axis=1))
        return preds

    def expected_state_durations(self, z: Optional[np.ndarray] = None) -> np.ndarray:
        self._check_is_fitted()
        return self.transition_model.expected_durations(z=z)

    def emission_table(self) -> pd.DataFrame:
        self._check_is_fitted()
        assert self.betas_ is not None and self.dispersions_ is not None

        df = pd.DataFrame(
            self.betas_.T,
            index=self.feature_names_emit_,
            columns=[f"state_{k}" for k in range(self.n_states)],
        )
        if self.family.has_dispersion:
            disp_row = pd.DataFrame(
                [self.dispersions_],
                index=["dispersion_phi"],
                columns=df.columns,
            )
            df = pd.concat([df, disp_row], axis=0)
        return df


class HomogeneousUGLMHMM(UnbalancedGLMHMM):
    """U-GLM-HMM with homogeneous Markov transitions."""

    def __init__(
        self,
        n_states: int = 2,
        family: Union[str, ExponentialFamily] = "poisson",
        covariate_initial: bool = False,
        discrete_gap_power: bool = False,
        **kwargs: Any,
    ) -> None:
        init_model: BaseInitialModel = (
            CovariateInitialModel(n_states)
            if covariate_initial
            else HomogeneousInitialModel(n_states)
        )
        trans_model = HomogeneousTransitionModel(
            n_states, discrete_gap_power=discrete_gap_power
        )
        super().__init__(
            n_states=n_states,
            family=family,
            transition_model=trans_model,
            initial_model=init_model,
            **kwargs,
        )


class HeterogeneousUGLMHMM(UnbalancedGLMHMM):
    """U-GLM-HMM with covariate-dependent multinomial logit transitions."""

    def __init__(
        self,
        n_states: int = 2,
        family: Union[str, ExponentialFamily] = "poisson",
        parameterization: str = "diagonal_reference",
        include_log_delta_t: bool = False,
        transition_l2_reg: float = 1e-3,
        covariate_initial: bool = False,
        **kwargs: Any,
    ) -> None:
        init_model: BaseInitialModel = (
            CovariateInitialModel(n_states)
            if covariate_initial
            else HomogeneousInitialModel(n_states)
        )
        trans_model = HeterogeneousTransitionModel(
            n_states=n_states,
            parameterization=parameterization,
            include_log_delta_t=include_log_delta_t,
            l2_reg=transition_l2_reg,
        )
        super().__init__(
            n_states=n_states,
            family=family,
            transition_model=trans_model,
            initial_model=init_model,
            **kwargs,
        )


class AutoregressiveUGLMHMM(UnbalancedGLMHMM):
    """U-GLM-HMM with autoregressive (and covariate-dependent) transitions."""

    def __init__(
        self,
        n_states: int = 2,
        family: Union[str, ExponentialFamily] = "poisson",
        parameterization: str = "diagonal_reference",
        ar_transform: Union[str, Callable[[np.ndarray], np.ndarray]] = "identity",
        include_covariates: bool = True,
        include_log_delta_t: bool = False,
        transition_l2_reg: float = 1e-3,
        covariate_initial: bool = False,
        **kwargs: Any,
    ) -> None:
        init_model: BaseInitialModel = (
            CovariateInitialModel(n_states)
            if covariate_initial
            else HomogeneousInitialModel(n_states)
        )
        trans_model = AutoregressiveTransitionModel(
            n_states=n_states,
            parameterization=parameterization,
            ar_transform=ar_transform,
            include_covariates=include_covariates,
            include_log_delta_t=include_log_delta_t,
            l2_reg=transition_l2_reg,
        )
        super().__init__(
            n_states=n_states,
            family=family,
            transition_model=trans_model,
            initial_model=init_model,
            **kwargs,
        )