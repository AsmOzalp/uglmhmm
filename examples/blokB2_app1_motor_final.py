"""
Blok B2 (Revised) — Real Application 1 (Motor Insurance Panel, data_ex.csv):
- Policy-level proportional stratified subsample (SAMPLE_POLICIES = 10,000; ~25% of portfolio).
- Forward-looking temporal hold-out: train on years 1..4, forecast year 5 via
  strictly causal one-step-ahead filtering incorporating past survival (D_{i,s} = 0, s < t).
- Part 1A (Frequency): Pooled Poisson GLM (K=1), Vectorized Random-Intercept Poisson GLMM,
  Static Finite-Mixture Poisson (K=2), Homog. Poisson (K=2), AR Diag-Ref (K=2, K=3),
  AR Extended (K=3), and Homog. NB2 (K=2).
- Part 1B (Aggregate Cost): Pooled Tweedie GLM (K=1), Static Finite-Mixture Tweedie (K=2),
  Homog. Tweedie (K=2), and AR Diag-Ref Tweedie (K=2).
- Sensitivity checks: BIC(log N) vs BIC(log M), lambda_emit in {0.01, 0.05, 0.10},
  and causal filtering with vs. without past survival.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HomogeneousUGLMHMM,
    PanelDataset,
    PanelSequence,
    UnbalancedGLMHMM,
    filter_predict_log,
)
from uglmhmm.dropout import InformativeDropoutModel
from uglmhmm.families import get_family
from uglmhmm.initial import HomogeneousInitialModel
from uglmhmm.transitions.base import BaseTransitionModel

DATA_PATH = r"D:\uglmhmm\data\data_ex.csv"
SAMPLE_POLICIES = 10000
CUTOFF_YEAR = 4.0
TWEEDIE_SCALE = 1000.0
TWEEDIE_POWER = 1.5


def _std(s: pd.Series) -> pd.Series:
    sd = float(s.std())
    return (s - float(s.mean())) / (sd if sd > 1e-12 else 1.0)


class IdentityTransitionModel(BaseTransitionModel):
    """Fixed identity transition Q = I_K representing a Static Finite-Mixture GLM."""

    def __init__(self, n_states: int) -> None:
        super().__init__(n_states)
        K = self.n_states
        Q = np.eye(K, dtype=float)
        if K > 1:
            Q = np.clip(Q, 1e-15, 1.0)
            Q /= Q.sum(axis=1, keepdims=True)
        self._log_Q = np.log(Q)

    def initialize(self, dataset: PanelDataset, rng: np.random.Generator) -> None:
        return None

    def log_transition_matrices(self, seq: PanelSequence) -> np.ndarray:
        if seq.length <= 1:
            return np.zeros((0, self.n_states, self.n_states), dtype=float)
        return np.broadcast_to(
            self._log_Q[None, :, :], (seq.length - 1, self.n_states, self.n_states)
        ).copy()

    def m_step(self, dataset: PanelDataset, xi_list) -> None:
        return None

    def reorder_states(self, order: np.ndarray, dataset=None, xi_list=None) -> None:
        return None

    def expected_durations(self, z=None) -> np.ndarray:
        return np.full(self.n_states, np.inf, dtype=float)

    @property
    def n_parameters(self) -> int:
        return 0


class VectorizedRandomInterceptPoissonGLMM:
    """
    Fast vectorized Random-Intercept Poisson GLMM via 21-point Gauss-Hermite
    quadrature with exact analytical gradient, pooled logistic non-renewal
    submodel for joint AIC/BIC comparability, and causal Empirical Bayes filtering.
    """

    def __init__(self, n_quad: int = 21, l2_reg: float = 0.05, informative_dropout: bool = True):
        self.family = get_family("poisson")
        self.n_quad = int(n_quad)
        self.l2_reg = float(l2_reg)
        self.informative_dropout = bool(informative_dropout)
        nodes, weights = np.polynomial.hermite.hermgauss(self.n_quad)
        self._gh_nodes = np.sqrt(2.0) * nodes
        self._log_gh_w = np.log(weights / np.sqrt(np.pi))

        self.beta_: np.ndarray | None = None
        self.sigma_u_: float = 0.5
        self.dropout_model_: InformativeDropoutModel | None = None

    def _pack_arrays(self, dataset: PanelDataset):
        y, X, off, w, _ = dataset.stacked_emission_arrays()
        lengths = np.array([s.length for s in dataset], dtype=int)
        starts = np.cumsum(np.concatenate(([0], lengths[:-1])))
        log_fact = gammaln(y + 1.0)
        return y, X, off, w, lengths, starts, log_fact

    def fit(self, dataset: PanelDataset) -> "VectorizedRandomInterceptPoissonGLMM":
        y, X, off, w, lengths, starts, log_fact = self._pack_arrays(dataset)
        p = X.shape[1]
        beta0, _ = self.family.fit_weighted(
            y=y, X=X, weights=w, offset=off, l2_reg=self.l2_reg, max_iter=30
        )
        reg_mask = np.ones(p, dtype=float)
        reg_mask[0] = 0.0
        init_vec = np.concatenate([beta0, [np.log(0.5)]])

        def obj_and_grad(params: np.ndarray):
            beta = params[:p]
            log_su = float(np.clip(params[p], -8.0, 2.5))
            su = float(np.exp(log_su))

            eta_base = X @ beta + off
            eta_q = np.clip(eta_base[:, None] + (su * self._gh_nodes)[None, :], -20.0, 20.0)
            mu_q = np.exp(eta_q)
            ll_obs = w[:, None] * (y[:, None] * eta_q - mu_q - log_fact[:, None])
            ll_ent = np.add.reduceat(ll_obs, starts, axis=0)
            log_num = ll_ent + self._log_gh_w[None, :]
            lse = logsumexp(log_num, axis=1, keepdims=True)
            total_ll = float(np.sum(lse))

            w_ent = np.exp(log_num - lse)
            w_obs = np.repeat(w_ent, lengths, axis=0)
            resid_q = w[:, None] * (y[:, None] - mu_q)

            grad_beta = X.T @ np.sum(w_obs * resid_q, axis=1) - self.l2_reg * (beta * reg_mask)
            grad_log_su = float(np.sum(w_obs * resid_q * (su * self._gh_nodes)[None, :]))

            pen = 0.5 * self.l2_reg * float(np.sum((beta ** 2) * reg_mask))
            return -(total_ll - pen), -np.concatenate([grad_beta, [grad_log_su]])

        res = minimize(obj_and_grad, init_vec, method="L-BFGS-B", jac=True, options={"maxiter": 200})
        self.beta_ = res.x[:p].copy()
        self.sigma_u_ = float(np.exp(np.clip(res.x[p], -8.0, 2.5)))

        if self.informative_dropout:
            self.dropout_model_ = InformativeDropoutModel(n_states=1, l2_reg=1e-4)
            self.dropout_model_.initialize(dataset, np.random.default_rng(0))
            self.dropout_model_.m_step(dataset, np.ones((dataset.n_obs, 1), dtype=float))
        return self

    @property
    def n_parameters(self) -> int:
        assert self.beta_ is not None
        n_dr = self.dropout_model_.n_parameters if self.dropout_model_ is not None else 0
        return len(self.beta_) + 1 + n_dr

    def score(self, dataset: PanelDataset, include_dropout: bool = True) -> float:
        assert self.beta_ is not None
        y, X, off, w, _, starts, log_fact = self._pack_arrays(dataset)
        eta_q = np.clip((X @ self.beta_ + off)[:, None] + (self.sigma_u_ * self._gh_nodes)[None, :], -20.0, 20.0)
        ll_obs = w[:, None] * (y[:, None] * eta_q - np.exp(eta_q) - log_fact[:, None])
        ll_ent = np.add.reduceat(ll_obs, starts, axis=0)
        ll = float(np.sum(logsumexp(ll_ent + self._log_gh_w[None, :], axis=1)))
        if include_dropout and self.dropout_model_ is not None:
            for seq in dataset:
                if seq.dropout is not None:
                    ll += float(np.sum(self.dropout_model_.log_prob_matrix(seq)[:, 0]))
        return ll

    def aic(self, dataset: PanelDataset) -> float:
        return float(-2.0 * self.score(dataset) + 2.0 * self.n_parameters)

    def bic(self, dataset: PanelDataset) -> float:
        return float(-2.0 * self.score(dataset) + self.n_parameters * np.log(max(dataset.n_obs, 1)))

    def evaluate_temporal_holdout(self, full_ds: PanelDataset, cutoff_time: float) -> dict:
        """Strictly causal Empirical Bayes filtering of policy u_i through year 4 -> year 5."""
        assert self.beta_ is not None
        u_grid = self.sigma_u_ * self._gh_nodes
        y_list, pred_list, w_list = [], [], []
        total_ll = 0.0

        for seq in full_ds:
            test_mask = seq.time > cutoff_time
            if not np.any(test_mask):
                continue
            eta_base = seq.X @ self.beta_ + seq.offset
            log_post = self._log_gh_w.copy()
            seq_pred = np.empty(seq.length, dtype=float)
            seq_ll = np.empty(seq.length, dtype=float)

            for t in range(seq.length):
                eta_tq = np.clip(eta_base[t] + u_grid, -20.0, 20.0)
                mu_tq = np.exp(eta_tq)
                w_post = np.exp(log_post - logsumexp(log_post))
                seq_pred[t] = float(np.sum(w_post * mu_tq))

                ll_tq = seq.y[t] * eta_tq - mu_tq - gammaln(seq.y[t] + 1.0)
                seq_ll[t] = float(logsumexp(log_post + ll_tq) - logsumexp(log_post))
                log_post = log_post + seq.weights[t] * ll_tq
                log_post -= logsumexp(log_post)

            total_ll += float(np.sum(seq_ll[test_mask]))
            y_list.append(seq.y[test_mask])
            pred_list.append(seq_pred[test_mask])
            w_list.append(seq.weights[test_mask])

        y_all = np.concatenate(y_list)
        p_all = np.concatenate(pred_list)
        w_all = np.concatenate(w_list)
        return {
            "oos_loglik_per_obs": total_ll / len(y_all),
            "mean_deviance": self.family.deviance(y_all, p_all, weights=w_all) / np.sum(w_all),
            "rmse": float(np.sqrt(np.average((y_all - p_all) ** 2, weights=w_all))),
            "calibration_ratio": float(np.sum(w_all * p_all) / np.sum(w_all * y_all)),
            "y_test": y_all,
            "y_pred": p_all,
        }


def stratified_policy_sample(df: pd.DataFrame, id_col: str = "PolID", n_policies: int = 10000, random_state: int = 42):
    pol_summary = (
        df.groupby(id_col, sort=False)
        .agg(
            T_i=("year", "count"),
            has_claim=("NClaims1", lambda s: int(s.sum() > 0)),
            has_non_renewal=("non_renewal", lambda s: int(s.sum() > 0)),
        )
        .reset_index()
    )
    total_pol = len(pol_summary)
    if n_policies >= total_pol:
        return df.copy()

    pol_summary["stratum"] = (
        pol_summary["T_i"].astype(str) + "_" + pol_summary["has_claim"].astype(str) + "_" + pol_summary["has_non_renewal"].astype(str)
    )
    rng = np.random.default_rng(random_state)
    frac = n_policies / total_pol
    sampled_ids = []
    for _, grp in pol_summary.groupby("stratum", sort=False):
        n_grp = len(grp)
        k_draw = min(n_grp, max(1, int(round(n_grp * frac))))
        sampled_ids.append(rng.choice(grp[id_col].to_numpy(), size=k_draw, replace=False))
    keep_ids = set(np.concatenate(sampled_ids).tolist())
    df_sub = df[df[id_col].isin(keep_ids)].copy()

    check = pd.DataFrame(
        {
            "Population": [total_pol, len(df), len(df) / total_pol, df["NClaims1"].mean(), df["Claims1"].mean(), df["non_renewal"].mean()],
            "Sample": [len(keep_ids), len(df_sub), len(df_sub) / len(keep_ids), df_sub["NClaims1"].mean(), df_sub["Claims1"].mean(), df_sub["non_renewal"].mean()],
        },
        index=["n_policies", "n_obs", "mean_T_i", "mean_NClaims1", "mean_Claims1", "non_renewal_rate"],
    )
    print("\n--- Stratified Sampling Verification (Population vs Sample) ---")
    print(check.round(5).to_string())
    return df_sub


def load_data_ex(csv_path: str, sample_policies: int | None = 10000):
    df = pd.read_csv(csv_path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.sort_values(["PolID", "year"]).drop_duplicates(subset=["PolID", "year"], keep="last")
    df["non_renewal"] = (1 - df["Retention"].astype(int)).astype(float)

    if sample_policies is not None:
        df = stratified_policy_sample(df, id_col="PolID", n_policies=sample_policies, random_state=42)

    df["claims_scaled"] = df["Claims1"].astype(float).clip(lower=0.0) / TWEEDIE_SCALE
    df["age_z"] = _std(df["Age_client"].astype(float))
    df["car_age_z"] = _std(df["age_of_car_M"].astype(float))
    df["power_z"] = _std(df["Car_power_M"].astype(float))
    df["seniority_z"] = _std(df["Client_Seniority"].astype(float))

    emit_cols = ["gender", "age_z", "car_age_z", "power_z", "Car_2ndDriver_M", "seniority_z"]
    trans_cols = ["age_z", "seniority_z", "car_age_z"]
    drop_cols = ["age_z", "seniority_z", "Car_2ndDriver_M"]

    freq_ds = PanelDataset.from_dataframe(
        df=df, id_col="PolID", time_col="year", y_col="NClaims1",
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="non_renewal", dropout_cov_cols=drop_cols,
    )
    tweedie_ds = PanelDataset.from_dataframe(
        df=df, id_col="PolID", time_col="year", y_col="claims_scaled",
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="non_renewal", dropout_cov_cols=drop_cols,
    )
    return freq_ds, tweedie_ds


def evaluate_temporal_holdout(
    model,
    full_dataset: PanelDataset,
    cutoff_time: float,
    deviance_family=None,
    include_past_survival: bool = True,
):
    """
    Strictly causal temporal hold-out:
    - Filter updates at s < t incorporate observed emissions Y_{i,s} and, when
      include_past_survival=True, observed survival D_{i,s} = 0 (never D_{i,t}).
    - Out-of-sample predictive log-likelihood is evaluated strictly on emissions.
    """
    y_list, pred_list, w_list = [], [], []
    total_pred_ll = 0.0
    for seq in full_dataset:
        test_mask = seq.time > cutoff_time
        if not np.any(test_mask):
            continue
        log_pi = model.initial_model.log_probs(seq)
        log_emit_em = model._compute_log_emissions(
            seq, model.betas_, model.dispersions_, dropout_model=None, include_dropout=False
        )
        if include_past_survival and model.dropout_model is not None:
            log_emit_filt = log_emit_em + model.dropout_model.log_survival_matrix(seq)
        else:
            log_emit_filt = log_emit_em

        log_trans = model.transition_model.log_transition_matrices(seq)
        _, pred_probs = filter_predict_log(log_pi, log_emit_filt, log_trans)
        mu_mat = model.state_expected_means(seq)

        p_te = pred_probs[test_mask]
        mu_te = mu_mat[test_mask]
        le_te = log_emit_em[test_mask]
        log_p_te = np.log(np.clip(p_te, 1e-15, 1.0))

        total_pred_ll += float(np.sum(logsumexp(log_p_te + le_te, axis=1)))
        y_list.append(seq.y[test_mask])
        pred_list.append(np.sum(p_te * mu_te, axis=1))
        w_list.append(seq.weights[test_mask])

    y_all = np.concatenate(y_list)
    p_all = np.concatenate(pred_list)
    w_all = np.concatenate(w_list)
    dev_fam = deviance_family if deviance_family is not None else model.family
    return {
        "oos_loglik_per_obs": total_pred_ll / len(y_all),
        "mean_deviance": dev_fam.deviance(y_all, p_all, weights=w_all) / np.sum(w_all),
        "rmse": float(np.sqrt(np.average((y_all - p_all) ** 2, weights=w_all))),
        "calibration_ratio": float(np.sum(w_all * p_all) / np.sum(w_all * y_all)),
        "y_test": y_all,
        "y_pred": p_all,
    }


def main():
    print(f"=== Blok B2 (Revised) — Application 1: Motor Insurance Panel (M={SAMPLE_POLICIES} stratified) ===")
    freq_full, tweedie_full = load_data_ex(DATA_PATH, sample_policies=SAMPLE_POLICIES)
    print("\nPanel summary:", freq_full.summary())

    # Part 1A: Claim Frequency
    tr_f, te_f = freq_full.temporal_holdout_split(cutoff_time=CUTOFF_YEAR)
    y_tr = np.concatenate([s.y for s in tr_f])
    y_te = np.concatenate([s.y for s in te_f])
    print(
        f"\nTemporal Split | Train (year<=4): {tr_f.n_entities} policies ({tr_f.n_obs} obs, mean_y={y_tr.mean():.5f}) | "
        f"Test (year=5): {te_f.n_entities} policies ({te_f.n_obs} obs, total_claims={int(y_te.sum())}, mean_y={y_te.mean():.5f})"
    )

    freq_models = {
        "Pooled Poisson GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1, family="poisson", informative_dropout=True, emission_l2_reg=0.05
        ).fit(tr_f),
        "Random-Intercept Poisson GLMM": VectorizedRandomInterceptPoissonGLMM(
            n_quad=21, l2_reg=0.05, informative_dropout=True
        ).fit(tr_f),
        "Static Finite-Mixture Poisson (K=2)": UnbalancedGLMHMM(
            n_states=2, family="poisson",
            transition_model=IdentityTransitionModel(2),
            initial_model=HomogeneousInitialModel(2),
            informative_dropout=True, emission_l2_reg=0.05, n_init=3, max_iter=150, random_state=42,
        ).fit(tr_f),
        "U-GLM-HMM Homog. Poisson (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="poisson", informative_dropout=True,
            emission_l2_reg=0.05, n_init=3, max_iter=150, random_state=42,
        ).fit(tr_f),
        "U-GLM-HMM AR Diag-Ref Poisson (K=2)": AutoregressiveUGLMHMM(
            n_states=2, family="poisson", parameterization="diagonal_reference",
            ar_transform="log1p", informative_dropout=True,
            emission_l2_reg=0.05, transition_l2_reg=0.1, n_init=3, max_iter=150, random_state=42,
        ).fit(tr_f),
        "U-GLM-HMM AR Diag-Ref Poisson (K=3)": AutoregressiveUGLMHMM(
            n_states=3, family="poisson", parameterization="diagonal_reference",
            ar_transform="log1p", informative_dropout=True,
            emission_l2_reg=0.05, transition_l2_reg=0.2, n_init=3, max_iter=150, random_state=42,
        ).fit(tr_f),
        "U-GLM-HMM AR Extended Poisson (K=3)": AutoregressiveUGLMHMM(
            n_states=3, family="poisson", parameterization="source_target",
            ar_transform="log1p", informative_dropout=True,
            emission_l2_reg=0.05, transition_l2_reg=0.2, n_init=3, max_iter=150, random_state=42,
        ).fit(tr_f),
        "U-GLM-HMM Homog. NB2 (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="negative_binomial", informative_dropout=True,
            emission_l2_reg=0.05, n_init=2, max_iter=120, random_state=42,
        ).fit(tr_f),
    }

    p_fam = freq_models["Pooled Poisson GLM (K=1)"].family
    rows_f = []
    for name, mod in freq_models.items():
        if isinstance(mod, VectorizedRandomInterceptPoissonGLMM):
            ev = mod.evaluate_temporal_holdout(freq_full, cutoff_time=CUTOFF_YEAR)
        else:
            ev = evaluate_temporal_holdout(
                mod, freq_full, cutoff_time=CUTOFF_YEAR, deviance_family=p_fam, include_past_survival=True
            )
        rows_f.append({
            "model": name,
            "n_params": mod.n_parameters,
            "aic": mod.aic(tr_f),
            "bic": mod.bic(tr_f),
            "oos_loglik_per_obs": ev["oos_loglik_per_obs"],
            "poisson_mean_dev": ev["mean_deviance"],
            "rmse": ev["rmse"],
            "calibration_ratio": ev["calibration_ratio"],
        })

    comp_f = pd.DataFrame(rows_f).set_index("model")
    print("\n--- Part 1A: Prospective Year-5 Claim Frequency (Causal Filter with Past Survival D_{i,s}=0) ---")
    print(comp_f.round(4).to_string())
    print("\n--- LaTeX Table (Part 1A) ---")
    print(comp_f.to_latex(float_format="%.4f"))

    # Direct ablation of past survival in causal filter
    print("\n--- Effect of Past Survival (D_{i,s}=0, s<t) in Causal Filter ---")
    for mname in ("Static Finite-Mixture Poisson (K=2)", "U-GLM-HMM Homog. Poisson (K=2)", "U-GLM-HMM AR Diag-Ref Poisson (K=3)"):
        mod = freq_models[mname]
        ev_no = evaluate_temporal_holdout(mod, freq_full, cutoff_time=CUTOFF_YEAR, deviance_family=p_fam, include_past_survival=False)
        ev_yes = evaluate_temporal_holdout(mod, freq_full, cutoff_time=CUTOFF_YEAR, deviance_family=p_fam, include_past_survival=True)
        print(
            f"{mname:38s} | No-Surv: LL={ev_no['oos_loglik_per_obs']:.4f}, Dev={ev_no['mean_deviance']:.4f}, Cal={ev_no['calibration_ratio']:.4f} "
            f"| With-Surv: LL={ev_yes['oos_loglik_per_obs']:.4f}, Dev={ev_yes['mean_deviance']:.4f}, Cal={ev_yes['calibration_ratio']:.4f}"
        )

    glmm_mod = freq_models["Random-Intercept Poisson GLMM"]
    print(f"\nRandom-Intercept Poisson GLMM estimated sigma_u = {glmm_mod.sigma_u_:.4f}")

    best_f = freq_models["U-GLM-HMM Homog. Poisson (K=2)"]
    print("\n--- Homog. Poisson (K=2) Emission & Non-Renewal Parameters ---")
    print(best_f.emission_table().round(4))
    print(best_f.dropout_model.summary_table().round(4))
    print("Diagonal persistence Q_kk:", np.round(np.diag(best_f.transition_model.Q_), 4))

    # Part 1B: Tweedie (p=1.5) Aggregate Claim Cost (including Static Finite-Mixture K=2)
    print(f"\n=== Part 1B: Aggregate Claim Cost via Tweedie (p={TWEEDIE_POWER}) ===")
    tw_tr, _ = tweedie_full.temporal_holdout_split(cutoff_time=CUTOFF_YEAR)
    tw_models = {
        "Pooled Tweedie GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1, family="tweedie", family_kwargs={"power": TWEEDIE_POWER},
            informative_dropout=True, emission_l2_reg=0.05,
        ).fit(tw_tr),
        "Static Finite-Mixture Tweedie (K=2)": UnbalancedGLMHMM(
            n_states=2, family="tweedie", family_kwargs={"power": TWEEDIE_POWER},
            transition_model=IdentityTransitionModel(2),
            initial_model=HomogeneousInitialModel(2),
            informative_dropout=True, emission_l2_reg=0.05, n_init=2, max_iter=50, random_state=42,
        ).fit(tw_tr),
        "U-GLM-HMM Homog. Tweedie (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="tweedie", family_kwargs={"power": TWEEDIE_POWER},
            informative_dropout=True, emission_l2_reg=0.05, n_init=2, max_iter=50, random_state=42,
        ).fit(tw_tr),
        "U-GLM-HMM AR Diag-Ref Tweedie (K=2)": AutoregressiveUGLMHMM(
            n_states=2, family="tweedie", family_kwargs={"power": TWEEDIE_POWER},
            parameterization="diagonal_reference", ar_transform="log1p",
            informative_dropout=True, emission_l2_reg=0.05, transition_l2_reg=0.1,
            n_init=2, max_iter=50, random_state=42,
        ).fit(tw_tr),
    }

    tw_fam = tw_models["Pooled Tweedie GLM (K=1)"].family
    rows_tw = []
    for name, mod in tw_models.items():
        ev = evaluate_temporal_holdout(
            mod, tweedie_full, cutoff_time=CUTOFF_YEAR, deviance_family=tw_fam, include_past_survival=True
        )
        rows_tw.append({
            "model": name,
            "n_params": mod.n_parameters,
            "aic": mod.aic(tw_tr),
            "bic": mod.bic(tw_tr),
            "oos_loglik_per_obs": ev["oos_loglik_per_obs"],
            "tweedie_mean_dev": ev["mean_deviance"],
            "rmse": ev["rmse"],
            "calibration_ratio": ev["calibration_ratio"],
        })

    comp_tw = pd.DataFrame(rows_tw).set_index("model")
    print("\n--- Part 1B: Prospective Year-5 Tweedie Aggregate Cost Comparison ---")
    print(comp_tw.round(4).to_string())
    print("\n--- LaTeX Table (Part 1B) ---")
    print(comp_tw.to_latex(float_format="%.4f"))

    # Sensitivity check 1: BIC(log N) vs BIC(log M)
    print("\n--- BIC Sensitivity (log N vs log M) on Part 1A ---")
    for name, mod in freq_models.items():
        ll = mod.score(tr_f)
        bic_N = -2.0 * ll + mod.n_parameters * np.log(tr_f.n_obs)
        bic_M = -2.0 * ll + mod.n_parameters * np.log(tr_f.n_entities)
        print(f"{name:38s} | BIC(log N)={bic_N:10.2f} | BIC(log M)={bic_M:10.2f}")

    # Sensitivity check 2: lambda_emit in {0.01, 0.05, 0.10}
    print("\n--- Ridge Sensitivity (lambda_emit in {0.01, 0.05, 0.10}) ---")
    for lam in (0.01, 0.05, 0.10):
        m1 = HomogeneousUGLMHMM(n_states=1, family="poisson", informative_dropout=True, emission_l2_reg=lam).fit(tr_f)
        m2 = HomogeneousUGLMHMM(n_states=2, family="poisson", informative_dropout=True, emission_l2_reg=lam, n_init=3, max_iter=150, random_state=42).fit(tr_f)
        m3 = AutoregressiveUGLMHMM(
            n_states=3, family="poisson", parameterization="diagonal_reference", ar_transform="log1p",
            informative_dropout=True, emission_l2_reg=lam, transition_l2_reg=0.2, n_init=3, max_iter=150, random_state=42,
        ).fit(tr_f)
        print(f"lambda={lam:.2f} | BIC(K=1)={m1.bic(tr_f):.2f} | BIC(Hom K=2)={m2.bic(tr_f):.2f} | BIC(AR-DR K=3)={m3.bic(tr_f):.2f}")


if __name__ == "__main__":
    main()