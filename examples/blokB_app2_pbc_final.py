"""
Blok B1 (Revised) — Real Application 2 (Mayo Clinic PBC, pbcseq.csv):
- Compares Pooled GLM (K=1), Random-Intercept GLMM (25-pt Gauss-Hermite),
  Static Finite-Mixture GLM (Q = I_K), Homogeneous U-GLM-HMM,
  Diagonal-Reference (Basic, permutation-invariant) + log(Delta_t),
  Extended (Source-Target) + log(Delta_t), and AR Diagonal-Reference.
- Causal one-step-ahead filtering incorporates observed past survival (D_{i,s} = 0, s < t).
- Uses R_init = 10 multi-starts for K >= 2 models.
- Computes entity-level cluster bootstrap SEs (B = 100) for K=3 Gamma emission, exit,
  AND Diagonal-Reference transition parameters (a_{l,k}, delta_l).
- Generates publication-quality Figure: D:/uglmhmm/figures/fig_pbc_trajectories.pdf
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HeterogeneousUGLMHMM,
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

DATA_PATH = r"D:\uglmhmm\data\pbcseq.csv"
FIG_DIR = r"D:\uglmhmm\figures"
os.makedirs(FIG_DIR, exist_ok=True)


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
        return np.broadcast_to(self._log_Q[None, :, :], (seq.length - 1, self.n_states, self.n_states)).copy()

    def m_step(self, dataset: PanelDataset, xi_list) -> None:
        return None

    def reorder_states(self, order: np.ndarray, dataset=None, xi_list=None) -> None:
        return None

    def expected_durations(self, z=None) -> np.ndarray:
        return np.full(self.n_states, np.inf, dtype=float)

    @property
    def n_parameters(self) -> int:
        return 0


class RandomInterceptGLMM:
    """
    Exact marginal maximum likelihood Random-Intercept GLMM via 25-point
    Gauss-Hermite quadrature, with optional pooled logistic exit submodel
    for strict joint-likelihood AIC/BIC comparability and causal Empirical Bayes
    one-step-ahead forecasting.
    """

    def __init__(self, family: str = "gamma", n_quad: int = 25, informative_dropout: bool = True):
        self.family = get_family(family)
        self.n_quad = int(n_quad)
        self.informative_dropout = bool(informative_dropout)
        nodes, weights = np.polynomial.hermite.hermgauss(self.n_quad)
        self._gh_nodes = np.sqrt(2.0) * nodes
        self._log_gh_w = np.log(weights / np.sqrt(np.pi))

        self.beta_: np.ndarray | None = None
        self.dispersion_: float = 1.0
        self.sigma_u_: float = 0.5
        self.dropout_model_: InformativeDropoutModel | None = None

    def _marginal_emission_ll(self, dataset: PanelDataset, beta: np.ndarray, disp: float, sigma_u: float) -> float:
        total_ll = 0.0
        u_grid = sigma_u * self._gh_nodes
        for seq in dataset:
            eta_base = seq.X @ beta
            log_q = np.empty(self.n_quad, dtype=float)
            for q in range(self.n_quad):
                ll_t = self.family.log_prob(
                    y=seq.y, eta=eta_base + u_grid[q], dispersion=disp,
                    offset=seq.offset, trials=seq.trials,
                )
                log_q[q] = self._log_gh_w[q] + float(np.sum(seq.weights * ll_t))
            total_ll += float(logsumexp(log_q))
        return total_ll

    def fit(self, dataset: PanelDataset) -> "RandomInterceptGLMM":
        y_all, X_all, off_all, w_all, tr_all = dataset.stacked_emission_arrays()
        beta0, disp0 = self.family.fit_weighted(
            y=y_all, X=X_all, weights=w_all, offset=off_all, trials=tr_all, max_iter=30
        )
        p = X_all.shape[1]

        if self.family.has_dispersion:
            init_vec = np.concatenate([beta0, [np.log(max(disp0, 1e-4)), np.log(0.5)]])
        else:
            init_vec = np.concatenate([beta0, [np.log(0.5)]])

        def neg_ll(params: np.ndarray) -> float:
            beta = params[:p]
            if self.family.has_dispersion:
                disp = float(np.exp(np.clip(params[p], -8.0, 5.0)))
                sigma_u = float(np.exp(np.clip(params[p + 1], -8.0, 3.0)))
            else:
                disp = 1.0
                sigma_u = float(np.exp(np.clip(params[p], -8.0, 3.0)))
            val = -self._marginal_emission_ll(dataset, beta, disp, sigma_u)
            return val if np.isfinite(val) else 1e12

        res = minimize(neg_ll, init_vec, method="L-BFGS-B", options={"maxiter": 250})
        self.beta_ = res.x[:p].copy()
        if self.family.has_dispersion:
            self.dispersion_ = float(np.exp(np.clip(res.x[p], -8.0, 5.0)))
            self.sigma_u_ = float(np.exp(np.clip(res.x[p + 1], -8.0, 3.0)))
        else:
            self.dispersion_ = 1.0
            self.sigma_u_ = float(np.exp(np.clip(res.x[p], -8.0, 3.0)))

        if self.informative_dropout:
            self.dropout_model_ = InformativeDropoutModel(n_states=1, l2_reg=1e-4)
            self.dropout_model_.initialize(dataset, np.random.default_rng(0))
            self.dropout_model_.m_step(dataset, np.ones((dataset.n_obs, 1), dtype=float))
        return self

    @property
    def n_parameters(self) -> int:
        assert self.beta_ is not None
        n_em = len(self.beta_) + (1 if self.family.has_dispersion else 0) + 1
        n_dr = self.dropout_model_.n_parameters if self.dropout_model_ is not None else 0
        return n_em + n_dr

    def score(self, dataset: PanelDataset, include_dropout: bool = True) -> float:
        assert self.beta_ is not None
        ll = self._marginal_emission_ll(dataset, self.beta_, self.dispersion_, self.sigma_u_)
        if include_dropout and self.dropout_model_ is not None:
            for seq in dataset:
                if seq.dropout is not None:
                    ll += float(np.sum(self.dropout_model_.log_prob_matrix(seq)[:, 0]))
        return ll

    def aic(self, dataset: PanelDataset) -> float:
        return float(-2.0 * self.score(dataset) + 2.0 * self.n_parameters)

    def bic(self, dataset: PanelDataset) -> float:
        return float(-2.0 * self.score(dataset) + self.n_parameters * np.log(max(dataset.n_obs, 1)))

    def evaluate_causal_oos(self, test_ds: PanelDataset) -> dict:
        """Strictly causal Empirical Bayes one-step-ahead filtering over quadrature grid."""
        assert self.beta_ is not None
        u_grid = self.sigma_u_ * self._gh_nodes
        y_list, pred_list, w_list = [], [], []
        total_ll = 0.0

        for seq in test_ds:
            eta_base = seq.X @ self.beta_
            log_post = self._log_gh_w.copy()
            seq_pred = np.empty(seq.length, dtype=float)

            for t in range(seq.length):
                eta_tq = eta_base[t] + u_grid
                mu_tq = self.family.mean(eta_tq, offset=np.full(self.n_quad, seq.offset[t]))
                w_post = np.exp(log_post - logsumexp(log_post))
                seq_pred[t] = float(np.sum(w_post * mu_tq))

                ll_tq = np.array([
                    self.family.log_prob(
                        y=np.array([seq.y[t]]), eta=np.array([eta_tq[q]]),
                        dispersion=self.dispersion_, offset=np.array([seq.offset[t]])
                    )[0]
                    for q in range(self.n_quad)
                ])
                total_ll += float(logsumexp(log_post + ll_tq) - logsumexp(log_post))
                log_post = log_post + seq.weights[t] * ll_tq
                log_post -= logsumexp(log_post)

            y_list.append(seq.y)
            pred_list.append(seq_pred)
            w_list.append(seq.weights)

        y_all = np.concatenate(y_list)
        p_all = np.concatenate(pred_list)
        w_all = np.concatenate(w_list)
        return {
            "oos_loglik_per_obs": total_ll / len(y_all),
            "mean_deviance": self.family.deviance(y_all, p_all, weights=w_all) / np.sum(w_all),
            "rmse": float(np.sqrt(np.average((y_all - p_all) ** 2, weights=w_all))),
            "mae": float(np.average(np.abs(y_all - p_all), weights=w_all)),
        }


def eval_uglmhmm_oos(
    model: UnbalancedGLMHMM,
    test_ds: PanelDataset,
    include_past_survival: bool = True,
) -> dict:
    """
    Strictly causal one-step-ahead evaluation:
    - Incorporates past survival (D_{i,s} = 0, s < t) in filter updates when
      include_past_survival=True (never using target-period D_{i,t}).
    - Evaluates OOS predictive log-likelihood strictly on emissions.
    """
    y_list, pred_list, w_list = [], [], []
    total_ll = 0.0
    for seq in test_ds:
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

        log_p = np.log(np.clip(pred_probs, 1e-15, 1.0))
        total_ll += float(np.sum(logsumexp(log_p + log_emit_em, axis=1)))
        y_list.append(seq.y)
        pred_list.append(np.sum(pred_probs * mu_mat, axis=1))
        w_list.append(seq.weights)

    y_all = np.concatenate(y_list)
    p_all = np.concatenate(pred_list)
    w_all = np.concatenate(w_list)
    return {
        "oos_loglik_per_obs": total_ll / len(y_all),
        "mean_deviance": model.family.deviance(y_all, p_all, weights=w_all) / np.sum(w_all),
        "rmse": float(np.sqrt(np.average((y_all - p_all) ** 2, weights=w_all))),
        "mae": float(np.average(np.abs(y_all - p_all), weights=w_all)),
    }


def load_pbcseq(csv_path: str) -> tuple[PanelDataset, PanelDataset, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["id", "day", "bili", "age", "sex", "albumin", "protime", "status"]).copy()
    df["time_years"] = df["day"].astype(float) / 365.25
    df = df.sort_values(["id", "time_years"]).drop_duplicates(subset=["id", "time_years"], keep="last")
    df = df[df["bili"] > 0].copy()

    is_last = df.groupby("id").cumcount(ascending=False) == 0
    df["clinical_exit"] = (is_last & (df["status"].isin([1, 2]))).astype(float)
    df["female"] = (df["sex"].astype(str).str.lower().str.startswith("f")).astype(float)
    df["trt_drug"] = (pd.to_numeric(df["trt"], errors="coerce").fillna(0) == 1).astype(float)
    df["age_z"] = _std(df["age"].astype(float))
    df["albumin_z"] = _std(df["albumin"].astype(float))
    df["protime_z"] = _std(df["protime"].astype(float))
    df["log_bili"] = np.log(df["bili"].astype(float))

    emit_cols = ["age_z", "female", "trt_drug", "albumin_z", "protime_z"]
    trans_cols = ["age_z", "trt_drug", "albumin_z"]
    drop_cols = ["age_z", "albumin_z"]

    gamma_ds = PanelDataset.from_dataframe(
        df=df, id_col="id", time_col="time_years", y_col="bili",
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="clinical_exit", dropout_cov_cols=drop_cols,
    )
    gauss_ds = PanelDataset.from_dataframe(
        df=df, id_col="id", time_col="time_years", y_col="log_bili",
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="clinical_exit", dropout_cov_cols=drop_cols,
    )
    return gamma_ds, gauss_ds, df


def run_cluster_bootstrap_pbc(dataset: PanelDataset, n_boot: int = 100, seed: int = 123):
    """
    Entity-level cluster bootstrap for Gamma Diagonal-Reference + log(Delta_t) (K=3),
    capturing emission, dispersion, exit, AND transition parameters (a_{l,k}, delta_l).
    """
    rng = np.random.default_rng(seed)
    M = dataset.n_entities
    betas_b, disps_b, omegas_b, tr_int_b, tr_slp_b = [], [], [], [], []

    print(f"\nRunning entity-level cluster bootstrap (B={n_boot}) for Gamma Diag-Ref (K=3)...")
    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        boot_seqs = [dataset.sequences[i] for i in idx]
        boot_ds = PanelDataset(
            sequences=boot_seqs,
            feature_names_emit=dataset.feature_names_emit,
            feature_names_trans=dataset.feature_names_trans,
            feature_names_init=dataset.feature_names_init,
            feature_names_dropout=dataset.feature_names_dropout,
        )
        try:
            m = HeterogeneousUGLMHMM(
                n_states=3,
                family="gamma",
                parameterization="diagonal_reference",
                include_log_delta_t=True,
                informative_dropout=True,
                transition_l2_reg=0.2,
                n_init=2,
                max_iter=100,
                tol=1e-5,
                random_state=seed + b,
            ).fit(boot_ds)
            betas_b.append(m.betas_.copy())
            disps_b.append(m.dispersions_.copy())
            omegas_b.append(m.dropout_model.omegas_.copy())
            tr_int_b.append(m.transition_model.intercepts_.copy())
            tr_slp_b.append(m.transition_model.slopes_.copy())
        except Exception:
            continue
        if (b + 1) % 25 == 0:
            print(f"  Bootstrap progress: {b + 1}/{n_boot}")

    return (
        np.stack(betas_b, axis=0),
        np.stack(disps_b, axis=0),
        np.stack(omegas_b, axis=0),
        np.stack(tr_int_b, axis=0),
        np.stack(tr_slp_b, axis=0),
    )


def plot_pbc_trajectories(model: UnbalancedGLMHMM, full_ds: PanelDataset, df_raw: pd.DataFrame):
    """Generate publication-quality 3-patient posterior trajectory & bilirubin figure."""
    post_list = model.predict_posterior(full_ds, include_dropout=True)
    status_map = df_raw.groupby("id")["status"].last().to_dict()

    candidates = []
    for seq, post in zip(full_ds, post_list):
        if seq.length < 6:
            continue
        g = post["gamma"]
        st = int(status_map.get(seq.entity_id, 0))
        candidates.append((seq, g, st, float(g[:, 0].mean()), float(g[:, 2].max()), float(np.ptp(g[:, 2]))))

    p_stable = max([c for c in candidates if c[2] == 0], key=lambda c: c[3])
    p_prog = max([c for c in candidates if c[0].entity_id != p_stable[0].entity_id and c[5] > 0.4], key=lambda c: c[5])
    p_exit = max(
        [c for c in candidates if c[2] in (1, 2) and c[0].entity_id not in (p_stable[0].entity_id, p_prog[0].entity_id)],
        key=lambda c: c[4],
    )
    selected = [
        (p_stable[0], p_stable[1], p_stable[2], "Patient A (Stable, Censored)"),
        (p_prog[0], p_prog[1], p_prog[2], "Patient B (Progressive Transition)"),
        (p_exit[0], p_exit[1], p_exit[2], "Patient C (Severe, Clinical Exit)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.4), sharex="col")
    colors = ["#2b6cb0", "#dd6b20", "#c53030"]
    labels = ["State 1 (Early)", "State 2 (Moderate)", "State 3 (Severe)"]

    for col, (seq, gamma, st, title) in enumerate(selected):
        t = seq.time
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        ax_top.plot(t, seq.y, "-o", color="#1a202c", markersize=4.5, linewidth=1.6)
        if seq.dropout is not None and seq.dropout[-1] == 1.0:
            ax_top.axvline(t[-1], color="#c53030", linestyle="--", linewidth=1.2)
            ax_bot.axvline(t[-1], color="#c53030", linestyle="--", linewidth=1.2)
        ax_top.set_title(title, fontsize=10, fontweight="bold")
        if col == 0:
            ax_top.set_ylabel("Serum Bilirubin (mg/dL)", fontsize=9.5)
        ax_top.grid(alpha=0.25)

        ax_bot.stackplot(t, gamma.T, labels=labels, colors=colors, alpha=0.85)
        ax_bot.set_ylim(0, 1)
        ax_bot.set_xlabel("Follow-up Time (years)", fontsize=9.5)
        if col == 0:
            ax_bot.set_ylabel("Posterior State Prob.", fontsize=9.5)
        ax_bot.grid(alpha=0.2)

    handles, leg_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    pdf_path = os.path.join(FIG_DIR, "fig_pbc_trajectories.pdf")
    png_path = os.path.join(FIG_DIR, "fig_pbc_trajectories.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved PBC trajectory figure to: {pdf_path}")


def main():
    print("=== Blok B1 (Revised) — Application 2: Mayo Clinic PBC ===")
    gamma_ds, gauss_ds, df_raw = load_pbcseq(DATA_PATH)

    pat_status = df_raw.groupby("id")["status"].last().value_counts().sort_index().to_dict()
    print("Patient final clinical status counts (0=censored, 1=transplant, 2=death):", pat_status)

    tr_g, te_g = gamma_ds.train_test_split_by_entity(test_size=0.25, random_state=2026)

    gamma_models = {
        "Pooled Gamma GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1, family="gamma", informative_dropout=True
        ).fit(tr_g),
        "Random-Intercept Gamma GLMM": RandomInterceptGLMM(
            family="gamma", n_quad=25, informative_dropout=True
        ).fit(tr_g),
        "Static Finite-Mixture Gamma (K=3)": UnbalancedGLMHMM(
            n_states=3, family="gamma",
            transition_model=IdentityTransitionModel(3),
            initial_model=HomogeneousInitialModel(3),
            informative_dropout=True, n_init=10, random_state=42,
        ).fit(tr_g),
        "U-GLM-HMM Homog. (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="gamma", informative_dropout=True, n_init=10, random_state=42
        ).fit(tr_g),
        "U-GLM-HMM Diag-Ref + logGap (K=2)": HeterogeneousUGLMHMM(
            n_states=2, family="gamma", parameterization="diagonal_reference",
            include_log_delta_t=True, informative_dropout=True,
            transition_l2_reg=0.1, n_init=10, random_state=42,
        ).fit(tr_g),
        "U-GLM-HMM AR Diag-Ref + logGap (K=2)": AutoregressiveUGLMHMM(
            n_states=2, family="gamma", parameterization="diagonal_reference",
            ar_transform="log1p", include_log_delta_t=True, informative_dropout=True,
            transition_l2_reg=0.1, n_init=10, random_state=42,
        ).fit(tr_g),
        "U-GLM-HMM Diag-Ref + logGap (K=3)": HeterogeneousUGLMHMM(
            n_states=3, family="gamma", parameterization="diagonal_reference",
            include_log_delta_t=True, informative_dropout=True,
            transition_l2_reg=0.2, n_init=10, random_state=42,
        ).fit(tr_g),
        "U-GLM-HMM Extended + logGap (K=3)": HeterogeneousUGLMHMM(
            n_states=3, family="gamma", parameterization="source_target",
            include_log_delta_t=True, informative_dropout=True,
            transition_l2_reg=0.2, n_init=10, random_state=42,
        ).fit(tr_g),
    }

    rows_g = []
    for name, mod in gamma_models.items():
        if isinstance(mod, RandomInterceptGLMM):
            ev = mod.evaluate_causal_oos(te_g)
        else:
            ev = eval_uglmhmm_oos(mod, te_g, include_past_survival=True)
        rows_g.append({
            "model": name,
            "n_params": mod.n_parameters,
            "aic": mod.aic(tr_g),
            "bic": mod.bic(tr_g),
            **ev,
        })
    comp_g = pd.DataFrame(rows_g).set_index("model")
    print("\n--- Panel A: Gamma Serum Bilirubin Comparison (Causal Filter with Past Survival, R_init=10) ---")
    print(comp_g.round(4).to_string())
    print("\n--- LaTeX Table (Panel A) ---")
    print(comp_g.to_latex(float_format="%.4f"))

    # Gaussian Panel B with Random-Intercept LMM + Diag-Ref K=3
    tr_n, te_n = gauss_ds.train_test_split_by_entity(test_size=0.25, random_state=2026)
    gauss_models = {
        "Pooled Gaussian GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1, family="gaussian", informative_dropout=True
        ).fit(tr_n),
        "Random-Intercept Gaussian LMM": RandomInterceptGLMM(
            family="gaussian", n_quad=25, informative_dropout=True
        ).fit(tr_n),
        "U-GLM-HMM Homog. (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="gaussian", informative_dropout=True, n_init=10, random_state=42
        ).fit(tr_n),
        "U-GLM-HMM Diag-Ref + logGap (K=3)": HeterogeneousUGLMHMM(
            n_states=3, family="gaussian", parameterization="diagonal_reference",
            include_log_delta_t=True, informative_dropout=True,
            transition_l2_reg=0.2, n_init=10, random_state=42,
        ).fit(tr_n),
        "U-GLM-HMM Extended + logGap (K=3)": HeterogeneousUGLMHMM(
            n_states=3, family="gaussian", parameterization="source_target",
            include_log_delta_t=True, informative_dropout=True,
            transition_l2_reg=0.2, n_init=10, random_state=42,
        ).fit(tr_n),
    }
    rows_n = []
    for name, mod in gauss_models.items():
        if isinstance(mod, RandomInterceptGLMM):
            ev = mod.evaluate_causal_oos(te_n)
        else:
            ev = eval_uglmhmm_oos(mod, te_n, include_past_survival=True)
        rows_n.append({
            "model": name,
            "n_params": mod.n_parameters,
            "aic": mod.aic(tr_n),
            "bic": mod.bic(tr_n),
            **ev,
        })
    comp_n = pd.DataFrame(rows_n).set_index("model")
    print("\n--- Panel B: Gaussian log(Bilirubin) Comparison (Causal Filter with Past Survival, R_init=10) ---")
    print(comp_n.round(4).to_string())

    # Detailed inspection + Cluster Bootstrap SEs for Gamma Diag-Ref K=3
    best_g = gamma_models["U-GLM-HMM Diag-Ref + logGap (K=3)"]
    print("\n--- Gamma Diag-Ref (K=3) Switching Odds Ratios ---")
    print(best_g.transition_model.odds_ratios().to_string(index=False))

    betas_b, disps_b, omegas_b, tr_int_b, tr_slp_b = run_cluster_bootstrap_pbc(tr_g, n_boot=100, seed=123)
    se_beta = np.std(betas_b, axis=0, ddof=1)
    se_disp = np.std(disps_b, axis=0, ddof=1)
    se_omega = np.std(omegas_b, axis=0, ddof=1)
    se_tr_int = np.std(tr_int_b, axis=0, ddof=1)
    se_tr_slp = np.std(tr_slp_b, axis=0, ddof=1)

    print("\n--- Gamma Diag-Ref (K=3) Emission & Exit Estimates (Cluster Bootstrap SE, B=100) ---")
    for j, fname in enumerate(best_g.feature_names_emit_):
        vals = " | ".join([f"{best_g.betas_[k, j]: .4f} ({se_beta[k, j]:.4f})" for k in range(3)])
        print(f"Emit {fname:12s}: {vals}")
    d_vals = " | ".join([f"{best_g.dispersions_[k]: .4f} ({se_disp[k]:.4f})" for k in range(3)])
    print(f"Emit {'dispersion':12s}: {d_vals}")
    for j, fname in enumerate(best_g.dropout_model.feature_names_):
        vals = " | ".join([f"{best_g.dropout_model.omegas_[k, j]: .4f} ({se_omega[k, j]:.4f})" for k in range(3)])
        print(f"Exit {fname:12s}: {vals}")

    print("\n--- Gamma Diag-Ref (K=3) Transition Parameters (Cluster Bootstrap SE, B=100) ---")
    for l in range(3):
        off = [k for k in range(3) if k != l]
        int_str = " | ".join([
            f"a_{l+1},{off[idx]+1}={best_g.transition_model.intercepts_[l, idx]: .4f} ({se_tr_int[l, idx]:.4f})"
            for idx in range(2)
        ])
        slp_str = " | ".join([
            f"{fn}={best_g.transition_model.slopes_[l, j]: .4f} ({se_tr_slp[l, j]:.4f})"
            for j, fn in enumerate(best_g.transition_model.feature_names_)
        ])
        print(f"Source State {l+1}: {int_str} || {slp_str}")

    plot_pbc_trajectories(best_g, gamma_ds, df_raw)


if __name__ == "__main__":
    main()