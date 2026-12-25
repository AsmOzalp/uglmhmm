"""
Blok B1 (Revised) — Real Application 3 (Arellano & Bond UK Firm Panel, EmplUK.csv):
- Forward-looking temporal hold-out (train: 1976-1982 -> test: 1983-1984)
  evaluated via strictly causal filtering from each firm's 1976-1982 history.
- Compares Pooled Spline GLM (K=1), Random-Intercept Gaussian Spline LMM,
  Static Finite-Mixture Spline GLM (Q = I_K), Homogeneous U-GLM-HMM (K=2,3),
  AR Diagonal-Reference (K=2,3), and AR Extended (K=3) with R_init = 10.
- Generates publication-quality Figure: D:/uglmhmm/figures/fig_empluk_bsplines.pdf
  with curves and 95% cluster bootstrap bands restricted to each regime's
  empirical 2.5%--97.5% support to eliminate boundary extrapolation artifacts.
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
    HomogeneousUGLMHMM,
    PanelDataset,
    PanelSequence,
    UnbalancedGLMHMM,
    bspline_basis,
    filter_predict_log,
)
from uglmhmm.families import get_family
from uglmhmm.initial import HomogeneousInitialModel
from uglmhmm.transitions.base import BaseTransitionModel

DATA_PATH = r"D:\uglmhmm\data\EmplUK.csv"
FIG_DIR = r"D:\uglmhmm\figures"
os.makedirs(FIG_DIR, exist_ok=True)
CUTOFF_YEAR = 1982.0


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


class RandomInterceptGaussianLMM:
    """Exact marginal MLE Random-Intercept Gaussian LMM via Gauss-Hermite quadrature."""

    def __init__(self, n_quad: int = 25):
        self.family = get_family("gaussian")
        self.n_quad = int(n_quad)
        nodes, weights = np.polynomial.hermite.hermgauss(self.n_quad)
        self._gh_nodes = np.sqrt(2.0) * nodes
        self._log_gh_w = np.log(weights / np.sqrt(np.pi))
        self.beta_: np.ndarray | None = None
        self.sigma2_: float = 1.0
        self.sigma_u_: float = 0.5

    def _marginal_ll(self, dataset: PanelDataset, beta: np.ndarray, sigma2: float, sigma_u: float) -> float:
        total_ll = 0.0
        u_grid = sigma_u * self._gh_nodes
        for seq in dataset:
            eta_base = seq.X @ beta
            log_q = np.empty(self.n_quad, dtype=float)
            for q in range(self.n_quad):
                ll_t = self.family.log_prob(y=seq.y, eta=eta_base + u_grid[q], dispersion=sigma2)
                log_q[q] = self._log_gh_w[q] + float(np.sum(seq.weights * ll_t))
            total_ll += float(logsumexp(log_q))
        return total_ll

    def fit(self, dataset: PanelDataset) -> "RandomInterceptGaussianLMM":
        y_all, X_all, off_all, w_all, tr_all = dataset.stacked_emission_arrays()
        beta0, s2_0 = self.family.fit_weighted(y=y_all, X=X_all, weights=w_all, offset=off_all, trials=tr_all)
        p = X_all.shape[1]
        init_vec = np.concatenate([beta0, [np.log(max(s2_0, 1e-4)), np.log(0.5)]])

        def neg_ll(params: np.ndarray) -> float:
            beta = params[:p]
            s2 = float(np.exp(np.clip(params[p], -8.0, 5.0)))
            su = float(np.exp(np.clip(params[p + 1], -8.0, 3.0)))
            val = -self._marginal_ll(dataset, beta, s2, su)
            return val if np.isfinite(val) else 1e12

        res = minimize(neg_ll, init_vec, method="L-BFGS-B", options={"maxiter": 250})
        self.beta_ = res.x[:p].copy()
        self.sigma2_ = float(np.exp(np.clip(res.x[p], -8.0, 5.0)))
        self.sigma_u_ = float(np.exp(np.clip(res.x[p + 1], -8.0, 3.0)))
        return self

    @property
    def n_parameters(self) -> int:
        assert self.beta_ is not None
        return len(self.beta_) + 2

    def score(self, dataset: PanelDataset) -> float:
        assert self.beta_ is not None
        return self._marginal_ll(dataset, self.beta_, self.sigma2_, self.sigma_u_)

    def aic(self, dataset: PanelDataset) -> float:
        return float(-2.0 * self.score(dataset) + 2.0 * self.n_parameters)

    def bic(self, dataset: PanelDataset) -> float:
        return float(-2.0 * self.score(dataset) + self.n_parameters * np.log(max(dataset.n_obs, 1)))

    def evaluate_temporal_holdout(self, full_ds: PanelDataset, cutoff_time: float) -> dict:
        """Strictly causal Empirical Bayes filtering of firm u_i through t-1."""
        assert self.beta_ is not None
        u_grid = self.sigma_u_ * self._gh_nodes
        y_list, pred_list, w_list = [], [], []
        total_ll = 0.0

        for seq in full_ds:
            test_mask = seq.time > cutoff_time
            if not np.any(test_mask):
                continue
            eta_base = seq.X @ self.beta_
            log_post = self._log_gh_w.copy()
            seq_pred = np.empty(seq.length, dtype=float)
            seq_ll = np.empty(seq.length, dtype=float)

            for t in range(seq.length):
                eta_tq = eta_base[t] + u_grid
                w_post = np.exp(log_post - logsumexp(log_post))
                seq_pred[t] = float(np.sum(w_post * eta_tq))
                ll_tq = self.family.log_prob(
                    y=np.full(self.n_quad, seq.y[t]), eta=eta_tq, dispersion=self.sigma2_
                )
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
            "mae": float(np.average(np.abs(y_all - p_all), weights=w_all)),
        }


def eval_uglmhmm_temporal(model: UnbalancedGLMHMM, full_ds: PanelDataset, cutoff_time: float) -> dict:
    """Strictly causal temporal hold-out using each firm's 1976-1982 history."""
    y_list, pred_list, w_list = [], [], []
    total_ll = 0.0
    for seq in full_ds:
        test_mask = seq.time > cutoff_time
        if not np.any(test_mask):
            continue
        log_pi = model.initial_model.log_probs(seq)
        log_emit = model._compute_log_emissions(
            seq, model.betas_, model.dispersions_, dropout_model=None, include_dropout=False
        )
        log_trans = model.transition_model.log_transition_matrices(seq)
        _, pred_probs = filter_predict_log(log_pi, log_emit, log_trans)
        mu_mat = model.state_expected_means(seq)

        p_te = pred_probs[test_mask]
        mu_te = mu_mat[test_mask]
        le_te = log_emit[test_mask]
        log_p_te = np.log(np.clip(p_te, 1e-15, 1.0))

        total_ll += float(np.sum(logsumexp(log_p_te + le_te, axis=1)))
        y_list.append(seq.y[test_mask])
        pred_list.append(np.sum(p_te * mu_te, axis=1))
        w_list.append(seq.weights[test_mask])

    y_all = np.concatenate(y_list)
    p_all = np.concatenate(pred_list)
    w_all = np.concatenate(w_list)
    return {
        "oos_loglik_per_obs": total_ll / len(y_all),
        "mean_deviance": model.family.deviance(y_all, p_all, weights=w_all) / np.sum(w_all),
        "rmse": float(np.sqrt(np.average((y_all - p_all) ** 2, weights=w_all))),
        "mae": float(np.average(np.abs(y_all - p_all), weights=w_all)),
    }


def load_empluk(csv_path: str):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["firm", "year", "emp", "wage", "capital", "output"]).copy()
    df = df[(df["emp"] > 0) & (df["wage"] > 0) & (df["capital"] > 0) & (df["output"] > 0)].copy()
    df = df.sort_values(["firm", "year"]).drop_duplicates(subset=["firm", "year"], keep="last")

    df["log_emp"] = np.log(df["emp"].astype(float))
    df["log_wage_z"] = _std(np.log(df["wage"].astype(float)))
    df["log_capital_z"] = _std(np.log(df["capital"].astype(float)))
    df["log_output_z"] = _std(np.log(df["output"].astype(float)))

    sp_mat, sp_names = bspline_basis(df["log_capital_z"].to_numpy(), df=4, degree=3)
    for j, name in enumerate(sp_names):
        df[f"cap_{name}"] = sp_mat[:, j]

    emit_cols = [f"cap_{name}" for name in sp_names] + ["log_wage_z", "log_output_z"]
    trans_cols = ["log_wage_z", "log_output_z"]

    ds = PanelDataset.from_dataframe(
        df=df, id_col="firm", time_col="year", y_col="log_emp",
        emit_cols=emit_cols, trans_cols=trans_cols,
    )
    return ds, df, sp_mat


def plot_empluk_bsplines(best_mod: UnbalancedGLMHMM, train_ds: PanelDataset, df: pd.DataFrame, sp_mat: np.ndarray, n_boot: int = 100):
    """Plot regime-specific B-spline partial effects restricted to each regime's 2.5%--97.5% support."""
    cap_z = df["log_capital_z"].to_numpy()
    order_x = np.argsort(cap_z)
    x_grid = cap_z[order_x]
    B_grid = sp_mat[order_x]

    point_curves = np.array([best_mod.betas_[k, 0] + B_grid @ best_mod.betas_[k, 1:5] for k in range(3)])

    rng = np.random.default_rng(77)
    M = train_ds.n_entities
    boot_curves = []
    print(f"\nRunning cluster bootstrap (B={n_boot}) for EmplUK B-spline bands...")
    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        b_ds = PanelDataset(
            sequences=[train_ds.sequences[i] for i in idx],
            feature_names_emit=train_ds.feature_names_emit,
            feature_names_trans=train_ds.feature_names_trans,
        )
        try:
            mb = HomogeneousUGLMHMM(
                n_states=3, family="gaussian", n_init=2, max_iter=100, tol=1e-5, random_state=77 + b
            ).fit(b_ds)
            boot_curves.append(np.array([mb.betas_[k, 0] + B_grid @ mb.betas_[k, 1:5] for k in range(3)]))
        except Exception:
            continue

    boot_arr = np.stack(boot_curves, axis=0)
    lo = np.percentile(boot_arr, 2.5, axis=0)
    hi = np.percentile(boot_arr, 97.5, axis=0)

    # Determine each regime's empirical support from posterior assignments on train_ds
    post_tr = best_mod.predict_posterior(train_ds, include_dropout=False)
    gamma_tr = np.vstack([p["gamma"] for p in post_tr])
    cap_tr = df.loc[df["year"] <= CUTOFF_YEAR, "log_capital_z"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    colors = ["#2b6cb0", "#dd6b20", "#2f855a"]
    labels = [
        f"Regime 1: Small-scale ($\\hat{{\\sigma}}_1^2={best_mod.dispersions_[0]:.3f}$)",
        f"Regime 2: Mid-scale ($\\hat{{\\sigma}}_2^2={best_mod.dispersions_[1]:.3f}$)",
        f"Regime 3: Large-scale ($\\hat{{\\sigma}}_3^2={best_mod.dispersions_[2]:.3f}$)",
    ]

    for k in range(3):
        in_k = gamma_tr[:, k] > 0.5
        q_lo, q_hi = (
            np.percentile(cap_tr[in_k], [2.5, 97.5])
            if np.sum(in_k) >= 10
            else (x_grid.min(), x_grid.max())
        )
        mask = (x_grid >= q_lo) & (x_grid <= q_hi)
        ax.plot(x_grid[mask], point_curves[k, mask], color=colors[k], linewidth=2.0, label=labels[k])
        ax.fill_between(x_grid[mask], lo[k, mask], hi[k, mask], color=colors[k], alpha=0.18)

    ax.set_xlabel("Standardized $\\log(\\mathrm{capital})$", fontsize=10.5)
    ax.set_ylabel("Predicted $\\log(\\mathrm{employment})$ (at mean wage & output)", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.grid(alpha=0.25)
    plt.tight_layout()

    pdf_path = os.path.join(FIG_DIR, "fig_empluk_bsplines.pdf")
    png_path = os.path.join(FIG_DIR, "fig_empluk_bsplines.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved EmplUK B-spline figure to: {pdf_path}")


def main():
    print("=== Blok B1 (Revised) — Application 3: EmplUK Panel ===")
    full_ds, df, sp_mat = load_empluk(DATA_PATH)
    train_ds, test_ds = full_ds.temporal_holdout_split(cutoff_time=CUTOFF_YEAR)
    print(
        f"Temporal Split | Train (<=1982): {train_ds.n_entities} firms ({train_ds.n_obs} obs) | "
        f"Test (1983-1984): {test_ds.n_entities} firms ({test_ds.n_obs} obs)"
    )

    models = {
        "Pooled Spline GLM (K=1)": HomogeneousUGLMHMM(n_states=1, family="gaussian").fit(train_ds),
        "Random-Intercept Gaussian LMM": RandomInterceptGaussianLMM(n_quad=25).fit(train_ds),
        "Static Finite-Mixture GLM (K=2)": UnbalancedGLMHMM(
            n_states=2, family="gaussian",
            transition_model=IdentityTransitionModel(2),
            initial_model=HomogeneousInitialModel(2),
            n_init=10, random_state=42,
        ).fit(train_ds),
        "Static Finite-Mixture GLM (K=3)": UnbalancedGLMHMM(
            n_states=3, family="gaussian",
            transition_model=IdentityTransitionModel(3),
            initial_model=HomogeneousInitialModel(3),
            n_init=10, random_state=42,
        ).fit(train_ds),
        "U-GLM-HMM Homog. (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="gaussian", n_init=10, random_state=42
        ).fit(train_ds),
        "U-GLM-HMM Homog. (K=3)": HomogeneousUGLMHMM(
            n_states=3, family="gaussian", n_init=10, random_state=42
        ).fit(train_ds),
        "U-GLM-HMM AR Diag-Ref (K=2)": AutoregressiveUGLMHMM(
            n_states=2, family="gaussian", parameterization="diagonal_reference",
            ar_transform="identity", transition_l2_reg=0.1, n_init=10, random_state=42,
        ).fit(train_ds),
        "U-GLM-HMM AR Diag-Ref (K=3)": AutoregressiveUGLMHMM(
            n_states=3, family="gaussian", parameterization="diagonal_reference",
            ar_transform="identity", transition_l2_reg=0.2, n_init=10, random_state=42,
        ).fit(train_ds),
        "U-GLM-HMM AR Extended (K=3)": AutoregressiveUGLMHMM(
            n_states=3, family="gaussian", parameterization="source_target",
            ar_transform="identity", transition_l2_reg=0.2, n_init=10, random_state=42,
        ).fit(train_ds),
    }

    rows = []
    for name, mod in models.items():
        if isinstance(mod, RandomInterceptGaussianLMM):
            ev = mod.evaluate_temporal_holdout(full_ds, cutoff_time=CUTOFF_YEAR)
        else:
            ev = eval_uglmhmm_temporal(mod, full_ds, cutoff_time=CUTOFF_YEAR)
        rows.append({
            "model": name,
            "n_params": mod.n_parameters,
            "aic": mod.aic(train_ds),
            "bic": mod.bic(train_ds),
            **ev,
        })

    comp = pd.DataFrame(rows).set_index("model")
    print("\n--- Prospective Temporal Hold-Out Comparison (1983-1984, Causal Filtering) ---")
    print(comp.round(4).to_string())
    print("\n--- LaTeX Table (EmplUK) ---")
    print(comp.to_latex(float_format="%.4f"))

    best_hom = models["U-GLM-HMM Homog. (K=3)"]
    print("\nDiagonal persistence probabilities (Homog. K=3):", np.round(np.diag(best_hom.transition_model.Q_), 4))

    plot_empluk_bsplines(best_hom, train_ds, df, sp_mat, n_boot=100)


if __name__ == "__main__":
    main()