"""
Blok C (Final) — Comprehensive Simulation Extensions for AStA Revision:
1) Scenario 4 MNAR Ablation (R=100, Poisson & Gamma) decomposing Fit Effect vs.
   Decoding Effect into 3 rows with paired Monte Carlo Standard Errors (MCSE):
     (a) Joint fit (I_exit=1), Viterbi decoding WITH exit (include_dropout=True)
     (b) Joint fit (I_exit=1), Viterbi decoding WITHOUT exit (include_dropout=False)
     (c) Ignoring-exit fit (I_exit=0), Viterbi decoding WITHOUT exit
   + updated 3-box Figure 3 (figures/fig_sim_mnar_ablation.pdf).
2) K=3 Unbalanced Gamma Panel (R=50) comparing Diagonal-Reference vs. Extended under:
     - DGP-A: Well-specified Diagonal-Reference (shared switching slope delta_l)
     - DGP-B: Target-dependent Extended DGP (opposite directional slopes delta_{l,k})
3) Model-order K-selection accuracy (true K=2, Scenario 2, R_K=100) via AIC,
   BIC(log N), and BIC(log M).
4) Entity-level cluster bootstrap 95% empirical coverage (Gamma, Scenario 2).
"""

import os
import sys
import inspect

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(ROOT_DIR))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HeterogeneousUGLMHMM,
    HomogeneousUGLMHMM,
    PanelDataset,
    PanelSequence,
    generate_scenario,
    state_recovery_metrics,
)

FIG_DIR = os.path.join(ROOT_DIR, "figures")
OUT_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


# =========================================================================
# 1) SCENARIO 4 MNAR ABLATION: FIT EFFECT vs. DECODING EFFECT (R=100)
# =========================================================================
def run_mnar_fit_vs_decoding(
    families=("poisson", "gamma"),
    n_replications=100,
    n_entities=300,
    T_max=8,
):
    print(f"=== 1) Scenario 4 MNAR Fit vs. Decoding Decomposition (R={n_replications}) ===")
    records = []
    summary_rows = []
    paired_rows = []

    for fam in families:
        b_j, b_i = [], []
        d_j, d_i = [], []
        o_j = []
        acc_j_with, acc_j_no, acc_i_no = [], [], []
        ari_j_with, ari_j_no, ari_i_no = [], [], []

        for r in range(n_replications):
            seed = 4000 + 100 * r + 17
            full_ds, truth = generate_scenario(
                scenario_id=4, family=fam, n_entities=n_entities,
                T_max=T_max, n_states=2, random_state=seed,
            )
            tr_ds, te_ds = full_ds.train_test_split_by_entity(test_size=0.25, random_state=seed)

            m_joint = AutoregressiveUGLMHMM(
                n_states=2, family=fam, parameterization="diagonal_reference",
                informative_dropout=True, n_init=2, max_iter=120, random_state=seed,
            ).fit(tr_ds)

            m_ign = AutoregressiveUGLMHMM(
                n_states=2, family=fam, parameterization="diagonal_reference",
                informative_dropout=False, n_init=2, max_iter=120, random_state=seed,
            ).fit(tr_ds)

            rb_j = float(np.sqrt(np.mean((m_joint.betas_ - truth["betas"]) ** 2)))
            rb_i = float(np.sqrt(np.mean((m_ign.betas_ - truth["betas"]) ** 2)))
            b_j.append(rb_j)
            b_i.append(rb_i)

            if fam == "gamma" and "dispersions" in truth:
                d_j.append(float(np.sqrt(np.mean((m_joint.dispersions_ - truth["dispersions"]) ** 2))))
                d_i.append(float(np.sqrt(np.mean((m_ign.dispersions_ - truth["dispersions"]) ** 2))))
            if m_joint.dropout_model is not None and "dropout_omegas" in truth:
                o_j.append(float(np.sqrt(np.mean((m_joint.dropout_model.omegas_ - truth["dropout_omegas"]) ** 2))))

            # Decode test set under all three regimes
            s_jw = state_recovery_metrics(te_ds, m_joint.predict_states(te_ds, method="viterbi", include_dropout=True), n_states=2)
            s_jn = state_recovery_metrics(te_ds, m_joint.predict_states(te_ds, method="viterbi", include_dropout=False), n_states=2)
            s_in = state_recovery_metrics(te_ds, m_ign.predict_states(te_ds, method="viterbi", include_dropout=False), n_states=2)

            acc_j_with.append(s_jw["accuracy"])
            acc_j_no.append(s_jn["accuracy"])
            acc_i_no.append(s_in["accuracy"])
            ari_j_with.append(s_jw["ari"])
            ari_j_no.append(s_jn["ari"])
            ari_i_no.append(s_in["ari"])

            for label, rb, acc, ari in (
                ("Joint (decode w/ exit)", rb_j, s_jw["accuracy"], s_jw["ari"]),
                ("Joint (decode em. only)", rb_j, s_jn["accuracy"], s_jn["ari"]),
                ("Ignoring exit", rb_i, s_in["accuracy"], s_in["ari"]),
            ):
                records.append({
                    "family": fam.capitalize(),
                    "spec": label,
                    "rep": r,
                    "beta_rmse": rb,
                    "accuracy": acc,
                    "ari": ari,
                })

        def _mean_mcse(arr):
            a = np.asarray(arr, dtype=float)
            return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))

        for label, b_arr, d_arr, o_arr, acc_arr, ari_arr in (
            ("Joint fit, decode w/ exit", b_j, d_j, o_j, acc_j_with, ari_j_with),
            ("Joint fit, decode em. only", b_j, d_j, o_j, acc_j_no, ari_j_no),
            ("Ignoring exit fit", b_i, d_i, [], acc_i_no, ari_i_no),
        ):
            bm, bs = _mean_mcse(b_arr)
            dm, ds = _mean_mcse(d_arr) if d_arr else (np.nan, np.nan)
            om, os_ = _mean_mcse(o_arr) if o_arr else (np.nan, np.nan)
            am, as_ = _mean_mcse(acc_arr)
            rm, rs = _mean_mcse(ari_arr)
            summary_rows.append({
                "family": fam,
                "regime": label,
                "beta_RMSE": bm, "beta_MCSE": bs,
                "disp_RMSE": dm, "disp_MCSE": ds,
                "omega_RMSE": om, "omega_MCSE": os_,
                "Acc": am, "Acc_MCSE": as_,
                "ARI": rm, "ARI_MCSE": rs,
            })

        # Paired decomposition: Fit effect (Joint-emOnly - Ign) & Decoding effect (Joint-wExit - Joint-emOnly)
        diff_beta = np.asarray(b_j) - np.asarray(b_i)
        diff_acc_fit = np.asarray(acc_j_no) - np.asarray(acc_i_no)
        diff_ari_fit = np.asarray(ari_j_no) - np.asarray(ari_i_no)
        diff_acc_dec = np.asarray(acc_j_with) - np.asarray(acc_j_no)
        diff_ari_dec = np.asarray(ari_j_with) - np.asarray(ari_j_no)

        for cname, arr in (
            ("Fit effect: Delta beta_RMSE (Joint - Ign)", diff_beta),
            ("Fit effect: Delta Acc (Joint_noDec - Ign)", diff_acc_fit),
            ("Fit effect: Delta ARI (Joint_noDec - Ign)", diff_ari_fit),
            ("Decoding effect: Delta Acc (wExit - noExit)", diff_acc_dec),
            ("Decoding effect: Delta ARI (wExit - noExit)", diff_ari_dec),
        ):
            m, se = _mean_mcse(arr)
            paired_rows.append({"family": fam, "contrast": cname, "mean_diff": m, "MCSE": se, "t_stat": m / max(se, 1e-12)})

    df_sum = pd.DataFrame(summary_rows)
    df_pair = pd.DataFrame(paired_rows)
    df_rec = pd.DataFrame(records)

    print("\n--- MNAR 3-Row Summary (Mean & MCSE) ---")
    print(df_sum.round(4).to_string(index=False))
    print("\n--- Paired Fit vs. Decoding Contrasts ---")
    print(df_pair.round(4).to_string(index=False))

    df_sum.to_csv(os.path.join(OUT_DIR, "sim_mnar_fit_vs_decoding.csv"), index=False)
    df_pair.to_csv(os.path.join(OUT_DIR, "sim_mnar_paired_contrasts.csv"), index=False)
    return df_rec, df_sum, df_pair


def plot_mnar_3box(df_rec: pd.DataFrame):
    """Updated Figure 3: 2x3 boxplots separating Fit Effect from Decoding Effect."""
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 5.8))
    families = ["Poisson", "Gamma"]
    colors = ["#2b6cb0", "#63b3ed", "#a0aec0"]

    for row, fam in enumerate(families):
        sub = df_rec[df_rec["family"] == fam]

        # Col 0: Emission beta RMSE (2 unique fits: Joint vs Ignoring Exit)
        ax0 = axes[row, 0]
        g_j = sub[sub["spec"] == "Joint (decode w/ exit)"]["beta_rmse"].to_numpy()
        g_i = sub[sub["spec"] == "Ignoring exit"]["beta_rmse"].to_numpy()
        bp0 = ax0.boxplot(
            [g_j, g_i], positions=[1, 2], widths=0.5, patch_artist=True,
            showmeans=True,
            meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#1a202c", markersize=5),
            medianprops=dict(color="#1a202c", linewidth=1.6),
        )
        for patch, c in zip(bp0["boxes"], [colors[0], colors[2]]):
            patch.set_facecolor(c)
            patch.set_alpha(0.85)
        ax0.set_xticks([1, 2])
        ax0.set_xticklabels(["Joint Fit\n($\\mathbb{I}_{\\mathrm{exit}}=1$)", "Ignoring Exit\n($\\mathbb{I}_{\\mathrm{exit}}=0$)"], fontsize=8.5)
        if row == 0:
            ax0.set_title("Emission $\\mathrm{RMSE}(\\hat{\\boldsymbol{\\beta}})$", fontsize=10, fontweight="bold")
        ax0.set_ylabel(f"{fam} Emissions", fontsize=10, fontweight="bold")
        ax0.grid(axis="y", alpha=0.25)

        # Col 1 & 2: Accuracy & ARI (3 regimes: Joint+ExitDec, Joint+EmOnly, Ignoring)
        for col, (mcol, mtitle) in enumerate([("accuracy", "Viterbi State Accuracy"), ("ari", "Adjusted Rand Index (ARI)")], start=1):
            ax = axes[row, col]
            g1 = sub[sub["spec"] == "Joint (decode w/ exit)"][mcol].to_numpy()
            g2 = sub[sub["spec"] == "Joint (decode em. only)"][mcol].to_numpy()
            g3 = sub[sub["spec"] == "Ignoring exit"][mcol].to_numpy()

            bp = ax.boxplot(
                [g1, g2, g3], positions=[1, 2, 3], widths=0.52, patch_artist=True,
                showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#1a202c", markersize=4.5),
                medianprops=dict(color="#1a202c", linewidth=1.6),
            )
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.85)
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(["Joint\n(w/ exit)", "Joint\n(em. only)", "Ignoring\nexit"], fontsize=8.5)
            if row == 0:
                ax.set_title(mtitle, fontsize=10, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    pdf_path = os.path.join(FIG_DIR, "fig_sim_mnar_ablation.pdf")
    png_path = os.path.join(FIG_DIR, "fig_sim_mnar_ablation.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved updated 3-box Figure 3 to: {pdf_path}")


# =========================================================================
# 2) K=3 UNBALANCED GAMMA SIMULATION: WELL-SPECIFIED vs. MISSPECIFIED DGP
# =========================================================================
def simulate_k3_gamma_panel(dgp_type="diag_ref", n_entities=300, T_max=8, random_state=42):
    """
    Simulate an unbalanced K=3 Gamma panel:
      - dgp_type == "diag_ref": shared off-diagonal switching slope delta_l (well-specified Diag-Ref)
      - dgp_type == "extended": opposite directional target slopes delta_{l,k} (misspecified Diag-Ref)
    """
    rng = np.random.default_rng(random_state)
    K = 3
    betas = np.array([
        [0.0, 0.25, -0.35],
        [1.1, 0.45, -0.10],
        [2.3, 0.65,  0.25],
    ], dtype=float)
    disps = np.array([0.15, 0.25, 0.40], dtype=float)

    a_true = np.array([
        [-1.6, -2.6],   # from state 0 -> off-diag targets (1, 2)
        [-1.6, -1.6],   # from state 1 -> off-diag targets (0, 2)
        [-2.6, -1.6],   # from state 2 -> off-diag targets (0, 1)
    ], dtype=float)

    if dgp_type == "diag_ref":
        delta_shared = np.array([[0.70], [0.60], [-0.70]], dtype=float)
        delta_off = np.repeat(delta_shared, 2, axis=1)  # (3, 2)
    else:
        # Target-dependent directional slopes: z pushes toward higher states & suppresses downward moves
        delta_shared = None
        delta_off = np.array([
            [ 0.20,  1.20],   # from 0: z strongly favors jump to 2 over 1
            [-1.10,  1.10],   # from 1: z strongly favors 1->2 and suppresses 1->0
            [-1.20, -0.20],   # from 2: z suppresses 2->0 much more than 2->1
        ], dtype=float)

    seqs = []
    for i in range(n_entities):
        a_i = int(rng.integers(0, 3))
        T_i = int(rng.integers(1, T_max - a_i + 1))
        X = np.column_stack([np.ones(T_i), rng.normal(0, 1, size=(T_i, 2))])
        Z = X[:, 1:2].copy()

        states = np.empty(T_i, dtype=int)
        states[0] = int(rng.choice(K, p=[0.40, 0.35, 0.25]))
        for t in range(1, T_i):
            l = states[t - 1]
            off = [k for k in range(K) if k != l]
            eta = np.zeros(K)
            eta[off] = a_true[l] + Z[t, 0] * delta_off[l]
            probs = np.exp(eta - logsumexp(eta))
            states[t] = int(rng.choice(K, p=probs))

        y = np.empty(T_i, dtype=float)
        for t in range(T_i):
            k = states[t]
            mu = float(np.exp(X[t] @ betas[k]))
            shape = 1.0 / disps[k]
            y[t] = rng.gamma(shape=shape, scale=mu / shape)

        ps_params = inspect.signature(PanelSequence.__init__).parameters
        kwargs_ps = {
            "entity_id": i,
            "y": y,
            "X": X,
            "X_trans": Z,
            "time": np.arange(a_i, a_i + T_i, dtype=float),
        }
        for cand in ("states", "true_states", "latent_states", "hidden_states"):
            if cand in ps_params:
                kwargs_ps[cand] = states
                break
        seqs.append(PanelSequence(**kwargs_ps))

    ds = PanelDataset(seqs, feature_names_emit=["intercept", "x1", "x2"], feature_names_trans=["x1"])
    truth = {"betas": betas, "dispersions": disps, "a_true": a_true, "delta_shared": delta_shared}
    return ds, truth


def run_k3_diagref_vs_extended(n_replications=50):
    print(f"\n=== 2) K=3 Unbalanced Gamma Panel: Diag-Ref vs. Extended (R={n_replications}) ===")
    rows = []
    for dgp_type in ("diag_ref", "extended"):
        for param in ("diagonal_reference", "source_target"):
            b_err, d_err, a_err, slp_err, aics, bics, oos_lls, aris = [], [], [], [], [], [], [], []
            for r in range(n_replications):
                seed = (7000 if dgp_type == "diag_ref" else 8000) + 31 * r
                ds, truth = simulate_k3_gamma_panel(dgp_type=dgp_type, n_entities=300, T_max=8, random_state=seed)
                tr, te = ds.train_test_split_by_entity(test_size=0.25, random_state=seed)

                mod = HeterogeneousUGLMHMM(
                    n_states=3, family="gamma", parameterization=param,
                    transition_l2_reg=0.05, n_init=2, max_iter=120, random_state=seed,
                ).fit(tr)

                b_err.append(float(np.sqrt(np.mean((mod.betas_ - truth["betas"]) ** 2))))
                d_err.append(float(np.sqrt(np.mean((mod.dispersions_ - truth["dispersions"]) ** 2))))
                if dgp_type == "diag_ref" and param == "diagonal_reference":
                    a_err.append(float(np.sqrt(np.mean((mod.transition_model.intercepts_ - truth["a_true"]) ** 2))))
                    slp_err.append(float(np.sqrt(np.mean((mod.transition_model.slopes_ - truth["delta_shared"]) ** 2))))
                aics.append(mod.aic(tr))
                bics.append(mod.bic(tr))
                oos_lls.append(mod.score(te, include_dropout=False) / te.n_obs)
                aris.append(state_recovery_metrics(te, mod.predict_states(te, method="viterbi"), n_states=3)["ari"])

            rows.append({
                "true_DGP": "DGP-A (Diag-Ref)" if dgp_type == "diag_ref" else "DGP-B (Target-Dep.)",
                "fitted_model": "Diag-Ref" if param == "diagonal_reference" else "Extended",
                "n_params": mod.n_parameters,
                "beta_RMSE": float(np.mean(b_err)),
                "disp_RMSE": float(np.mean(d_err)),
                "a_lk_RMSE": float(np.mean(a_err)) if a_err else np.nan,
                "delta_RMSE": float(np.mean(slp_err)) if slp_err else np.nan,
                "mean_AIC": float(np.mean(aics)),
                "mean_BIC": float(np.mean(bics)),
                "OOS_LL_obs": float(np.mean(oos_lls)),
                "mean_ARI": float(np.mean(aris)),
            })

    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    df.to_csv(os.path.join(OUT_DIR, "sim_k3_diagref_vs_extended.csv"), index=False)
    return df


# =========================================================================
# 3) MODEL ORDER SELECTION ACCURACY (R_K = 100, AIC / BIC_N / BIC_M)
# =========================================================================
def run_k_selection_r100(n_replications=100):
    print(f"\n=== 3) Model Order Selection Accuracy (True K=2, Scenario 2, R_K={n_replications}) ===")
    rows = []
    for fam in ("poisson", "gamma"):
        aic_h = {1: 0, 2: 0, 3: 0}
        bic_n_h = {1: 0, 2: 0, 3: 0}
        bic_m_h = {1: 0, 2: 0, 3: 0}
        for r in range(n_replications):
            seed = 9000 + 37 * r
            ds, _ = generate_scenario(scenario_id=2, family=fam, n_entities=300, T_max=8, n_states=2, random_state=seed)
            aics, bic_ns, bic_ms = {}, {}, {}
            for K in (1, 2, 3):
                m = (
                    HomogeneousUGLMHMM(n_states=1, family=fam).fit(ds)
                    if K == 1
                    else HeterogeneousUGLMHMM(
                        n_states=K, family=fam, parameterization="diagonal_reference",
                        transition_l2_reg=0.05, n_init=2, max_iter=100, random_state=seed,
                    ).fit(ds)
                )
                ll = m.score(ds)
                nu = m.n_parameters
                aics[K] = -2.0 * ll + 2.0 * nu
                bic_ns[K] = -2.0 * ll + nu * np.log(ds.n_obs)
                bic_ms[K] = -2.0 * ll + nu * np.log(ds.n_entities)

            aic_h[min(aics, key=aics.get)] += 1
            bic_n_h[min(bic_ns, key=bic_ns.get)] += 1
            bic_m_h[min(bic_ms, key=bic_ms.get)] += 1

        rows.append({
            "family": fam,
            "AIC_K1_%": 100.0 * aic_h[1] / n_replications,
            "AIC_K2_%": 100.0 * aic_h[2] / n_replications,
            "AIC_K3_%": 100.0 * aic_h[3] / n_replications,
            "BIC_N_K2_%": 100.0 * bic_n_h[2] / n_replications,
            "BIC_M_K2_%": 100.0 * bic_m_h[2] / n_replications,
        })
    df = pd.DataFrame(rows)
    print(df.round(1).to_string(index=False))
    df.to_csv(os.path.join(OUT_DIR, "sim_k_selection_R100.csv"), index=False)
    return df


# =========================================================================
# 4) CLUSTER BOOTSTRAP 95% EMPIRICAL COVERAGE (GAMMA, SCENARIO 2)
# =========================================================================
def run_bootstrap_coverage(n_rep_cov=40, n_boot=80):
    print(f"\n=== 4) Cluster Bootstrap 95% Empirical Coverage (Gamma, Scenario 2, R={n_rep_cov}, B={n_boot}) ===")
    covered_beta = []
    covered_disp = []
    for r in range(n_rep_cov):
        seed = 6000 + 23 * r
        ds, truth = generate_scenario(scenario_id=2, family="gamma", n_entities=300, T_max=8, n_states=2, random_state=seed)
        rng = np.random.default_rng(seed + 999)
        M = ds.n_entities
        b_samples, d_samples = [], []
        for b in range(n_boot):
            idx = rng.integers(0, M, size=M)
            b_ds = PanelDataset(
                [ds.sequences[i] for i in idx],
                feature_names_emit=ds.feature_names_emit,
                feature_names_trans=ds.feature_names_trans,
            )
            try:
                mb = HeterogeneousUGLMHMM(
                    n_states=2, family="gamma", parameterization="diagonal_reference",
                    n_init=1, max_iter=80, tol=1e-5, random_state=seed + b,
                ).fit(b_ds)
                b_samples.append(mb.betas_.copy())
                d_samples.append(mb.dispersions_.copy())
            except Exception:
                continue
        b_arr = np.stack(b_samples, axis=0)
        d_arr = np.stack(d_samples, axis=0)
        lo_b, hi_b = np.percentile(b_arr, [2.5, 97.5], axis=0)
        lo_d, hi_d = np.percentile(d_arr, [2.5, 97.5], axis=0)
        covered_beta.append((truth["betas"] >= lo_b) & (truth["betas"] <= hi_b))
        covered_disp.append((truth["dispersions"] >= lo_d) & (truth["dispersions"] <= hi_d))
        if (r + 1) % 10 == 0:
            print(f"  Coverage progress: {r + 1}/{n_rep_cov}")

    cov_b = 100.0 * float(np.mean(covered_beta))
    cov_d = 100.0 * float(np.mean(covered_disp))
    per_param_b = 100.0 * np.mean(covered_beta, axis=0)
    print(f"Overall 95% Percentile Bootstrap Coverage | Emission beta: {cov_b:.1f}% | Dispersion phi: {cov_d:.1f}%")
    print("Per-parameter beta coverage (%):\n", np.round(per_param_b, 1))

    df_cov = pd.DataFrame([{"beta_coverage_%": cov_b, "disp_coverage_%": cov_d, "R": n_rep_cov, "B": n_boot}])
    df_cov.to_csv(os.path.join(OUT_DIR, "sim_bootstrap_coverage.csv"), index=False)
    return df_cov


if __name__ == "__main__":
    #df_rec, df_sum, df_pair = run_mnar_fit_vs_decoding(families=("poisson", "gamma"), n_replications=100)
    #plot_mnar_3box(df_rec)
    run_k3_diagref_vs_extended(n_replications=50)
    run_k_selection_r100(n_replications=100)
    run_bootstrap_coverage(n_rep_cov=40, n_boot=80)