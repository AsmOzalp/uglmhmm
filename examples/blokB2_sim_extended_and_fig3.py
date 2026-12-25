"""
Blok B2 — Extended Simulation Diagnostics & Figure 3:
1) Scenario 4 MNAR ablation (R=100, Diagonal-Reference) recording per-replication:
   - Emission beta RMSE, Dispersion phi_k RMSE (Gamma), Exit omega_k RMSE,
     Viterbi State Accuracy, and ARI.
2) Model order K-selection accuracy (K in {1, 2, 3}, true K=2) via AIC vs BIC
   for Poisson and Gamma under unbalanced Scenario 2 (R_K = 40).
3) Publication-quality Figure 3: D:/uglmhmm/figures/fig_sim_mnar_ablation.pdf
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HeterogeneousUGLMHMM,
    HomogeneousUGLMHMM,
    generate_scenario,
    state_recovery_metrics,
)

FIG_DIR = r"D:\uglmhmm\figures"
os.makedirs(FIG_DIR, exist_ok=True)


def run_mnar_ablation_detailed(families=("poisson", "gamma"), n_replications=100, n_entities=300, T_max=8):
    records = []
    summary_rows = []

    for fam in families:
        for use_exit in (True, False):
            spec = "Joint ($I_{exit}=1$)" if use_exit else "Ignoring Exit ($I_{exit}=0$)"
            beta_errs, disp_errs, omega_errs, accs, aris = [], [], [], [], []

            for r in range(n_replications):
                seed = 4000 + 100 * r + 17
                full_ds, truth = generate_scenario(
                    scenario_id=4, family=fam, n_entities=n_entities,
                    T_max=T_max, n_states=2, random_state=seed,
                )
                tr_ds, te_ds = full_ds.train_test_split_by_entity(test_size=0.25, random_state=seed)

                mod = AutoregressiveUGLMHMM(
                    n_states=2,
                    family=fam,
                    parameterization="diagonal_reference",
                    informative_dropout=use_exit,
                    n_init=2,
                    max_iter=120,
                    random_state=seed,
                ).fit(tr_ds)

                b_rmse_r = float(np.sqrt(np.mean((mod.betas_ - truth["betas"]) ** 2)))
                beta_errs.append(b_rmse_r)

                if fam == "gamma" and "dispersions" in truth:
                    d_rmse_r = float(np.sqrt(np.mean((mod.dispersions_ - truth["dispersions"]) ** 2)))
                    disp_errs.append(d_rmse_r)

                if use_exit and mod.dropout_model is not None and "dropout_omegas" in truth:
                    o_rmse_r = float(np.sqrt(np.mean((mod.dropout_model.omegas_ - truth["dropout_omegas"]) ** 2)))
                    omega_errs.append(o_rmse_r)

                pred_states = mod.predict_states(te_ds, method="viterbi")
                rec = state_recovery_metrics(te_ds, pred_states, n_states=2)
                accs.append(rec["accuracy"])
                aris.append(rec["ari"])

                records.append({
                    "family": fam.capitalize(),
                    "spec": "Joint" if use_exit else "Ignoring Exit",
                    "rep": r,
                    "beta_rmse": b_rmse_r,
                    "accuracy": rec["accuracy"],
                    "ari": rec["ari"],
                })

            summary_rows.append({
                "family": fam,
                "specification": "Joint (I_exit=1)" if use_exit else "Ignoring exit (I_exit=0)",
                "mean_beta_rmse": float(np.mean(beta_errs)),
                "disp_rmse": float(np.mean(disp_errs)) if disp_errs else np.nan,
                "exit_omega_rmse": float(np.mean(omega_errs)) if omega_errs else np.nan,
                "state_accuracy": float(np.mean(accs)),
                "state_ari": float(np.mean(aris)),
            })
            print(
                f"Done | {fam:8s} | {summary_rows[-1]['specification']:24s} | "
                f"beta_RMSE={summary_rows[-1]['mean_beta_rmse']:.4f} | "
                f"disp_RMSE={summary_rows[-1]['disp_rmse']:.4f} | "
                f"omega_RMSE={summary_rows[-1]['exit_omega_rmse']:.4f} | "
                f"ARI={summary_rows[-1]['state_ari']:.4f}"
            )

    df_rec = pd.DataFrame(records)
    df_sum = pd.DataFrame(summary_rows)
    print("\n=== Extended Scenario 4 MNAR Summary (R=100, Diagonal-Reference) ===")
    print(df_sum.round(4).to_string(index=False))
    return df_rec, df_sum


def run_k_selection_experiment(families=("poisson", "gamma"), n_replications=40, n_entities=300, T_max=8):
    print(f"\n=== Model Order Selection Accuracy (True K=2, Scenario 2, R_K={n_replications}) ===")
    rows = []
    for fam in families:
        aic_hits, bic_hits = {1: 0, 2: 0, 3: 0}, {1: 0, 2: 0, 3: 0}
        for r in range(n_replications):
            seed = 9000 + 37 * r
            ds, _ = generate_scenario(
                scenario_id=2, family=fam, n_entities=n_entities,
                T_max=T_max, n_states=2, random_state=seed,
            )
            aics, bics = {}, {}
            for K in (1, 2, 3):
                if K == 1:
                    m = HomogeneousUGLMHMM(n_states=1, family=fam).fit(ds)
                else:
                    m = HeterogeneousUGLMHMM(
                        n_states=K, family=fam, parameterization="diagonal_reference",
                        transition_l2_reg=0.05, n_init=2, max_iter=100, random_state=seed,
                    ).fit(ds)
                aics[K] = m.aic(ds)
                bics[K] = m.bic(ds)

            aic_hits[min(aics, key=aics.get)] += 1
            bic_hits[min(bics, key=bics.get)] += 1

        rows.append({
            "family": fam,
            "AIC_K1_%": 100.0 * aic_hits[1] / n_replications,
            "AIC_K2_% (True)": 100.0 * aic_hits[2] / n_replications,
            "AIC_K3_%": 100.0 * aic_hits[3] / n_replications,
            "BIC_K1_%": 100.0 * bic_hits[1] / n_replications,
            "BIC_K2_% (True)": 100.0 * bic_hits[2] / n_replications,
            "BIC_K3_%": 100.0 * bic_hits[3] / n_replications,
        })

    df_k = pd.DataFrame(rows)
    print(df_k.round(1).to_string(index=False))
    return df_k


def plot_mnar_ablation(df_rec: pd.DataFrame):
    """Generate Figure 3: 2x3 paired boxplots comparing Joint vs Ignoring Exit (R=100)."""
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.8))
    metrics = [
        ("beta_rmse", "Emission $\\mathrm{RMSE}(\\hat{\\boldsymbol{\\beta}})$"),
        ("accuracy", "Viterbi State Accuracy"),
        ("ari", "Adjusted Rand Index (ARI)"),
    ]
    families = ["Poisson", "Gamma"]
    colors = ["#2b6cb0", "#a0aec0"]

    for row, fam in enumerate(families):
        sub = df_rec[df_rec["family"] == fam]
        for col, (mcol, mlabel) in enumerate(metrics):
            ax = axes[row, col]
            g_joint = sub[sub["spec"] == "Joint"][mcol].to_numpy()
            g_ign = sub[sub["spec"] == "Ignoring Exit"][mcol].to_numpy()

            bp = ax.boxplot(
                [g_joint, g_ign],
                positions=[1, 2],
                widths=0.52,
                patch_artist=True,
                showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#1a202c", markersize=5),
                medianprops=dict(color="#1a202c", linewidth=1.6),
            )
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.82)

            ax.set_xticks([1, 2])
            ax.set_xticklabels(["Joint\n($\\mathbb{I}_{\\mathrm{exit}}=1$)", "Ignoring Exit\n($\\mathbb{I}_{\\mathrm{exit}}=0$)"], fontsize=9)
            if row == 0:
                ax.set_title(mlabel, fontsize=10, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{fam} Emissions", fontsize=10, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)

    plt.suptitle("Scenario 4 (MNAR Informative Exit) Ablation Across $R = 100$ Monte Carlo Replications", fontsize=11, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    pdf_path = os.path.join(FIG_DIR, "fig_sim_mnar_ablation.pdf")
    png_path = os.path.join(FIG_DIR, "fig_sim_mnar_ablation.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Figure 3 to: {pdf_path}")


if __name__ == "__main__":
    df_rec, df_sum = run_mnar_ablation_detailed(families=("poisson", "gamma"), n_replications=100)
    plot_mnar_ablation(df_rec)
    df_k = run_k_selection_experiment(families=("poisson", "gamma"), n_replications=40)