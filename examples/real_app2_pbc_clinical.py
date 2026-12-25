"""
Real-Data Application 2 (Biostatistics):
Mayo Clinic Primary Biliary Cirrhosis Sequential Dataset (survival::pbcseq).
- 312 patients with highly irregular clinical visit intervals Delta_{i,t} (in years)
- Right-skewed positive serum bilirubin (Gamma U-GLM-HMM) and log-bilirubin (Gaussian)
- Informative clinical exit (death / liver transplant) via InformativeDropoutModel
- Direct comparison of ignoring vs modeling irregular time gaps log(Delta_{i,t}).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HeterogeneousUGLMHMM,
    HomogeneousUGLMHMM,
    PanelDataset,
    compare_models,
)

PBCSEQ_URL = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/pbcseq.csv"
)


def _std(s: pd.Series) -> pd.Series:
    sd = float(s.std())
    return (s - float(s.mean())) / (sd if sd > 1e-12 else 1.0)


def load_pbcseq(local_csv: str | None = None) -> tuple[PanelDataset, PanelDataset]:
    src = local_csv if (local_csv and os.path.exists(local_csv)) else PBCSEQ_URL
    df = pd.read_csv(src)

    # Clean & sort longitudinally per patient
    df = df.dropna(subset=["id", "day", "bili", "age", "sex", "albumin", "protime", "status"]).copy()
    df["time_years"] = df["day"].astype(float) / 365.25
    df = df.sort_values(["id", "time_years"]).drop_duplicates(subset=["id", "time_years"], keep="last")
    df = df[df["bili"] > 0].copy()

    # Construct informative exit indicator D_{i,t}: 1 at final visit if death or transplant (status in {1, 2})
    is_last = df.groupby("id").cumcount(ascending=False) == 0
    df["clinical_exit"] = (is_last & (df["status"].isin([1, 2]))).astype(float)

    # Covariates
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
        df=df,
        id_col="id",
        time_col="time_years",
        y_col="bili",
        emit_cols=emit_cols,
        trans_cols=trans_cols,
        dropout_col="clinical_exit",
        dropout_cov_cols=drop_cols,
    )

    gauss_ds = PanelDataset.from_dataframe(
        df=df,
        id_col="id",
        time_col="time_years",
        y_col="log_bili",
        emit_cols=emit_cols,
        trans_cols=trans_cols,
        dropout_col="clinical_exit",
        dropout_cov_cols=drop_cols,
    )
    return gamma_ds, gauss_ds


def main():
    print("=== Real Application 2: Mayo Clinic PBC Longitudinal Clinical Panel ===")
    gamma_ds, gauss_ds = load_pbcseq(local_csv=r"D:\uglmhmm\data\pbcseq.csv")
    print("Panel summary:", gamma_ds.summary())

    # Inspect irregular visit gaps
    gaps = np.concatenate([s.delta_t for s in gamma_ds if s.length > 1])
    print(
        f"Inter-visit gaps (years): min={gaps.min():.3f}, "
        f"median={np.median(gaps):.3f}, mean={gaps.mean():.3f}, max={gaps.max():.3f}"
    )

    # 1. Gamma U-GLM-HMM on raw right-skewed serum bilirubin
    tr_g, te_g = gamma_ds.train_test_split_by_entity(test_size=0.25, random_state=2026)

    gamma_models = {
        "Gamma_GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1, family="gamma", informative_dropout=True
        ).fit(tr_g),
        "Gamma_Homog (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="gamma", informative_dropout=True, n_init=4, random_state=42
        ).fit(tr_g),
        "Gamma_Het_LogGap (K=2)": HeterogeneousUGLMHMM(
            n_states=2,
            family="gamma",
            parameterization="source_shared",
            include_log_delta_t=True,
            informative_dropout=True,
            transition_l2_reg=0.1,
            n_init=4,
            random_state=42,
        ).fit(tr_g),
        "Gamma_AR_LogGap (K=2)": AutoregressiveUGLMHMM(
            n_states=2,
            family="gamma",
            parameterization="source_shared",
            ar_transform="log1p",
            include_log_delta_t=True,
            informative_dropout=True,
            transition_l2_reg=0.1,
            n_init=4,
            random_state=42,
        ).fit(tr_g),
        "Gamma_Het_LogGap (K=3)": HeterogeneousUGLMHMM(
            n_states=3,
            family="gamma",
            parameterization="source_shared",
            include_log_delta_t=True,
            informative_dropout=True,
            transition_l2_reg=0.2,
            n_init=4,
            random_state=42,
        ).fit(tr_g),
    }

    comp_g = compare_models(gamma_models, tr_g, te_g, predict_mode="predicted")
    cols = ["n_params", "aic", "bic", "oos_loglik_per_obs", "mean_deviance", "rmse", "mae"]
    print("\n--- Gamma Serum Bilirubin Comparison (with Informative Clinical Exit) ---")
    print(comp_g[cols].round(4).to_string())
    print("\n--- LaTeX Table (Gamma PBC) ---")
    print(comp_g[cols].to_latex(float_format="%.4f"))

    best_g = gamma_models["Gamma_Het_LogGap (K=3)"]
    print("\n--- State-Specific Gamma Bilirubin Regimes (Best Model: K=3) ---")
    print(best_g.emission_table().round(4))
    print("\n--- Clinical Exit (Death/Transplant) Logistic Coefficients (K=3) ---")
    print(best_g.dropout_model.summary_table().round(4))
    print("\n--- Transition Odds Ratios including log_delta_t (K=3) ---")
    print(best_g.transition_model.odds_ratios().to_string(index=False))
    print(
        "\nExpected Sojourn Durations (visits) at z=0:",
        np.round(best_g.expected_state_durations(), 3),
    )

    # 2. Gaussian U-GLM-HMM on log(bilirubin) for direct comparison with Gaussian HMM literature
    tr_n, te_n = gauss_ds.train_test_split_by_entity(test_size=0.25, random_state=2026)
    gauss_models = {
        "Gaussian_GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1, family="gaussian", informative_dropout=True
        ).fit(tr_n),
        "Gaussian_Homog (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="gaussian", informative_dropout=True, n_init=4, random_state=42
        ).fit(tr_n),
        "Gaussian_Het_LogGap (K=3)": HeterogeneousUGLMHMM(
            n_states=3,
            family="gaussian",
            parameterization="source_shared",
            include_log_delta_t=True,
            informative_dropout=True,
            transition_l2_reg=0.2,
            n_init=4,
            random_state=42,
        ).fit(tr_n),
    }
    comp_n = compare_models(gauss_models, tr_n, te_n, predict_mode="predicted")
    print("\n--- Gaussian log(Bilirubin) Comparison ---")
    print(comp_n[cols].round(4).to_string())


if __name__ == "__main__":
    main()