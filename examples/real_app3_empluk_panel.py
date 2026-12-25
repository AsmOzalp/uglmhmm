"""
Real-Data Application 3 (Econometrics / Corporate Panel):
Arellano & Bond (1991) UK Firm Employment Panel (plm::EmplUK).
- 140 UK firms, 1,031 firm-year observations, unbalanced T_i in {7, 8, 9}
- Gaussian U-GLM-HMM on log(employment) with interpretable B-spline effect for log(capital)
- Forward-looking temporal hold-out split (train: year <= 1982, test: year > 1982)
- Benchmarks: Pooled Spline GLM, U-GLM-HMM (Homog, Het, AR), and MLP/DNN.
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
    bspline_basis,
    compare_models,
)

EMPLUK_URL = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/plm/EmplUK.csv"
)


def _std(s: pd.Series) -> pd.Series:
    sd = float(s.std())
    return (s - float(s.mean())) / (sd if sd > 1e-12 else 1.0)


def load_empluk(local_csv: str | None = None) -> PanelDataset:
    src = local_csv if (local_csv and os.path.exists(local_csv)) else EMPLUK_URL
    df = pd.read_csv(src)

    df = df.dropna(subset=["firm", "year", "emp", "wage", "capital", "output"]).copy()
    df = df[(df["emp"] > 0) & (df["wage"] > 0) & (df["capital"] > 0) & (df["output"] > 0)].copy()
    df = df.sort_values(["firm", "year"]).drop_duplicates(subset=["firm", "year"], keep="last")

    df["log_emp"] = np.log(df["emp"].astype(float))
    df["log_wage_z"] = _std(np.log(df["wage"].astype(float)))
    df["log_capital_z"] = _std(np.log(df["capital"].astype(float)))
    df["log_output_z"] = _std(np.log(df["output"].astype(float)))

    # Interpretable B-spline basis for nonlinear capital elasticity
    sp_mat, sp_names = bspline_basis(df["log_capital_z"].to_numpy(), df=4, degree=3)
    for j, name in enumerate(sp_names):
        df[f"cap_{name}"] = sp_mat[:, j]

    emit_cols = [f"cap_{name}" for name in sp_names] + ["log_wage_z", "log_output_z"]
    trans_cols = ["log_wage_z", "log_output_z"]

    return PanelDataset.from_dataframe(
        df=df,
        id_col="firm",
        time_col="year",
        y_col="log_emp",
        emit_cols=emit_cols,
        trans_cols=trans_cols,
    )


def run_mlp_baseline(train_ds: PanelDataset, test_ds: PanelDataset, family):
    try:
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return None

    y_tr, X_tr, _, w_tr, _ = train_ds.stacked_emission_arrays()
    y_te, X_te, _, w_te, _ = test_ds.stacked_emission_arrays()

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr[:, 1:])
    X_te_s = scaler.transform(X_te[:, 1:])

    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=1e-2,
        max_iter=500,
        random_state=42,
    )
    mlp.fit(X_tr_s, y_tr)
    pred = mlp.predict(X_te_s)
    return {
        "mean_deviance": family.deviance(y_te, pred, weights=w_te) / np.sum(w_te),
        "rmse": float(np.sqrt(np.mean((y_te - pred) ** 2))),
        "mae": float(np.mean(np.abs(y_te - pred))),
    }


def main():
    print("=== Real Application 3: Arellano & Bond UK Firm Panel (EmplUK) ===")
    dataset = load_empluk(local_csv=r"D:\uglmhmm\data\EmplUK.csv")
    print("Panel summary:", dataset.summary())

    # Forward-looking temporal hold-out: train on 1976-1982, forecast 1983-1984
    train_ds, test_ds = dataset.temporal_holdout_split(cutoff_time=1982.0)
    print(
        f"Temporal Split | Train: {train_ds.n_entities} firms ({train_ds.n_obs} obs) | "
        f"Test: {test_ds.n_entities} firms ({test_ds.n_obs} obs)"
    )

    models = {
        "Spline_GLM (K=1)": HomogeneousUGLMHMM(n_states=1, family="gaussian").fit(train_ds),
        "U-GLM-HMM_Homog (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="gaussian", n_init=5, random_state=42
        ).fit(train_ds),
        "U-GLM-HMM_Homog (K=3)": HomogeneousUGLMHMM(
            n_states=3, family="gaussian", n_init=5, random_state=42
        ).fit(train_ds),
        "U-GLM-HMM_AR_Basic (K=2)": AutoregressiveUGLMHMM(
            n_states=2,
            family="gaussian",
            parameterization="source_shared",
            ar_transform="identity",
            transition_l2_reg=0.1,
            n_init=5,
            random_state=42,
        ).fit(train_ds),
        "U-GLM-HMM_AR_Basic (K=3)": AutoregressiveUGLMHMM(
            n_states=3,
            family="gaussian",
            parameterization="source_shared",
            ar_transform="identity",
            transition_l2_reg=0.2,
            n_init=5,
            random_state=42,
        ).fit(train_ds),
    }

    comp = compare_models(models, train_ds, test_ds, predict_mode="predicted")
    cols = ["n_params", "aic", "bic", "oos_loglik_per_obs", "mean_deviance", "rmse", "mae"]
    print("\n--- Temporal Hold-Out Forecast Comparison (EmplUK) ---")
    print(comp[cols].round(4).to_string())
    print("\n--- LaTeX Table (EmplUK) ---")
    print(comp[cols].to_latex(float_format="%.4f"))

    mlp_res = run_mlp_baseline(train_ds, test_ds, models["Spline_GLM (K=1)"].family)
    if mlp_res:
        print("\n--- MLP/DNN Temporal Hold-Out Baseline ---")
        print({k: round(v, 4) for k, v in mlp_res.items()})

    best_name = comp["bic"].idxmin()
    best_mod = models[best_name]
    print(f"\nBest model by BIC: {best_name}")
    print("\n--- Regime-Specific Spline GLM & Variance Estimates ---")
    print(best_mod.emission_table().round(4))
    if hasattr(best_mod.transition_model, "odds_ratios"):
        print("\n--- Transition Odds Ratios ---")
        print(best_mod.transition_model.odds_ratios().to_string(index=False))
    print("\nExpected Sojourn Durations (years) at z=0:", np.round(best_mod.expected_state_durations(), 3))


if __name__ == "__main__":
    main()