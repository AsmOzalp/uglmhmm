"""
Real-Data Application 1 (Actuarial Science):
Unbalanced Motor Insurance Panel (data_ex.csv — 40,284 policies, 122,935 obs).
- Policy-level proportional stratified sampling for fast preliminary analysis
  (set SAMPLE_POLICIES = None for the full 40,284-policy final manuscript run).
- Forward-looking temporal hold-out: train on years 1..4, forecast year 5
  using strictly causal one-step-ahead filtering from each policy's years 1..4 history.
- Part 1A: Poisson & NB2 claim frequency (NClaims1) with end-of-term policy
  non-renewal (1 - Retention) via InformativeDropoutModel + MLP/DNN baseline.
- Part 1B: Tweedie (p=1.5) aggregate annual claim cost (Claims1 / 1000.0)
  with joint end-of-term non-renewal.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HomogeneousUGLMHMM,
    PanelDataset,
    calibration_table,
    filter_predict_log,
)

DATA_PATH = r"D:\uglmhmm\data\data_ex.csv"

# Set to 4000 for fast verification (~10% stratified sample);
# set to None for the full 40,284-policy final manuscript run.
SAMPLE_POLICIES = 4000
CUTOFF_YEAR = 4.0
TWEEDIE_SCALE = 1000.0
TWEEDIE_POWER = 1.5


def _std(s: pd.Series) -> pd.Series:
    sd = float(s.std())
    return (s - float(s.mean())) / (sd if sd > 1e-12 else 1.0)


def stratified_policy_sample(
    df: pd.DataFrame,
    id_col: str = "PolID",
    n_policies: int = 4000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Proportional policy-level stratified sampling preserving:
    (1) sequence length T_i, (2) ever-claimed status, and (3) non-renewal status.
    """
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
        pol_summary["T_i"].astype(str)
        + "_"
        + pol_summary["has_claim"].astype(str)
        + "_"
        + pol_summary["has_non_renewal"].astype(str)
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

    print("\n--- Stratified Sampling Verification (Population vs Sample) ---")
    check = pd.DataFrame(
        {
            "Population": [
                total_pol,
                len(df),
                len(df) / total_pol,
                df["NClaims1"].mean(),
                df["Claims1"].mean(),
                df["non_renewal"].mean(),
            ],
            "Sample": [
                len(keep_ids),
                len(df_sub),
                len(df_sub) / len(keep_ids),
                df_sub["NClaims1"].mean(),
                df_sub["Claims1"].mean(),
                df_sub["non_renewal"].mean(),
            ],
        },
        index=[
            "n_policies",
            "n_obs",
            "mean_T_i",
            "mean_NClaims1",
            "mean_Claims1",
            "non_renewal_rate",
        ],
    )
    print(check.round(5).to_string())
    return df_sub


def load_data_ex_datasets(
    csv_path: str,
    sample_policies: int | None = 4000,
    tweedie_scale: float = 1000.0,
) -> tuple[PanelDataset, PanelDataset]:
    """
    Load data_ex.csv once and return aligned PanelDatasets for:
      1) freq_ds    : Poisson / NB2 claim frequency (NClaims1)
      2) tweedie_ds : Tweedie aggregate annual claim cost (Claims1 / tweedie_scale)
    """
    df = pd.read_csv(csv_path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.sort_values(["PolID", "year"]).drop_duplicates(subset=["PolID", "year"], keep="last")

    # End-of-term non-renewal indicator D_{i,t} = 1 - Retention_{i,t}
    df["non_renewal"] = (1 - df["Retention"].astype(int)).astype(float)

    if sample_policies is not None:
        df = stratified_policy_sample(df, id_col="PolID", n_policies=sample_policies, random_state=42)

    df["claims_scaled"] = df["Claims1"].astype(float).clip(lower=0.0) / tweedie_scale
    df["age_z"] = _std(df["Age_client"].astype(float))
    df["car_age_z"] = _std(df["age_of_car_M"].astype(float))
    df["power_z"] = _std(df["Car_power_M"].astype(float))
    df["seniority_z"] = _std(df["Client_Seniority"].astype(float))

    emit_cols = ["gender", "age_z", "car_age_z", "power_z", "Car_2ndDriver_M", "seniority_z"]
    trans_cols = ["age_z", "seniority_z", "car_age_z"]
    drop_cols = ["age_z", "seniority_z", "Car_2ndDriver_M"]

    freq_ds = PanelDataset.from_dataframe(
        df=df,
        id_col="PolID",
        time_col="year",
        y_col="NClaims1",
        emit_cols=emit_cols,
        trans_cols=trans_cols,
        dropout_col="non_renewal",
        dropout_cov_cols=drop_cols,
    )

    tweedie_ds = PanelDataset.from_dataframe(
        df=df,
        id_col="PolID",
        time_col="year",
        y_col="claims_scaled",
        emit_cols=emit_cols,
        trans_cols=trans_cols,
        dropout_col="non_renewal",
        dropout_cov_cols=drop_cols,
    )
    return freq_ds, tweedie_ds


def evaluate_temporal_holdout(
    model,
    full_dataset: PanelDataset,
    cutoff_time: float,
    deviance_family=None,
):
    """
    Strictly causal out-of-sample evaluation on observations with time > cutoff_time.
    Uses each policy's observed history up to t-1 (years 1..4) to filter the latent
    state before forecasting year 5, without ever conditioning on Y_{i,5}.
    """
    y_test_list = []
    pred_list = []
    w_list = []
    total_pred_ll = 0.0

    for seq in full_dataset:
        test_mask = seq.time > cutoff_time
        if not np.any(test_mask):
            continue

        log_pi = model.initial_model.log_probs(seq)
        log_emit_only = model._compute_log_emissions(
            seq, model.betas_, model.dispersions_, dropout_model=None, include_dropout=False
        )
        log_trans = model.transition_model.log_transition_matrices(seq)
        _, pred_probs = filter_predict_log(log_pi, log_emit_only, log_trans)
        mu_mat = model.state_expected_means(seq)

        p_te = pred_probs[test_mask]
        mu_te = mu_mat[test_mask]
        le_te = log_emit_only[test_mask]
        y_te = seq.y[test_mask]
        w_te = seq.weights[test_mask]

        log_p_te = np.log(np.clip(p_te, 1e-15, 1.0))
        total_pred_ll += float(np.sum(logsumexp(log_p_te + le_te, axis=1)))

        y_test_list.append(y_te)
        pred_list.append(np.sum(p_te * mu_te, axis=1))
        w_list.append(w_te)

    y_all = np.concatenate(y_test_list)
    p_all = np.concatenate(pred_list)
    w_all = np.concatenate(w_list)

    dev_fam = deviance_family if deviance_family is not None else model.family
    mean_dev = dev_fam.deviance(y_all, p_all, weights=w_all) / np.sum(w_all)
    rmse = float(np.sqrt(np.average((y_all - p_all) ** 2, weights=w_all)))
    sum_y = float(np.sum(w_all * y_all))
    cal_ratio = float(np.sum(w_all * p_all) / sum_y) if sum_y > 1e-12 else np.nan

    return {
        "oos_loglik_per_obs": total_pred_ll / len(y_all),
        "mean_deviance": mean_dev,
        "rmse": rmse,
        "calibration_ratio": cal_ratio,
        "y_test": y_all,
        "y_pred": p_all,
    }


def run_mlp_temporal_baseline(train_ds: PanelDataset, test_ds: PanelDataset, deviance_family):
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
        max_iter=400,
        early_stopping=True,
        random_state=42,
    )
    mlp.fit(X_tr_s, y_tr)
    pred = np.maximum(mlp.predict(X_te_s), 1e-6)
    return {
        "mean_deviance": deviance_family.deviance(y_te, pred, weights=w_te) / np.sum(w_te),
        "rmse": float(np.sqrt(np.mean((y_te - pred) ** 2))),
        "calibration_ratio": float(np.sum(pred) / np.sum(y_te)),
    }


def run_frequency_part(freq_full: PanelDataset):
    print("\n=== Part 1A: Claim Frequency (Poisson & NB2, Years 1-4 -> Year 5) ===")
    train_ds, test_ds = freq_full.temporal_holdout_split(cutoff_time=CUTOFF_YEAR)
    y_tr = np.concatenate([s.y for s in train_ds])
    y_te = np.concatenate([s.y for s in test_ds])
    print(
        f"Temporal Split | Train (year<=4): {train_ds.n_entities} policies ({train_ds.n_obs} obs, mean_y={y_tr.mean():.5f}) | "
        f"Test (year=5): {test_ds.n_entities} policies ({test_ds.n_obs} obs, mean_y={y_te.mean():.5f})"
    )

    models = {
        "Poisson_GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1,
            family="poisson",
            informative_dropout=True,
            emission_l2_reg=0.05,
        ).fit(train_ds),
        "Poisson_Homog (K=2)": HomogeneousUGLMHMM(
            n_states=2,
            family="poisson",
            informative_dropout=True,
            emission_l2_reg=0.05,
            n_init=3,
            max_iter=150,
            random_state=42,
        ).fit(train_ds),
        "Poisson_AR_Basic (K=2)": AutoregressiveUGLMHMM(
            n_states=2,
            family="poisson",
            parameterization="source_shared",
            ar_transform="log1p",
            informative_dropout=True,
            emission_l2_reg=0.05,
            transition_l2_reg=0.1,
            n_init=3,
            max_iter=150,
            random_state=42,
        ).fit(train_ds),
        "Poisson_AR_Basic (K=3)": AutoregressiveUGLMHMM(
            n_states=3,
            family="poisson",
            parameterization="source_shared",
            ar_transform="log1p",
            informative_dropout=True,
            emission_l2_reg=0.05,
            transition_l2_reg=0.2,
            n_init=3,
            max_iter=150,
            random_state=42,
        ).fit(train_ds),
        "NB2_Homog (K=2)": HomogeneousUGLMHMM(
            n_states=2,
            family="negative_binomial",
            informative_dropout=True,
            emission_l2_reg=0.05,
            n_init=2,
            max_iter=120,
            random_state=42,
        ).fit(train_ds),
    }

    poisson_fam = models["Poisson_GLM (K=1)"].family
    rows = []
    eval_cache = {}
    for name, mod in models.items():
        ev = evaluate_temporal_holdout(
            mod, freq_full, cutoff_time=CUTOFF_YEAR, deviance_family=poisson_fam
        )
        eval_cache[name] = ev
        rows.append(
            {
                "model": name,
                "n_params": mod.n_parameters,
                "aic": mod.aic(train_ds),
                "bic": mod.bic(train_ds),
                "oos_loglik_per_obs": ev["oos_loglik_per_obs"],
                "poisson_mean_dev": ev["mean_deviance"],
                "rmse": ev["rmse"],
                "calibration_ratio": ev["calibration_ratio"],
            }
        )

    comp = pd.DataFrame(rows).set_index("model")
    print("\n--- Prospective Year-5 Claim Frequency Comparison ---")
    print(comp.round(4).to_string())
    print("\n--- LaTeX Table (Claim Frequency) ---")
    print(comp.to_latex(float_format="%.4f"))

    mlp_res = run_mlp_temporal_baseline(train_ds, test_ds, poisson_fam)
    if mlp_res:
        print("\n--- MLP/DNN Prospective Year-5 Baseline (Frequency) ---")
        print({k: round(v, 4) for k, v in mlp_res.items()})

    best_name = comp["bic"].idxmin()
    best_mod = models[best_name]
    print(f"\nBest Frequency model by BIC: {best_name}")
    print("\n--- State-Specific Emission Coefficients ---")
    print(best_mod.emission_table().round(4))
    if best_mod.dropout_model is not None:
        print("\n--- End-of-Term Non-Renewal Logistic Coefficients ---")
        print(best_mod.dropout_model.summary_table().round(4))
    if hasattr(best_mod.transition_model, "odds_ratios"):
        print("\n--- Transition Odds Ratios ---")
        print(best_mod.transition_model.odds_ratios().to_string(index=False))
    print("\nExpected Sojourn Durations (years):", np.round(best_mod.expected_state_durations(), 3))

    ev_best = eval_cache[best_name]
    print("\n--- Prospective Year-5 Quintile Calibration (Frequency) ---")
    print(calibration_table(ev_best["y_test"], ev_best["y_pred"], n_bins=5).round(4).to_string(index=False))


def run_tweedie_part(tweedie_full: PanelDataset, power: float = 1.5):
    print(f"\n=== Part 1B: Aggregate Claim Cost via Tweedie (p={power}, Claims1 / {TWEEDIE_SCALE:.0f}) ===")
    tw_tr, tw_te = tweedie_full.temporal_holdout_split(cutoff_time=CUTOFF_YEAR)

    tw_models = {
        "Tweedie_GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1,
            family="tweedie",
            family_kwargs={"power": power},
            informative_dropout=True,
            emission_l2_reg=0.05,
        ).fit(tw_tr),
        "Tweedie_Homog (K=2)": HomogeneousUGLMHMM(
            n_states=2,
            family="tweedie",
            family_kwargs={"power": power},
            informative_dropout=True,
            emission_l2_reg=0.05,
            n_init=2,
            max_iter=60,
            random_state=42,
        ).fit(tw_tr),
        "Tweedie_AR_Basic (K=2)": AutoregressiveUGLMHMM(
            n_states=2,
            family="tweedie",
            family_kwargs={"power": power},
            parameterization="source_shared",
            ar_transform="log1p",
            informative_dropout=True,
            emission_l2_reg=0.05,
            transition_l2_reg=0.1,
            n_init=2,
            max_iter=60,
            random_state=42,
        ).fit(tw_tr),
    }

    tw_fam = tw_models["Tweedie_GLM (K=1)"].family
    rows = []
    for name, mod in tw_models.items():
        ev = evaluate_temporal_holdout(
            mod, tweedie_full, cutoff_time=CUTOFF_YEAR, deviance_family=tw_fam
        )
        rows.append(
            {
                "model": name,
                "n_params": mod.n_parameters,
                "aic": mod.aic(tw_tr),
                "bic": mod.bic(tw_tr),
                "oos_loglik_per_obs": ev["oos_loglik_per_obs"],
                "tweedie_mean_dev": ev["mean_deviance"],
                "rmse": ev["rmse"],
                "calibration_ratio": ev["calibration_ratio"],
            }
        )

    comp_tw = pd.DataFrame(rows).set_index("model")
    print("\n--- Prospective Year-5 Aggregate Claim Cost Comparison (Tweedie) ---")
    print(comp_tw.round(4).to_string())
    print("\n--- LaTeX Table (Tweedie Pure Premium) ---")
    print(comp_tw.to_latex(float_format="%.4f"))

    mlp_tw = run_mlp_temporal_baseline(tw_tr, tw_te, tw_fam)
    if mlp_tw:
        print("\n--- MLP/DNN Prospective Year-5 Baseline (Aggregate Cost) ---")
        print({k: round(v, 4) for k, v in mlp_tw.items()})

    best_name = comp_tw["bic"].idxmin()
    best_mod = tw_models[best_name]
    print(f"\nBest Tweedie model by BIC: {best_name}")
    print("\n--- State-Specific Tweedie Emission Coefficients ---")
    print(best_mod.emission_table().round(4))
    if best_mod.dropout_model is not None:
        print("\n--- End-of-Term Non-Renewal Logistic Coefficients (Tweedie) ---")
        print(best_mod.dropout_model.summary_table().round(4))


def main():
    print("=== Real Application 1: Motor Insurance Panel (data_ex.csv) ===")
    freq_full, tweedie_full = load_data_ex_datasets(
        DATA_PATH, sample_policies=SAMPLE_POLICIES, tweedie_scale=TWEEDIE_SCALE
    )
    print("\nFull panel summary:", freq_full.summary())

    run_frequency_part(freq_full)
    run_tweedie_part(tweedie_full, power=TWEEDIE_POWER)


if __name__ == "__main__":
    main()