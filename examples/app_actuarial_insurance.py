"""
Domain Application 1 (Actuarial Science):
Unbalanced non-life motor insurance portfolio with:
- Variable policy tenure (entry/exit) and fractional risk exposure offsets
- End-of-term policy renewal / non-renewal modeled via InformativeDropoutModel
- State-specific Poisson claim frequency & Tweedie aggregate claim cost models
- Out-of-sample benchmark comparing Pooled GLM, U-GLM-HMM (Basic vs Extended),
  and an optional Neural Network (MLP/DNN) baseline.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HeterogeneousUGLMHMM,
    HomogeneousUGLMHMM,
    calibration_table,
    compare_models,
    simulate_panel,
)


def optional_dnn_benchmark(train_ds, test_ds, family):
    """Compare against a calibrated feedforward Neural Network if scikit-learn is available."""
    try:
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return None

    y_tr, X_tr, off_tr, w_tr, _ = train_ds.stacked_emission_arrays()
    y_te, X_te, off_te, w_te, _ = test_ds.stacked_emission_arrays()

    # Include exposure directly as a feature; fit on y directly to avoid
    # Jensen's inequality bias from log1p/expm1 back-transformation.
    X_tr_nn = np.column_stack([X_tr[:, 1:], np.exp(off_tr)])
    X_te_nn = np.column_stack([X_te[:, 1:], np.exp(off_te)])

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_nn)
    X_te_s = scaler.transform(X_te_nn)

    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=1e-2,
        max_iter=400,
        random_state=42,
    )
    mlp.fit(X_tr_s, y_tr)
    pred_te = np.maximum(mlp.predict(X_te_s), 1e-6)

    mean_dev = family.deviance(y_te, pred_te, weights=w_te) / np.sum(w_te)
    rmse = float(np.sqrt(np.mean((y_te - pred_te) ** 2)))
    cal = float(np.sum(pred_te) / np.sum(y_te))
    return {"mean_deviance": mean_dev, "rmse": rmse, "calibration_ratio": cal}


def main():
    print("=== Application 1: Actuarial Non-Life Insurance Panel ===")

    # 1. Generate realistic unbalanced motor portfolio (Poisson frequency + non-renewal)
    betas_freq = np.array(
        [
            [-2.20, -0.25, 0.15, -0.20],  # Low-risk regime
            [-1.15, 0.10, 0.30, -0.05],   # Medium-risk regime
            [-0.25, 0.35, 0.45, 0.12],    # High-risk regime
        ]
    )
    dropout_omegas = np.array(
        [
            [-2.6, 0.20],  # Low non-renewal rate in low-risk state
            [-1.7, 0.30],  # Moderate non-renewal rate
            [-0.8, 0.45],  # High non-renewal rate in high-risk state
        ]
    )

    dataset, _ = simulate_panel(
        n_entities=600,
        T_max=7,
        n_states=3,
        family="poisson",
        betas=betas_freq,
        transition_type="autoregressive",
        parameterization="source_shared",
        entry_exit_mode="informative_dropout",
        dropout_omegas=dropout_omegas,
        varying_exposure=True,
        random_state=2026,
    )
    dataset.feature_names_emit = ["intercept", "driver_age_z", "vehicle_age_z", "tenure_z"]
    dataset.feature_names_trans = ["driver_age_z", "vehicle_age_z", "tenure_z"]
    dataset.feature_names_dropout = ["intercept", "premium_change_z"]

    print("Panel summary:", dataset.summary())

    # Entity-level train/test split (prevents policyholder data leakage)
    train_ds, test_ds = dataset.train_test_split_by_entity(test_size=0.25, random_state=2026)

    # All models use informative_dropout=True so joint AIC/BIC are strictly comparable
    models = {
        "Pooled_GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1, family="poisson", informative_dropout=True
        ).fit(train_ds),
        "U-GLM-HMM_Homog (K=3)": HomogeneousUGLMHMM(
            n_states=3,
            family="poisson",
            informative_dropout=True,
            n_init=5,
            random_state=42,
        ).fit(train_ds),
        "U-GLM-HMM_AR_Basic (K=3)": AutoregressiveUGLMHMM(
            n_states=3,
            family="poisson",
            parameterization="source_shared",
            informative_dropout=True,
            transition_l2_reg=0.1,
            n_init=5,
            random_state=42,
        ).fit(train_ds),
        "U-GLM-HMM_AR_Ext (K=3)": AutoregressiveUGLMHMM(
            n_states=3,
            family="poisson",
            parameterization="source_target",
            informative_dropout=True,
            transition_l2_reg=0.1,
            n_init=5,
            random_state=42,
        ).fit(train_ds),
    }

    comp = compare_models(models, train_ds, test_ds, predict_mode="predicted")
    print("\n--- Model Selection & Out-of-Sample Comparison (Frequency) ---")
    cols = [
        "n_params",
        "aic",
        "bic",
        "oos_loglik_per_obs",
        "mean_deviance",
        "rmse",
        "calibration_ratio",
    ]
    print(comp[cols].round(4).to_string())

    dnn_res = optional_dnn_benchmark(train_ds, test_ds, models["Pooled_GLM (K=1)"].family)
    if dnn_res is not None:
        print("\n--- Neural Network (MLP) Out-of-Sample Baseline ---")
        print({k: round(v, 4) for k, v in dnn_res.items()})

    best_mod = models["U-GLM-HMM_AR_Basic (K=3)"]
    print("\n--- Interpretable State-Specific GLM Coefficients (Risk Regimes) ---")
    print(best_mod.emission_table().round(4))

    print("\n--- End-of-Term Policy Non-Renewal Logistic Coefficients ---")
    print(best_mod.dropout_model.summary_table().round(4))

    print("\n--- Transition Odds Ratios (Source-State Parameterization) ---")
    print(best_mod.transition_model.odds_ratios().head(12).to_string(index=False))

    # Calibration check on held-out policyholders
    y_test = np.concatenate([s.y for s in test_ds])
    y_pred = np.concatenate(best_mod.predict(test_ds, mode="predicted"))
    print("\n--- Out-of-Sample Quintile Calibration ---")
    print(calibration_table(y_test, y_pred, n_bins=5).round(4).to_string(index=False))

    # 2. Aggregate Claim Cost (Tweedie p=1.5) demonstration
    print("\n--- Aggregate Loss Modeling via Tweedie (p=1.5) U-GLM-HMM ---")
    tw_ds, _ = simulate_panel(
        n_entities=120,
        T_max=5,
        n_states=2,
        family="tweedie",
        family_kwargs={"power": 1.5},
        entry_exit_mode="random_unbalanced",
        varying_exposure=True,
        random_state=101,
    )
    tw_tr, tw_te = tw_ds.train_test_split_by_entity(test_size=0.25, random_state=101)
    tw_glm = HomogeneousUGLMHMM(
        n_states=1, family="tweedie", family_kwargs={"power": 1.5}
    ).fit(tw_tr)
    tw_hmm = HeterogeneousUGLMHMM(
        n_states=2,
        family="tweedie",
        family_kwargs={"power": 1.5},
        n_init=1,
        max_iter=35,
        random_state=1,
    ).fit(tw_tr)
    print(
        compare_models({"Tweedie_GLM": tw_glm, "Tweedie_U-GLM-HMM": tw_hmm}, tw_tr, tw_te)[
            ["n_params", "aic", "bic", "oos_loglik_per_obs", "mean_deviance", "rmse"]
        ]
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main() 