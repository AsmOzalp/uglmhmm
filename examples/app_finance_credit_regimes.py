"""
Domain Application 3 (Finance & Econometrics):
Unbalanced corporate credit-spread / volatility panel with:
- Firm entry (IPO / listing) and exit (delisting / distress)
- Gaussian latent regime model with interpretable B-spline nonlinear leverage effect
- Temporal hold-out split (forward-looking out-of-sample evaluation)
- Autoregressive regime-switching dynamics driven by lagged stress indicator.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HomogeneousUGLMHMM,
    PanelDataset,
    bspline_basis,
    compare_models,
)


def build_synthetic_corporate_panel(n_firms: int = 250, T_max: int = 10, seed: int = 2026):
    """
    Construct an unbalanced corporate credit-spread panel (log credit spread in bps)
    where leverage has a nonlinear convex effect and regimes switch autoregressively.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for firm_id in range(n_firms):
        entry_t = int(rng.integers(0, 4))
        length = int(rng.integers(3, T_max - entry_t + 1))

        # Initial regime: 0 = Calm / Investment-grade dynamics, 1 = Stress / High-yield regime
        state = int(rng.choice([0, 1], p=[0.75, 0.25]))
        prev_y = 4.0

        for step in range(length):
            t = entry_t + step
            leverage = float(rng.normal(0.0, 1.0))
            macro_vol = float(rng.normal(0.0, 1.0))

            if step > 0:
                # Autoregressive logit transition driven by macro volatility & prior spread
                if state == 0:
                    logit_stay = 2.0 - 0.5 * macro_vol - 0.35 * (prev_y - 4.5)
                    p_stay = 1.0 / (1.0 + np.exp(-np.clip(logit_stay, -20, 20)))
                    state = 0 if rng.random() < p_stay else 1
                else:
                    logit_stay = 1.2 + 0.6 * macro_vol + 0.30 * (prev_y - 4.5)
                    p_stay = 1.0 / (1.0 + np.exp(-np.clip(logit_stay, -20, 20)))
                    state = 1 if rng.random() < p_stay else 0

            # Nonlinear convex effect of leverage + macro volatility
            if state == 0:
                mu = 4.1 + 0.30 * leverage + 0.12 * (leverage ** 2) + 0.25 * macro_vol
                y = float(rng.normal(mu, 0.35))
            else:
                mu = 5.6 + 0.65 * leverage + 0.25 * (leverage ** 2) + 0.55 * macro_vol
                y = float(rng.normal(mu, 0.65))

            rows.append(
                {
                    "firm_id": firm_id,
                    "quarter": t,
                    "log_spread": y,
                    "leverage": leverage,
                    "macro_vol": macro_vol,
                    "true_regime": state,
                }
            )
            prev_y = y

    df = pd.DataFrame(rows)
    # Add interpretable B-spline basis for nonlinear leverage effect
    sp_mat, sp_names = bspline_basis(df["leverage"].to_numpy(), df=4, degree=3)
    for j, name in enumerate(sp_names):
        df[f"lev_{name}"] = sp_mat[:, j]

    emit_cols = [f"lev_{name}" for name in sp_names] + ["macro_vol"]
    dataset = PanelDataset.from_dataframe(
        df=df,
        id_col="firm_id",
        time_col="quarter",
        y_col="log_spread",
        emit_cols=emit_cols,
        trans_cols=["macro_vol"],
        state_col="true_regime",
    )
    return dataset


def main():
    print("=== Application 3: Corporate Credit Spread Regimes (Unbalanced Panel) ===")
    dataset = build_synthetic_corporate_panel(n_firms=260, T_max=10, seed=2026)
    print("Panel summary:", dataset.summary())

    # Forward-looking temporal hold-out: train on quarters <= 6, forecast quarters > 6
    train_ds, test_ds = dataset.temporal_holdout_split(cutoff_time=6.0)
    print(f"Train entities={train_ds.n_entities} (obs={train_ds.n_obs}) | "
          f"Test entities={test_ds.n_entities} (obs={test_ds.n_obs})")

    models = {
        "Gaussian_Spline_GLM (K=1)": HomogeneousUGLMHMM(
            n_states=1, family="gaussian"
        ).fit(train_ds),
        "Gaussian_UGLMHMM_Homog (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="gaussian", n_init=2, random_state=42
        ).fit(train_ds),
        "Gaussian_UGLMHMM_AR (K=2)": AutoregressiveUGLMHMM(
            n_states=2,
            family="gaussian",
            parameterization="source_shared",
            ar_transform="identity",
            n_init=2,
            random_state=42,
        ).fit(train_ds),
    }

    print("\n--- Temporal Hold-Out Forecast Comparison ---")
    print(
        compare_models(models, train_ds, test_ds, predict_mode="predicted")[
            ["n_params", "aic", "bic", "mean_deviance", "rmse", "mae"]
        ].round(4)
    )

    best_mod = models["Gaussian_UGLMHMM_AR (K=2)"]
    print("\n--- Regime-Specific Spline GLM & Variance Estimates ---")
    print(best_mod.emission_table().round(4))
    print("\n--- Autoregressive Regime-Switching Odds Ratios ---")
    print(best_mod.transition_model.odds_ratios().to_string(index=False))


if __name__ == "__main__":
    main()