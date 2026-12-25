"""
Domain Application 2 (Biostatistics & Health Economics):
Unbalanced longitudinal patient cohort with:
- Irregular clinical visit intervals Delta_{i,t} modeled via log(Delta_{i,t})
- Overdispersed outpatient/ER visit counts (Negative Binomial U-GLM-HMM)
- Skewed positive episode expenditure (Gamma U-GLM-HMM)
- Interpretable disease-severity latent states & expected state sojourn durations.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np

from uglmhmm import (
    HeterogeneousUGLMHMM,
    HomogeneousUGLMHMM,
    compare_models,
    simulate_panel,
)


def main():
    print("=== Application 2: Healthcare Longitudinal Patient Panel ===")

    # Part A: Overdispersed ER / Hospital Visit Counts (Negative Binomial + irregular gaps)
    betas_nb = np.array(
        [
            [-1.30, 0.25, -0.30],  # Stable / remission state
            [0.45, 0.55, 0.20],    # Acute / flare-up state
        ]
    )
    nb_ds, _ = simulate_panel(
        n_entities=350,
        T_max=7,
        n_states=2,
        family="negative_binomial",
        betas=betas_nb,
        dispersions=np.array([0.30, 0.75]),
        transition_type="heterogeneous",
        parameterization="source_shared",
        include_log_delta_t=True,
        entry_exit_mode="random_unbalanced",
        min_length=2,
        irregular_gaps=True,
        random_state=2026,
    )
    nb_ds.feature_names_emit = ["intercept", "comorbidity_index", "adherence_score"]
    nb_ds.feature_names_trans = ["comorbidity_index", "adherence_score"]

    nb_tr, nb_te = nb_ds.train_test_split_by_entity(test_size=0.25, random_state=2026)

    nb_models = {
        "NB_GLM (K=1)": HomogeneousUGLMHMM(n_states=1, family="negative_binomial").fit(nb_tr),
        "NB_UGLMHMM_NoGap (K=2)": HeterogeneousUGLMHMM(
            n_states=2,
            family="negative_binomial",
            include_log_delta_t=False,
            n_init=2,
            random_state=11,
        ).fit(nb_tr),
        "NB_UGLMHMM_LogGap (K=2)": HeterogeneousUGLMHMM(
            n_states=2,
            family="negative_binomial",
            include_log_delta_t=True,
            covariate_initial=True,
            n_init=2,
            random_state=11,
        ).fit(nb_tr),
    }

    print("\n--- Negative Binomial Visit Count Models ---")
    print(
        compare_models(nb_models, nb_tr, nb_te)[
            ["n_params", "aic", "bic", "oos_loglik_per_obs", "mean_deviance", "rmse"]
        ]
        .round(4)
        .to_string()
    )

    best_nb = nb_models["NB_UGLMHMM_LogGap (K=2)"]
    print("\nState-Specific Negative Binomial Coefficients & Overdispersion:")
    print(best_nb.emission_table().round(4))
    print("\nTransition Odds Ratios (including log_delta_t gap effect):")
    print(best_nb.transition_model.odds_ratios().to_string(index=False))
    print(
        "\nExpected Sojourn Durations at baseline covariates (z=0):",
        np.round(best_nb.expected_state_durations(), 3),
    )

    # Part B: Positive Skewed Medical Episode Costs (Gamma U-GLM-HMM)
    gamma_ds, _ = simulate_panel(
        n_entities=300,
        T_max=6,
        n_states=2,
        family="gamma",
        betas=np.array([[6.2, 0.20, -0.15], [7.8, 0.45, 0.10]]),
        dispersions=np.array([0.25, 0.50]),
        transition_type="homogeneous",
        entry_exit_mode="random_unbalanced",
        random_state=77,
    )
    gamma_ds.feature_names_emit = ["intercept", "age_std", "preventive_care_std"]
    g_tr, g_te = gamma_ds.train_test_split_by_entity(test_size=0.25, random_state=77)

    g_models = {
        "Gamma_GLM (K=1)": HomogeneousUGLMHMM(n_states=1, family="gamma").fit(g_tr),
        "Gamma_UGLMHMM (K=2)": HomogeneousUGLMHMM(
            n_states=2, family="gamma", n_init=2, random_state=77
        ).fit(g_tr),
    }
    print("\n--- Gamma Medical Expenditure Models ---")
    print(
        compare_models(g_models, g_tr, g_te)[
            ["n_params", "aic", "bic", "oos_loglik_per_obs", "mean_deviance", "rmse"]
        ]
        .round(4)
        .to_string()
    )
    print("\nGamma Emission Table:")
    print(g_models["Gamma_UGLMHMM (K=2)"].emission_table().round(4))


if __name__ == "__main__":
    main()