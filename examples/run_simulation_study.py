import os
import sys

# Ensure parent directory (D:\) is importable when run directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HeterogeneousUGLMHMM,
    HomogeneousUGLMHMM,
    evaluate_monte_carlo,
    generate_scenario,
    out_of_sample_metrics,
    state_recovery_metrics,
)


def build_model_for_scenario(scenario_id: int, family: str, seed: int):
    if scenario_id == 1:
        return HomogeneousUGLMHMM(
            n_states=2, family=family, n_init=2, max_iter=120, random_state=seed
        )
    if scenario_id == 2:
        return HeterogeneousUGLMHMM(
            n_states=2,
            family=family,
            parameterization="source_shared",
            n_init=2,
            max_iter=120,
            random_state=seed,
        )
    if scenario_id == 3:
        return HeterogeneousUGLMHMM(
            n_states=2,
            family=family,
            parameterization="source_shared",
            include_log_delta_t=True,
            n_init=2,
            max_iter=120,
            random_state=seed,
        )
    if scenario_id == 4:
        return AutoregressiveUGLMHMM(
            n_states=2,
            family=family,
            parameterization="source_shared",
            informative_dropout=True,
            n_init=2,
            max_iter=120,
            random_state=seed,
        )
    raise ValueError(f"Unknown scenario {scenario_id}")


def run_benchmark(
    families=("poisson", "negative_binomial", "gaussian", "gamma"),
    scenarios=(1, 2, 3, 4),
    n_replications: int = 10,
    n_entities: int = 250,
    T_max: int = 6,
):
    summary_rows = []

    for fam in families:
        for sc in scenarios:
            beta_hats = []
            accs = []
            aris = []
            oos_devs = []
            truth_betas = None

            for r in range(n_replications):
                seed = 1000 * sc + 100 * r + 17
                full_ds, truth = generate_scenario(
                    scenario_id=sc,
                    family=fam,
                    n_entities=n_entities,
                    T_max=T_max,
                    n_states=2,
                    random_state=seed,
                )
                truth_betas = truth["betas"]
                train_ds, test_ds = full_ds.train_test_split_by_entity(
                    test_size=0.25, random_state=seed
                )

                model = build_model_for_scenario(sc, fam, seed)
                model.fit(train_ds)

                beta_hats.append(model.betas_.copy())
                pred_states = model.predict_states(test_ds, method="viterbi")
                rec = state_recovery_metrics(test_ds, pred_states, n_states=2)
                oos = out_of_sample_metrics(model, test_ds, mode="predicted")

                accs.append(rec["accuracy"])
                aris.append(rec["ari"])
                oos_devs.append(oos["mean_deviance"])

            mc = evaluate_monte_carlo(np.stack(beta_hats, axis=0), truth_betas)
            summary_rows.append(
                {
                    "family": fam,
                    "scenario": sc,
                    "mean_abs_bias_beta": float(np.mean(np.abs(mc["bias"]))),
                    "mean_rmse_beta": float(np.mean(mc["rmse"])),
                    "state_accuracy": float(np.mean(accs)),
                    "state_ari": float(np.mean(aris)),
                    "oos_mean_deviance": float(np.mean(oos_devs)),
                }
            )
            print(
                f"Done | Family={fam:17s} | Scenario={sc} | "
                f"RMSE(beta)={summary_rows[-1]['mean_rmse_beta']:.4f} | "
                f"Acc={summary_rows[-1]['state_accuracy']:.3f} | "
                f"ARI={summary_rows[-1]['state_ari']:.3f}"
            )

    df_summary = pd.DataFrame(summary_rows)
    print("\n=== Monte Carlo Summary Table ===")
    print(df_summary.to_string(index=False))
    return df_summary
def run_mnar_ablation(
    families=("poisson", "gamma"),
    n_replications=20,
    n_entities=300,
    T_max=8,
):
    rows = []
    for fam in families:
        for use_exit in (True, False):
            beta_hats, accs, aris, oos_devs = [], [], [], []
            truth_betas = None

            for r in range(n_replications):
                seed = 4000 + 100 * r + 17
                full_ds, truth = generate_scenario(
                    scenario_id=4,
                    family=fam,
                    n_entities=n_entities,
                    T_max=T_max,
                    n_states=2,
                    random_state=seed,
                )
                truth_betas = truth["betas"]
                train_ds, test_ds = full_ds.train_test_split_by_entity(
                    test_size=0.25, random_state=seed
                )

                model = AutoregressiveUGLMHMM(
                    n_states=2,
                    family=fam,
                    parameterization="source_shared",
                    informative_dropout=use_exit,
                    n_init=2,
                    max_iter=120,
                    random_state=seed,
                ).fit(train_ds)

                beta_hats.append(model.betas_.copy())
                pred_states = model.predict_states(test_ds, method="viterbi")
                rec = state_recovery_metrics(test_ds, pred_states, n_states=2)
                oos = out_of_sample_metrics(model, test_ds, mode="predicted")

                accs.append(rec["accuracy"])
                aris.append(rec["ari"])
                oos_devs.append(oos["mean_deviance"])

            mc = evaluate_monte_carlo(np.stack(beta_hats, axis=0), truth_betas)
            spec = "Joint (I_exit=1)" if use_exit else "Ignoring exit (I_exit=0)"
            rows.append(
                {
                    "family": fam,
                    "specification": spec,
                    "MAB_beta": float(np.mean(np.abs(mc["bias"]))),
                    "MRMSE_beta": float(np.mean(mc["rmse"])),
                    "state_accuracy": float(np.mean(accs)),
                    "state_ari": float(np.mean(aris)),
                    "oos_mean_deviance": float(np.mean(oos_devs)),
                }
            )
            print(
                f"Done | {fam:8s} | {spec:24s} | "
                f"MAB={rows[-1]['MAB_beta']:.4f} | RMSE={rows[-1]['MRMSE_beta']:.4f} | "
                f"Acc={rows[-1]['state_accuracy']:.3f} | ARI={rows[-1]['state_ari']:.3f}"
            )

    df_mnar = pd.DataFrame(rows)
    print("\n=== Scenario 4 MNAR Ablation Table ===")
    print(df_mnar.to_string(index=False))
    print("\n=== LaTeX Output ===")
    print(df_mnar.to_latex(index=False, float_format="%.4f"))
    return df_mnar


if __name__ == "__main__":
    df_res = run_benchmark(
        families=("poisson", "negative_binomial", "gaussian", "gamma"),
        scenarios=(1, 2, 3, 4),
        n_replications=100,
        n_entities=300,
        T_max=8
    )
    print(df_res.to_latex(index=False, float_format="%.4f"))
    df_mnar = run_mnar_ablation(
        families=("poisson", "gamma"),
        n_replications=100,
        n_entities=300,
        T_max=8,
    )