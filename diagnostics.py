"""
Diagnostics, model selection, state recovery, calibration, cluster bootstrap
confidence intervals, and spline basis utilities for U-GLM-HMM.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import linear_sum_assignment

from .data import PanelDataset
from .models import UnbalancedGLMHMM


def match_states_to_truth(
    true_states: np.ndarray,
    pred_states: np.ndarray,
    n_states: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find optimal 1-to-1 permutation mapping predicted states to true states
    maximizing accuracy (Hungarian algorithm), resolving label switching.

    Returns
    -------
    aligned_pred : ndarray
        Predicted labels mapped onto true label indices.
    perm : ndarray of shape (K,)
        Mapping where pred_label `j` maps to true_label `perm[j]`.
    """
    true_s = np.asarray(true_states, dtype=int).ravel()
    pred_s = np.asarray(pred_states, dtype=int).ravel()
    K = int(n_states) if n_states is not None else int(max(true_s.max(), pred_s.max()) + 1)

    conf = np.zeros((K, K), dtype=int)
    for t_val, p_val in zip(true_s, pred_s):
        if 0 <= t_val < K and 0 <= p_val < K:
            conf[t_val, p_val] += 1

    row_ind, col_ind = linear_sum_assignment(-conf)
    perm = np.arange(K, dtype=int)
    for r, c in zip(row_ind, col_ind):
        perm[c] = r

    return perm[pred_s], perm


def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Pure NumPy computation of the Hubert-Arabie Adjusted Rand Index (ARI)."""
    t = np.asarray(labels_true, dtype=int).ravel()
    p = np.asarray(labels_pred, dtype=int).ravel()
    n = t.shape[0]
    if n < 2:
        return 1.0

    _, t_inv = np.unique(t, return_inverse=True)
    _, p_inv = np.unique(p, return_inverse=True)
    n_t = int(t_inv.max()) + 1
    n_p = int(p_inv.max()) + 1

    cont = np.zeros((n_t, n_p), dtype=np.int64)
    np.add.at(cont, (t_inv, p_inv), 1)

    def comb2(arr: np.ndarray) -> float:
        return float(np.sum(arr * (arr - 1) // 2))

    sum_comb_c = comb2(cont)
    sum_comb_a = comb2(cont.sum(axis=1))
    sum_comb_b = comb2(cont.sum(axis=0))
    total_comb = float(n * (n - 1) // 2)

    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb_c - expected) < 1e-12 else 0.0
    return float((sum_comb_c - expected) / denom)


def state_recovery_metrics(
    dataset: PanelDataset,
    pred_states_list: List[np.ndarray],
    n_states: Optional[int] = None,
    align_labels: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate latent state recovery against ground-truth states stored in `dataset`.
    Returns accuracy, macro-F1, ARI, confusion matrix, and permutation mapping.
    """
    if any(seq.states is None for seq in dataset):
        raise ValueError("All sequences must contain ground-truth `states` for state recovery.")

    y_true = np.concatenate([seq.states for seq in dataset])
    y_pred = np.concatenate(pred_states_list)
    K = int(n_states) if n_states is not None else int(max(y_true.max(), y_pred.max()) + 1)

    if align_labels:
        y_aligned, perm = match_states_to_truth(y_true, y_pred, n_states=K)
    else:
        y_aligned = y_pred
        perm = np.arange(K, dtype=int)

    acc = float(np.mean(y_true == y_aligned))
    ari = adjusted_rand_index(y_true, y_pred)

    conf = np.zeros((K, K), dtype=int)
    for tv, pv in zip(y_true, y_aligned):
        conf[tv, pv] += 1

    f1s: List[float] = []
    for k in range(K):
        tp = float(conf[k, k])
        fp = float(conf[:, k].sum() - tp)
        fn = float(conf[k, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)

    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)),
        "ari": ari,
        "confusion_matrix": conf,
        "label_mapping": perm,
    }


def calibration_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """
    Decile/quantile calibration table comparing observed vs predicted averages.
    """
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()
    order = np.argsort(y_p)
    splits = np.array_split(order, min(n_bins, len(y_p)))

    rows = []
    for b_idx, idx in enumerate(splits, start=1):
        obs_mean = float(np.mean(y_t[idx]))
        pred_mean = float(np.mean(y_p[idx]))
        rows.append(
            {
                "bin": b_idx,
                "n_obs": int(len(idx)),
                "mean_observed": obs_mean,
                "mean_predicted": pred_mean,
                "ratio_pred_to_obs": pred_mean / obs_mean if abs(obs_mean) > 1e-12 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def out_of_sample_metrics(
    model: UnbalancedGLMHMM,
    test_dataset: PanelDataset,
    mode: str = "predicted",
    include_dropout: bool = False,
    reference_dispersion: Optional[float] = None,
) -> Dict[str, float]:
    """
    Evaluate out-of-sample predictive performance on a held-out PanelDataset.
    Uses causal one-step-ahead forecasts (`mode="predicted"`) by default.
    """
    preds = np.concatenate(
        model.predict(test_dataset, mode=mode, include_dropout=include_dropout)
    )
    y_true, _, _, weights, trials = test_dataset.stacked_emission_arrays()

    if reference_dispersion is not None:
        eval_disp = float(reference_dispersion)
    elif model.dispersions_ is not None:
        eval_disp = float(np.mean(model.dispersions_))
    else:
        eval_disp = 1.0

    total_dev = model.family.deviance(
        y=y_true,
        mu=preds,
        weights=weights,
        dispersion=eval_disp,
        trials=trials,
    )
    mean_dev = total_dev / max(float(np.sum(weights)), 1.0)
    rmse = float(np.sqrt(np.average((y_true - preds) ** 2, weights=weights)))
    mae = float(np.average(np.abs(y_true - preds), weights=weights))
    ll = model.score(test_dataset, include_dropout=include_dropout)
    sum_y = float(np.sum(weights * y_true))
    cal_ratio = float(np.sum(weights * preds)) / sum_y if abs(sum_y) > 1e-12 else np.nan

    return {
        "oos_loglik": ll,
        "oos_loglik_per_obs": ll / max(test_dataset.n_obs, 1),
        "total_deviance": total_dev,
        "mean_deviance": mean_dev,
        "rmse": rmse,
        "mae": mae,
        "calibration_ratio": cal_ratio,
    }


def compare_models(
    models: Dict[str, UnbalancedGLMHMM],
    train_dataset: PanelDataset,
    test_dataset: Optional[PanelDataset] = None,
    predict_mode: str = "predicted",
    include_dropout_oos: bool = False,
    reference_dispersion: Optional[float] = None,
) -> pd.DataFrame:
    """
    Build a publication-ready comparison table across candidate models
    (LogLik, n_params, AIC, BIC, and optional out-of-sample metrics).

    For Negative Binomial models, uses a shared `reference_dispersion`
    (defaulting to the first model's dispersion) so deviances remain comparable.
    """
    shared_disp = reference_dispersion
    if shared_disp is None and len(models) > 0:
        first_mod = next(iter(models.values()))
        if first_mod.family.name == "negative_binomial" and first_mod.dispersions_ is not None:
            shared_disp = float(np.mean(first_mod.dispersions_))

    rows = []
    for name, mod in models.items():
        row: Dict[str, Any] = {
            "model": name,
            "n_states": mod.n_states,
            "n_params": mod.n_parameters,
            "train_loglik": mod.loglik_,
            "aic": mod.aic(train_dataset),
            "bic": mod.bic(train_dataset),
            "converged": mod.converged_,
            "n_iter": mod.n_iter_,
        }
        if test_dataset is not None:
            oos = out_of_sample_metrics(
                mod,
                test_dataset,
                mode=predict_mode,
                include_dropout=include_dropout_oos,
                reference_dispersion=shared_disp,
            )
            row.update(oos)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def cluster_bootstrap_ci(
    model_factory: Callable[[int], UnbalancedGLMHMM],
    dataset: PanelDataset,
    n_boot: int = 100,
    alpha: float = 0.05,
    random_state: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Entity-level (cluster) nonparametric bootstrap for standard errors and
    percentile confidence intervals of emission coefficients beta_k,
    preserving longitudinal correlation within each entity.

    Parameters
    ----------
    model_factory : callable(seed) -> UnbalancedGLMHMM
        Factory function returning a fresh unfitted U-GLM-HMM instance.
    dataset : PanelDataset
    n_boot : int, default=100
    alpha : float, default=0.05
        Significance level (e.g., 0.05 for 95% CI).
    """
    rng = np.random.default_rng(random_state)
    M = dataset.n_entities
    beta_samples: List[np.ndarray] = []
    disp_samples: List[np.ndarray] = []

    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        boot_seqs = [dataset[int(j)] for j in idx]
        boot_data = PanelDataset(
            boot_seqs,
            feature_names_emit=dataset.feature_names_emit,
            feature_names_trans=dataset.feature_names_trans,
            feature_names_init=dataset.feature_names_init,
            feature_names_dropout=dataset.feature_names_dropout,
        )
        try:
            mod = model_factory(int(rng.integers(0, 1_000_000)))
            mod.fit(boot_data)
            if mod.betas_ is not None:
                beta_samples.append(mod.betas_.copy())
            if mod.dispersions_ is not None:
                disp_samples.append(mod.dispersions_.copy())
        except Exception:
            continue

    if len(beta_samples) < 2:
        raise RuntimeError("Insufficient successful bootstrap replications to compute SE/CI.")

    betas_arr = np.stack(beta_samples, axis=0)  # (B_ok, K, p)
    disps_arr = np.stack(disp_samples, axis=0)  # (B_ok, K)
    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)

    return {
        "n_successful": int(betas_arr.shape[0]),
        "beta_mean": np.mean(betas_arr, axis=0),
        "beta_se": np.std(betas_arr, axis=0, ddof=1),
        "beta_ci_lower": np.percentile(betas_arr, low_q, axis=0),
        "beta_ci_upper": np.percentile(betas_arr, high_q, axis=0),
        "dispersion_se": np.std(disps_arr, axis=0, ddof=1),
        "dispersion_ci_lower": np.percentile(disps_arr, low_q, axis=0),
        "dispersion_ci_upper": np.percentile(disps_arr, high_q, axis=0),
    }


def evaluate_monte_carlo(
    estimates: np.ndarray,
    true_params: np.ndarray,
    ci_lower: Optional[np.ndarray] = None,
    ci_upper: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute Monte Carlo Bias, RMSE, Empirical SE, and optional Empirical Coverage
    across R replications of shape (R, ...).
    """
    est = np.asarray(estimates, dtype=float)
    truth = np.asarray(true_params, dtype=float)
    diff = est - truth[None, ...]

    out: Dict[str, np.ndarray] = {
        "mean_estimate": np.mean(est, axis=0),
        "bias": np.mean(diff, axis=0),
        "rmse": np.sqrt(np.mean(diff ** 2, axis=0)),
        "empirical_se": np.std(est, axis=0, ddof=1),
    }
    if ci_lower is not None and ci_upper is not None:
        lo = np.asarray(ci_lower, dtype=float)
        hi = np.asarray(ci_upper, dtype=float)
        covered = (truth[None, ...] >= lo) & (truth[None, ...] <= hi)
        out["empirical_coverage"] = np.mean(covered, axis=0)
    return out


def bspline_basis(
    x: np.ndarray,
    df: int = 4,
    degree: int = 3,
    include_intercept: bool = False,
) -> Tuple[np.ndarray, List[str]]:
    """
    Construct a smooth B-spline design matrix for a 1D continuous covariate,
    enabling interpretable nonlinear effects within state-specific GLMs.
    """
    x_arr = np.asarray(x, dtype=float).ravel()
    if df <= degree:
        raise ValueError("df must be strictly greater than spline degree.")

    n_internal = df - degree - (1 if include_intercept else 0)
    x_min, x_max = float(np.min(x_arr)), float(np.max(x_arr))
    if n_internal > 0:
        quantiles = np.linspace(0.0, 1.0, n_internal + 2)[1:-1]
        internal_knots = np.quantile(x_arr, quantiles)
    else:
        internal_knots = np.empty(0, dtype=float)

    knots = np.concatenate(
        [np.repeat(x_min, degree + 1), internal_knots, np.repeat(x_max, degree + 1)]
    )
    n_basis = len(knots) - degree - 1
    eye = np.eye(n_basis, dtype=float)
    basis = np.column_stack(
        [BSpline(knots, eye[j], degree, extrapolate=True)(x_arr) for j in range(n_basis)]
    )

    if not include_intercept:
        basis = basis[:, 1:]

    names = [f"spline_{j + 1}" for j in range(basis.shape[1])]
    return basis, names