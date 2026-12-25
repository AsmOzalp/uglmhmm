"""
Data-generating processes (DGP) and the four benchmark validation scenarios
for Unbalanced Generalized Linear Model-Hidden Markov Models (U-GLM-HMM):
    Scenario 1: Balanced baseline panel
    Scenario 2: Random entry & exit (unbalanced panel)
    Scenario 3: Varying exposures & irregular inter-observation time gaps
    Scenario 4: State-dependent informative exit / non-renewal (MNAR)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.special import expit, logsumexp

from .data import PanelDataset, PanelSequence
from .families import ExponentialFamily, get_family


def sample_emission(
    family: ExponentialFamily,
    eta: np.ndarray,
    dispersion: float,
    offset: Optional[np.ndarray],
    trials: Optional[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw random observations from any supported exponential family."""
    total = eta if offset is None else eta + offset
    mu = family.mean(eta, offset=offset, trials=trials)
    name = family.name

    if name == "poisson":
        return rng.poisson(lam=np.clip(mu, 1e-12, 1e9)).astype(float)

    if name == "negative_binomial":
        alpha = max(float(dispersion), 1e-6)
        r = 1.0 / alpha
        # Exact Gamma-Poisson mixture (supports arbitrary real r > 0)
        lam = rng.gamma(shape=r, scale=np.maximum(mu, 1e-12) / r)
        return rng.poisson(lam=np.clip(lam, 1e-12, 1e9)).astype(float)

    if name == "binomial":
        n = np.ones_like(mu, dtype=int) if trials is None else np.rint(trials).astype(int)
        p = expit(np.clip(total, -30.0, 30.0))
        return rng.binomial(n=n, p=p).astype(float)

    if name == "gaussian":
        sigma = np.sqrt(max(float(dispersion), 1e-8))
        return rng.normal(loc=mu, scale=sigma)

    if name == "gamma":
        phi = max(float(dispersion), 1e-6)
        shape = 1.0 / phi
        scale = np.maximum(mu, 1e-12) * phi
        return rng.gamma(shape=shape, scale=scale)

    if name == "inverse_gaussian":
        phi = max(float(dispersion), 1e-6)
        return rng.wald(mean=np.maximum(mu, 1e-12), scale=1.0 / phi)

    if name == "tweedie":
        p = float(getattr(family, "power", 1.5))
        phi = max(float(dispersion), 1e-6)
        lam = (np.maximum(mu, 1e-12) ** (2.0 - p)) / (phi * (2.0 - p))
        alpha_g = (2.0 - p) / (p - 1.0)
        theta_g = phi * (p - 1.0) * (np.maximum(mu, 1e-12) ** (p - 1.0))

        n_claims = rng.poisson(lam=np.clip(lam, 0.0, 1e7))
        y = np.zeros_like(mu, dtype=float)
        pos = n_claims > 0
        if np.any(pos):
            y[pos] = rng.gamma(shape=n_claims[pos] * alpha_g, scale=theta_g[pos])
        return y

    raise ValueError(f"Sampling not implemented for family '{name}'.")


def _compute_transition_probs(
    l: int,
    z_t: np.ndarray,
    n_states: int,
    transition_type: str,
    Q: Optional[np.ndarray],
    trans_intercepts: Optional[np.ndarray],
    trans_slopes: Optional[np.ndarray],
    parameterization: str,
) -> np.ndarray:
    """Compute next-state probability vector P(C_t = . | C_{t-1} = l, z_t)."""
    if transition_type == "homogeneous":
        assert Q is not None
        return Q[l]

    assert trans_intercepts is not None and trans_slopes is not None
    eta = np.zeros(n_states, dtype=float)
    if parameterization == "source_shared":
        lin = float(z_t @ trans_slopes[l]) if z_t.size > 0 else 0.0
        eta[:-1] = trans_intercepts[l] + lin
    else:
        lin = (trans_slopes[l] @ z_t) if z_t.size > 0 else np.zeros(n_states - 1)
        eta[:-1] = trans_intercepts[l] + lin

    eta = np.clip(eta, -30.0, 30.0)
    return np.exp(eta - float(logsumexp(eta)))


def simulate_panel(
    n_entities: int = 300,
    T_max: int = 8,
    n_states: int = 2,
    family: Union[str, ExponentialFamily] = "poisson",
    family_kwargs: Optional[Dict[str, Any]] = None,
    betas: Optional[np.ndarray] = None,
    dispersions: Optional[np.ndarray] = None,
    pi: Optional[np.ndarray] = None,
    init_zeta: Optional[np.ndarray] = None,
    transition_type: str = "homogeneous",
    parameterization: str = "source_shared",
    Q: Optional[np.ndarray] = None,
    trans_intercepts: Optional[np.ndarray] = None,
    trans_slopes: Optional[np.ndarray] = None,
    ar_transform: Optional[Callable[[float], float]] = None,
    include_log_delta_t: bool = False,
    entry_exit_mode: str = "random_unbalanced",
    min_length: int = 1,
    dropout_omegas: Optional[np.ndarray] = None,
    varying_exposure: bool = False,
    irregular_gaps: bool = False,
    binomial_trials: int = 1,
    random_state: Optional[int] = 42,
) -> Tuple[PanelDataset, Dict[str, Any]]:
    """
    Simulate an unbalanced longitudinal panel from a known U-GLM-HMM DGP.

    Returns
    -------
    dataset : PanelDataset
        Simulated dataset with ground-truth latent states stored in `seq.states`.
    truth : dict
        Dictionary containing true parameters for Monte Carlo evaluation.
    """
    fam = get_family(family, **(family_kwargs or {}))
    rng = np.random.default_rng(random_state)
    K = int(n_states)

    # Default emission parameters (intercept + 2 covariates)
    if betas is None:
        if fam.name == "gaussian":
            intercepts = np.linspace(-2.0, 2.0, K)
            b1 = np.linspace(0.4, 1.2, K)
            b2 = np.linspace(-0.8, 0.3, K)
        elif fam.name == "binomial":
            intercepts = np.linspace(-1.8, 1.2, K)
            b1 = np.linspace(0.3, 0.9, K)
            b2 = np.linspace(-0.6, 0.4, K)
        elif fam.name in ("gamma", "inverse_gaussian"):
            intercepts = np.linspace(0.5, 2.2, K)
            b1 = np.linspace(0.2, 0.7, K)
            b2 = np.linspace(-0.4, 0.3, K)
        else:
            intercepts = np.linspace(-1.4, 0.6, K)
            b1 = np.linspace(0.25, 0.75, K)
            b2 = np.linspace(-0.45, 0.25, K)
        betas = np.column_stack([intercepts, b1, b2])
    else:
        betas = np.asarray(betas, dtype=float)
    p_emit = betas.shape[1]

    if dispersions is None:
        if fam.name == "gaussian":
            dispersions = np.linspace(0.4, 1.0, K)
        elif fam.name == "negative_binomial":
            dispersions = np.linspace(0.25, 0.7, K)
        elif fam.name in ("gamma", "inverse_gaussian"):
            dispersions = np.linspace(0.2, 0.5, K)
        elif fam.name == "tweedie":
            dispersions = np.linspace(0.6, 1.2, K)
        else:
            dispersions = np.ones(K, dtype=float)
    else:
        dispersions = np.asarray(dispersions, dtype=float)

    if pi is None:
        pi = np.full(K, 1.0 / K, dtype=float)
    else:
        pi = np.asarray(pi, dtype=float)
        pi = pi / np.sum(pi)

    if transition_type == "homogeneous":
        if Q is None:
            Q = np.full((K, K), 0.15 / max(K - 1, 1), dtype=float)
            np.fill_diagonal(Q, 0.85)
        else:
            Q = np.asarray(Q, dtype=float)
    else:
        # Build default intercepts & slopes for heterogeneous / autoregressive
        n_cov_trans = max(p_emit - 1, 1)
        extra_cols = (1 if transition_type == "autoregressive" else 0) + (
            1 if include_log_delta_t else 0
        )
        p_z = n_cov_trans + extra_cols

        if trans_intercepts is None:
            trans_intercepts = np.full((K, K - 1), -1.0, dtype=float)
            for l in range(K - 1):
                trans_intercepts[l, l] = 1.6
            trans_intercepts[K - 1, :] = -1.6
        else:
            trans_intercepts = np.asarray(trans_intercepts, dtype=float)

        if trans_slopes is None:
            if parameterization == "source_shared":
                trans_slopes = np.zeros((K, p_z), dtype=float)
                trans_slopes[:, 0] = np.linspace(-0.5, 0.5, K)
                if transition_type == "autoregressive":
                    ar_idx = n_cov_trans
                    trans_slopes[:, ar_idx] = np.linspace(-0.6, -0.3, K)
                if include_log_delta_t:
                    trans_slopes[:, -1] = np.linspace(-0.4, 0.4, K)
            else:
                trans_slopes = np.zeros((K, K - 1, p_z), dtype=float)
                for l in range(K):
                    for k in range(K - 1):
                        trans_slopes[l, k, 0] = 0.4 if l == k else -0.4
                        if transition_type == "autoregressive":
                            trans_slopes[l, k, n_cov_trans] = -0.5
                        if include_log_delta_t:
                            trans_slopes[l, k, -1] = -0.35 if l == k else 0.25
        else:
            trans_slopes = np.asarray(trans_slopes, dtype=float)

    if entry_exit_mode == "informative_dropout" and dropout_omegas is None:
        # Higher states have substantially higher exit probability
        base_logits = np.linspace(-2.4, -0.5, K)
        slope_z = np.full(K, 0.35, dtype=float)
        dropout_omegas = np.column_stack([base_logits, slope_z])

    ar_fn = ar_transform if ar_transform is not None else (lambda y_val: float(y_val))

    sequences: List[PanelSequence] = []
    feature_names_emit = ["intercept"] + [f"x_{j}" for j in range(1, p_emit)]
    feature_names_trans = [f"x_{j}" for j in range(1, p_emit)] if transition_type != "homogeneous" else None
    feature_names_init = ["intercept", "w_entry"] if init_zeta is not None else None
    feature_names_dropout = (
        ["intercept", "z_exit"] if entry_exit_mode == "informative_dropout" else None
    )

    for i in range(n_entities):
        # Determine potential entry time a_i and target horizon
        if entry_exit_mode == "balanced":
            a_i = 0
            horizon = T_max
        elif entry_exit_mode == "random_unbalanced":
            a_i = int(rng.integers(0, max(1, T_max // 2)))
            max_len_allowed = T_max - a_i
            low_len = min(min_length, max_len_allowed)
            horizon = int(rng.integers(low_len, max_len_allowed + 1))
        elif entry_exit_mode == "informative_dropout":
            a_i = int(rng.integers(0, max(1, T_max // 3)))
            horizon = T_max - a_i
        else:
            raise ValueError(
                "entry_exit_mode must be 'balanced', 'random_unbalanced', or 'informative_dropout'."
            )

        # Entry covariates W_{i, a_i}
        W_init = None
        if init_zeta is not None:
            w_val = float(rng.normal(0.0, 1.0))
            W_init = np.array([1.0, w_val], dtype=float)
            eta_init = np.zeros(K, dtype=float)
            eta_init[:-1] = init_zeta @ W_init
            pi_i = np.exp(eta_init - float(logsumexp(eta_init)))
        else:
            pi_i = pi

        # Pre-generate candidate timestamps, covariates, exposures
        if irregular_gaps and horizon > 1:
            gaps = rng.choice([0.5, 1.0, 2.0, 3.0], size=horizon - 1, p=[0.2, 0.45, 0.25, 0.1])
            times = float(a_i) + np.concatenate([[0.0], np.cumsum(gaps)])
        else:
            times = np.arange(a_i, a_i + horizon, dtype=float)

        X_cov = rng.normal(0.0, 1.0, size=(horizon, p_emit - 1))
        X_full = np.column_stack([np.ones(horizon, dtype=float), X_cov]) if p_emit > 1 else np.ones((horizon, 1))
        X_trans = X_cov.copy() if transition_type != "homogeneous" else None

        if varying_exposure and fam.name in ("poisson", "negative_binomial", "tweedie"):
            exposure = rng.uniform(0.25, 1.5, size=horizon)
            offset = np.log(exposure)
        else:
            exposure = None
            offset = np.zeros(horizon, dtype=float)

        trials = (
            np.full(horizon, float(binomial_trials), dtype=float)
            if fam.name == "binomial"
            else np.ones(horizon, dtype=float)
        )

        Z_drop_full = (
            np.column_stack([np.ones(horizon, dtype=float), rng.normal(0.0, 1.0, size=horizon)])
            if entry_exit_mode == "informative_dropout"
            else None
        )

        states_list: List[int] = []
        y_list: List[float] = []
        drop_list: List[float] = []

        for t in range(horizon):
            if t == 0:
                c_t = int(rng.choice(K, p=pi_i))
            else:
                z_parts: List[np.ndarray] = []
                if transition_type != "homogeneous":
                    z_parts.append(X_cov[t])
                if transition_type == "autoregressive":
                    z_parts.append(np.array([ar_fn(y_list[-1])], dtype=float))
                if include_log_delta_t and transition_type != "homogeneous":
                    dt = max(float(times[t] - times[t - 1]), 1e-12)
                    z_parts.append(np.array([np.log(dt)], dtype=float))
                z_t = np.concatenate(z_parts) if z_parts else np.empty(0, dtype=float)

                probs_t = _compute_transition_probs(
                    l=states_list[-1],
                    z_t=z_t,
                    n_states=K,
                    transition_type=transition_type,
                    Q=Q,
                    trans_intercepts=trans_intercepts,
                    trans_slopes=trans_slopes,
                    parameterization=parameterization,
                )
                c_t = int(rng.choice(K, p=probs_t))

            eta_t = np.array([float(X_full[t] @ betas[c_t])], dtype=float)
            y_t = float(
                sample_emission(
                    family=fam,
                    eta=eta_t,
                    dispersion=float(dispersions[c_t]),
                    offset=np.array([offset[t]], dtype=float),
                    trials=np.array([trials[t]], dtype=float),
                    rng=rng,
                )[0]
            )

            states_list.append(c_t)
            y_list.append(y_t)

            if entry_exit_mode == "informative_dropout":
                assert dropout_omegas is not None and Z_drop_full is not None
                p_exit = float(expit(float(Z_drop_full[t] @ dropout_omegas[c_t])))
                d_t = float(rng.binomial(1, p_exit))
                drop_list.append(d_t)
                if d_t == 1.0:
                    break

        T_i = len(y_list)
        sequences.append(
            PanelSequence(
                entity_id=i,
                y=np.array(y_list, dtype=float),
                X=X_full[:T_i],
                X_trans=None if X_trans is None else X_trans[:T_i],
                W_init=W_init,
                Z_dropout=None if Z_drop_full is None else Z_drop_full[:T_i],
                dropout=np.array(drop_list, dtype=float) if drop_list else None,
                exposure=None if exposure is None else exposure[:T_i],
                offset=offset[:T_i],
                trials=trials[:T_i],
                time=times[:T_i],
                states=np.array(states_list, dtype=int),
            )
        )

    dataset = PanelDataset(
        sequences=sequences,
        feature_names_emit=feature_names_emit,
        feature_names_trans=feature_names_trans,
        feature_names_init=feature_names_init,
        feature_names_dropout=feature_names_dropout,
    )

    truth = {
        "family": fam.name,
        "n_states": K,
        "betas": betas,
        "dispersions": dispersions,
        "pi": pi,
        "init_zeta": init_zeta,
        "Q": Q,
        "trans_intercepts": trans_intercepts,
        "trans_slopes": trans_slopes,
        "dropout_omegas": dropout_omegas,
        "entry_exit_mode": entry_exit_mode,
        "transition_type": transition_type,
        "parameterization": parameterization,
    }
    return dataset, truth


def generate_scenario(
    scenario_id: int,
    family: Union[str, ExponentialFamily] = "poisson",
    family_kwargs: Optional[Dict[str, Any]] = None,
    n_entities: int = 350,
    T_max: int = 8,
    n_states: int = 2,
    random_state: Optional[int] = 42,
) -> Tuple[PanelDataset, Dict[str, Any]]:
    """
    Preset generator for the four validation scenarios in the U-GLM-HMM plan:
        1: Balanced baseline (reproduces classical GLM-HMM setting)
        2: Random entry & exit (unbalanced panel with variable T_i)
        3: Varying exposure & irregular time gaps (with log Delta_{i,t})
        4: State-dependent informative dropout / non-renewal (MNAR)
    """
    if scenario_id == 1:
        return simulate_panel(
            n_entities=n_entities,
            T_max=T_max,
            n_states=n_states,
            family=family,
            family_kwargs=family_kwargs,
            transition_type="homogeneous",
            entry_exit_mode="balanced",
            varying_exposure=False,
            irregular_gaps=False,
            random_state=random_state,
        )
    if scenario_id == 2:
        return simulate_panel(
            n_entities=n_entities,
            T_max=T_max,
            n_states=n_states,
            family=family,
            family_kwargs=family_kwargs,
            transition_type="heterogeneous",
            parameterization="source_shared",
            entry_exit_mode="random_unbalanced",
            min_length=1,
            varying_exposure=False,
            irregular_gaps=False,
            random_state=random_state,
        )
    if scenario_id == 3:
        return simulate_panel(
            n_entities=n_entities,
            T_max=T_max,
            n_states=n_states,
            family=family,
            family_kwargs=family_kwargs,
            transition_type="heterogeneous",
            parameterization="source_shared",
            include_log_delta_t=True,
            entry_exit_mode="random_unbalanced",
            min_length=2,
            varying_exposure=True,
            irregular_gaps=True,
            random_state=random_state,
        )
    if scenario_id == 4:
        return simulate_panel(
            n_entities=n_entities,
            T_max=T_max,
            n_states=n_states,
            family=family,
            family_kwargs=family_kwargs,
            transition_type="autoregressive",
            parameterization="source_shared",
            entry_exit_mode="informative_dropout",
            varying_exposure=True,
            irregular_gaps=False,
            random_state=random_state,
        )
    raise ValueError("scenario_id must be 1, 2, 3, or 4.")