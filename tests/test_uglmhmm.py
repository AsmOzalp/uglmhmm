r"""
Unit and integration tests for the uglmhmm package.
Run from D:\ using: python -m pytest uglmhmm/tests/test_uglmhmm.py -v
"""

import itertools
import numpy as np
import pytest

from uglmhmm import (
    AutoregressiveUGLMHMM,
    HeterogeneousUGLMHMM,
    HomogeneousUGLMHMM,
    PanelDataset,
    PanelSequence,
    bspline_basis,
    compare_models,
    forward_backward_log,
    generate_scenario,
    out_of_sample_metrics,
    simulate_panel,
    state_recovery_metrics,
)


def test_forward_backward_exact_bruteforce():
    """Verify log-space Forward-Backward matches brute-force enumeration."""
    rng = np.random.default_rng(123)
    T, K = 4, 3
    pi = np.array([0.5, 0.3, 0.2])
    Q = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.15, 0.65, 0.2],
            [0.1, 0.3, 0.6],
        ]
    )
    log_pi = np.log(pi)
    log_trans = np.broadcast_to(np.log(Q)[None, :, :], (T - 1, K, K)).copy()
    log_emit = rng.normal(-2.0, 1.0, size=(T, K))

    ll, gamma, xi = forward_backward_log(log_pi, log_emit, log_trans)

    # Brute-force enumeration over all K^T paths
    joint_probs = []
    paths = list(itertools.product(range(K), repeat=T))
    for path in paths:
        lp = log_pi[path[0]] + log_emit[0, path[0]]
        for t in range(1, T):
            lp += log_trans[t - 1, path[t - 1], path[t]] + log_emit[t, path[t]]
        joint_probs.append(np.exp(lp))

    joint_probs = np.array(joint_probs)
    exact_ll = float(np.log(np.sum(joint_probs)))
    post = joint_probs / np.sum(joint_probs)

    assert np.isclose(ll, exact_ll, atol=1e-10)
    assert np.allclose(gamma.sum(axis=1), 1.0, atol=1e-10)
    assert np.allclose(xi.sum(axis=(1, 2)), 1.0, atol=1e-10)

    # Verify marginal gamma[t, k]
    for t in range(T):
        for k in range(K):
            exact_g = sum(p for p, path in zip(post, paths) if path[t] == k)
            assert np.isclose(gamma[t, k], exact_g, atol=1e-10)


def test_single_observation_sequence():
    """Verify T_i = 1 entities are handled cleanly without padding."""
    log_pi = np.log([0.4, 0.6])
    log_emit = np.array([[-1.2, -0.3]])
    log_trans = np.zeros((0, 2, 2))

    ll, gamma, xi = forward_backward_log(log_pi, log_emit, log_trans)
    assert np.isfinite(ll)
    assert gamma.shape == (1, 2)
    assert xi.shape == (0, 2, 2)
    assert np.isclose(gamma.sum(), 1.0)


@pytest.mark.parametrize(
    "family_name,family_kwargs",
    [
        ("poisson", {}),
        ("negative_binomial", {}),
        ("binomial", {}),
        ("gaussian", {}),
        ("gamma", {}),
        ("inverse_gaussian", {}),
        ("tweedie", {"power": 1.5}),
    ],
)
def test_all_seven_families_unbalanced_fit(family_name, family_kwargs):
    """Every exponential family should fit and predict cleanly on an unbalanced panel."""
    n_ent = 45 if family_name == "tweedie" else 80
    dataset, _ = simulate_panel(
        n_entities=n_ent,
        T_max=5,
        n_states=2,
        family=family_name,
        family_kwargs=family_kwargs,
        entry_exit_mode="random_unbalanced",
        min_length=1,
        binomial_trials=5,
        random_state=7,
    )
    model = HomogeneousUGLMHMM(
        n_states=2,
        family=family_name,
        family_kwargs=family_kwargs,
        n_init=1,
        max_iter=25,
        random_state=7,
    )
    model.fit(dataset)

    assert np.isfinite(model.loglik_)
    assert model.betas_.shape == (2, 3)
    preds = model.predict(dataset, mode="predicted")
    assert len(preds) == dataset.n_entities
    assert all(np.all(np.isfinite(p)) for p in preds)


@pytest.mark.parametrize("param_mode", ["source_shared", "source_target"])
def test_heterogeneous_and_autoregressive_with_gaps(param_mode):
    """Test heterogeneous and autoregressive transitions with log(delta_t) and covariate init."""
    dataset, _ = generate_scenario(
        scenario_id=3, family="poisson", n_entities=120, T_max=6, random_state=19
    )

    het = HeterogeneousUGLMHMM(
        n_states=2,
        family="poisson",
        parameterization=param_mode,
        include_log_delta_t=True,
        covariate_initial=True,
        n_init=1,
        max_iter=30,
        random_state=19,
    ).fit(dataset)

    ar = AutoregressiveUGLMHMM(
        n_states=2,
        family="poisson",
        parameterization=param_mode,
        ar_transform="log1p",
        include_log_delta_t=True,
        n_init=1,
        max_iter=30,
        random_state=19,
    ).fit(dataset)

    assert np.isfinite(het.loglik_)
    assert np.isfinite(ar.loglik_)
    assert not het.transition_model.odds_ratios().empty
    assert not ar.transition_model.odds_ratios().empty


def test_informative_dropout_scenario4():
    """Verify joint emission + informative exit (non-renewal) estimation."""
    dataset, _ = generate_scenario(
        scenario_id=4, family="poisson", n_entities=150, T_max=7, random_state=31
    )
    model = AutoregressiveUGLMHMM(
        n_states=2,
        family="poisson",
        informative_dropout=True,
        n_init=2,
        max_iter=40,
        random_state=31,
    ).fit(dataset)

    assert model.dropout_model is not None
    assert model.dropout_model.omegas_ is not None
    # Higher risk state (state 1) should have higher exit intercept than low risk state (state 0)
    assert model.dropout_model.omegas_[1, 0] > model.dropout_model.omegas_[0, 0]


def test_parameter_and_state_recovery_unbalanced_gaussian():
    """Verify strong state recovery and accurate beta recovery on unbalanced Gaussian panel."""
    betas_true = np.array([[-2.0, 0.5, -0.5], [2.5, 1.2, 0.6]])
    disps_true = np.array([0.4, 0.5])
    dataset, _ = simulate_panel(
        n_entities=250,
        T_max=6,
        n_states=2,
        family="gaussian",
        betas=betas_true,
        dispersions=disps_true,
        entry_exit_mode="random_unbalanced",
        min_length=1,
        random_state=99,
    )
    train_ds, test_ds = dataset.train_test_split_by_entity(test_size=0.2, random_state=99)

    mod1 = HomogeneousUGLMHMM(n_states=1, family="gaussian", random_state=1).fit(train_ds)
    mod2 = HomogeneousUGLMHMM(
        n_states=2, family="gaussian", n_init=3, max_iter=100, random_state=1
    ).fit(train_ds)

    # BIC should strongly favor K=2 over K=1
    assert mod2.bic(train_ds) < mod1.bic(train_ds)
    assert np.allclose(mod2.betas_, betas_true, atol=0.25)

    pred_states = mod2.predict_states(test_ds, method="viterbi")
    rec = state_recovery_metrics(test_ds, pred_states, n_states=2)
    assert rec["accuracy"] > 0.90

    oos = out_of_sample_metrics(mod2, test_ds, mode="predicted")
    assert np.isfinite(oos["mean_deviance"])

    tbl = compare_models({"K1": mod1, "K2": mod2}, train_ds, test_ds)
    assert tbl.loc["K2", "mean_deviance"] < tbl.loc["K1", "mean_deviance"]


def test_bspline_basis_shape():
    x = np.linspace(0.0, 10.0, 50)
    B, names = bspline_basis(x, df=5, degree=3)
    assert B.shape == (50, 5)
    assert len(names) == 5
    
def test_diagonal_reference_permutation_invariance_k3():
    """Verify exact label-permutation invariance of diagonal_reference transitions for K=3."""
    from uglmhmm import HeterogeneousTransitionModel

    rng = np.random.default_rng(55)
    dataset, _ = simulate_panel(
        n_entities=20, T_max=5, n_states=3, family="gaussian",
        transition_type="heterogeneous", random_state=55
    )
    trans = HeterogeneousTransitionModel(
        n_states=3, parameterization="diagonal_reference", l2_reg=0.05
    )
    trans.initialize(dataset, rng)

    seq = dataset[0]
    Q_before = np.exp(trans.log_transition_matrices(seq))  # (T_i-1, 3, 3)

    order = np.array([2, 0, 1])
    trans.reorder_states(order)
    Q_after = np.exp(trans.log_transition_matrices(seq))

    # Exact permutation identity: Q_after[t, new_l, new_k] == Q_before[t, order[new_l], order[new_k]]
    Q_expected = Q_before[:, order, :][:, :, order]
    assert np.allclose(Q_after, Q_expected, atol=1e-12)


def test_penalized_loglik_monotonicity():
    """Verify penalized marginal log-likelihood is monotonically non-decreasing during U-EM."""
    dataset, _ = generate_scenario(
        scenario_id=3, family="poisson", n_entities=100, T_max=6, random_state=21
    )
    model = HeterogeneousUGLMHMM(
        n_states=2,
        family="poisson",
        parameterization="diagonal_reference",
        include_log_delta_t=True,
        emission_l2_reg=0.05,
        transition_l2_reg=0.1,
        n_init=1,
        max_iter=40,
        random_state=21,
    ).fit(dataset)

    hist = np.array(model.penalized_loglik_history_)
    diffs = np.diff(hist)
    assert np.all(diffs >= -1e-6), f"Non-monotone penalized LL steps detected: min diff = {diffs.min()}"


def test_lexicographic_state_ordering_equal_means():
    """Verify state ordering breaks equal-mean ties by ascending dispersion."""
    dataset, _ = simulate_panel(
        n_entities=30, T_max=4, n_states=2, family="gaussian", random_state=12
    )
    model = HomogeneousUGLMHMM(n_states=2, family="gaussian", order_states=False, n_init=1, max_iter=5).fit(dataset)
    # Force identical betas but reversed dispersions (state 0 has larger dispersion than state 1)
    model.betas_ = np.array([[1.0, 0.5, -0.2], [1.0, 0.5, -0.2]])
    model.dispersions_ = np.array([2.5, 0.3])
    model._apply_state_ordering(dataset, [], model.reference_x_, model.reference_u_)

    assert model.dispersions_[0] < model.dispersions_[1]