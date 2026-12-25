"""
Numerically stable log-space inference routines for variable-length HMMs:
- Forward-Backward smoothing (E-step)
- Viterbi MAP state decoding
- Online filtering and one-step-ahead state prediction
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.special import logsumexp


def _validate_hmm_log_inputs(
    log_pi: np.ndarray,
    log_emit: np.ndarray,
    log_trans: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    log_pi = np.asarray(log_pi, dtype=float)
    log_emit = np.asarray(log_emit, dtype=float)
    log_trans = np.asarray(log_trans, dtype=float)

    if log_emit.ndim != 2:
        raise ValueError(f"log_emit must be 2D (T_i, K), got shape {log_emit.shape}.")

    T_i, K = log_emit.shape
    if T_i < 1 or K < 1:
        raise ValueError("Sequence length T_i and state count K must be >= 1.")

    if log_pi.shape != (K,):
        raise ValueError(f"log_pi must have shape ({K},), got {log_pi.shape}.")

    expected_trans_shape = (max(T_i - 1, 0), K, K)
    if log_trans.shape != expected_trans_shape:
        raise ValueError(
            f"log_trans must have shape {expected_trans_shape}, got {log_trans.shape}."
        )

    if np.any(np.isnan(log_pi)) or not np.any(np.isfinite(log_pi)):
        raise ValueError("log_pi contains NaN or has no finite entries.")
    if np.any(np.isnan(log_emit)):
        raise ValueError("log_emit contains NaN values.")
    if T_i > 1 and np.any(np.isnan(log_trans)):
        raise ValueError("log_trans contains NaN values.")

    return log_pi, log_emit, log_trans, T_i, K


def forward_backward_log(
    log_pi: np.ndarray,
    log_emit: np.ndarray,
    log_trans: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Variable-length log-space Forward-Backward algorithm.

    Parameters
    ----------
    log_pi : ndarray of shape (K,)
        Log initial state probabilities log P(C_{i, a_i} = k).
    log_emit : ndarray of shape (T_i, K)
        Log emission probabilities log f(Y_{i,t} | C_{i,t} = k, X_{i,t})
        (plus log dropout likelihood if informative dropout is enabled).
    log_trans : ndarray of shape (T_i - 1, K, K)
        Log transition matrices where log_trans[t, l, k] = log P(C_{t+1}=k | C_t=l).
        For T_i == 1, shape is (0, K, K).

    Returns
    -------
    loglik : float
        Marginal sequence log-likelihood log L_i.
    gamma : ndarray of shape (T_i, K)
        Posterior state probabilities P(C_{i,t} = k | Y_i, X_i).
    xi : ndarray of shape (T_i - 1, K, K)
        Posterior joint transition probabilities P(C_{i,t}=l, C_{i,t+1}=k | Y_i, X_i).
    """
    log_pi, log_emit, log_trans, T_i, K = _validate_hmm_log_inputs(
        log_pi, log_emit, log_trans
    )

    # 1. Forward recursion
    log_alpha = np.empty((T_i, K), dtype=float)
    log_alpha[0] = log_pi + log_emit[0]

    for t in range(1, T_i):
        # log_alpha[t-1][:, None] + log_trans[t-1] has shape (K_prev, K_curr)
        log_alpha[t] = log_emit[t] + logsumexp(
            log_alpha[t - 1][:, None] + log_trans[t - 1], axis=0
        )

    loglik = float(logsumexp(log_alpha[-1]))
    if not np.isfinite(loglik):
        raise FloatingPointError(
            "Sequence log-likelihood is non-finite (-inf or NaN). "
            "Check emission parameters or numerical underflow in inputs."
        )

    # Edge case: single-observation sequence (T_i = 1)
    if T_i == 1:
        log_gamma = log_alpha[0] - loglik
        gamma = np.exp(log_gamma)[None, :]
        gamma /= np.sum(gamma, axis=1, keepdims=True)
        xi = np.zeros((0, K, K), dtype=float)
        return loglik, gamma, xi

    # 2. Backward recursion
    log_beta = np.zeros((T_i, K), dtype=float)
    for t in range(T_i - 2, -1, -1):
        # log_trans[t]: (K_prev, K_next); emit+beta: (1, K_next)
        log_beta[t] = logsumexp(
            log_trans[t] + (log_emit[t + 1] + log_beta[t + 1])[None, :],
            axis=1,
        )

    # 3. Posterior state probabilities gamma_{i,t,k}
    log_gamma = log_alpha + log_beta - loglik
    # Stabilize row-wise before exp
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)

    # 4. Posterior transition probabilities xi_{i,t,l,k}
    xi = np.empty((T_i - 1, K, K), dtype=float)
    for t in range(T_i - 1):
        log_xi_t = (
            log_alpha[t][:, None]
            + log_trans[t]
            + (log_emit[t + 1] + log_beta[t + 1])[None, :]
            - loglik
        )
        # Re-normalize slice to eliminate 1e-16 floating-point drift
        log_xi_t -= logsumexp(log_xi_t)
        xi[t] = np.exp(log_xi_t)

    return loglik, gamma, xi


def viterbi_log(
    log_pi: np.ndarray,
    log_emit: np.ndarray,
    log_trans: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    Log-space Viterbi algorithm for most probable latent state trajectory.

    Returns
    -------
    states : ndarray of shape (T_i,)
        MAP state indices in {0, ..., K - 1}.
    best_log_prob : float
        Joint log-probability of the optimal state path and observations.
    """
    log_pi, log_emit, log_trans, T_i, K = _validate_hmm_log_inputs(
        log_pi, log_emit, log_trans
    )

    delta = np.empty((T_i, K), dtype=float)
    psi = np.zeros((T_i, K), dtype=int)

    delta[0] = log_pi + log_emit[0]

    for t in range(1, T_i):
        scores = delta[t - 1][:, None] + log_trans[t - 1]  # (K_prev, K_curr)
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = log_emit[t] + scores[psi[t], np.arange(K)]

    states = np.empty(T_i, dtype=int)
    states[-1] = int(np.argmax(delta[-1]))
    best_log_prob = float(delta[-1, states[-1]])

    for t in range(T_i - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]

    return states, best_log_prob


def filter_predict_log(
    log_pi: np.ndarray,
    log_emit: np.ndarray,
    log_trans: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute causal filtered and one-step-ahead predictive state probabilities
    without look-ahead bias (for out-of-sample forecasting & calibration).

    Returns
    -------
    filtered : ndarray of shape (T_i, K)
        filtered[t, k] = P(C_{i,t} = k | Y_{i, a_i:t}, X_{i, a_i:t}).
    predicted : ndarray of shape (T_i, K)
        predicted[t, k] = P(C_{i,t} = k | Y_{i, a_i:t-1}, X_{i, a_i:t}),
        with predicted[0] = pi_i.
    """
    log_pi, log_emit, log_trans, T_i, K = _validate_hmm_log_inputs(
        log_pi, log_emit, log_trans
    )

    filtered = np.empty((T_i, K), dtype=float)
    predicted = np.empty((T_i, K), dtype=float)

    log_pred = log_pi - logsumexp(log_pi)
    predicted[0] = np.exp(log_pred)

    log_filt = log_pred + log_emit[0]
    log_filt -= logsumexp(log_filt)
    filtered[0] = np.exp(log_filt)

    for t in range(1, T_i):
        log_pred = logsumexp(log_filt[:, None] + log_trans[t - 1], axis=0)
        log_pred -= logsumexp(log_pred)
        predicted[t] = np.exp(log_pred)

        log_filt = log_pred + log_emit[t]
        log_filt -= logsumexp(log_filt)
        filtered[t] = np.exp(log_filt)

    return filtered, predicted