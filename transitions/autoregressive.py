"""
Autoregressive transition model where state transitions depend on covariates
Z_{i,t}, lagged observations h(Y_{i,t-1}), and optionally log(Delta_{i,t}).
"""

from __future__ import annotations

from typing import Callable, List, Union

import numpy as np

from ..data import PanelDataset, PanelSequence
from .heterogeneous import HeterogeneousTransitionModel


def _resolve_ar_transform(
    transform: Union[str, Callable[[np.ndarray], np.ndarray]]
) -> Callable[[np.ndarray], np.ndarray]:
    if callable(transform):
        return transform
    key = transform.strip().lower()
    if key == "identity":
        return lambda y_prev: y_prev
    if key == "log1p":
        return lambda y_prev: np.log1p(np.maximum(y_prev, 0.0))
    if key == "indicator":
        return lambda y_prev: (y_prev > 0.0).astype(float)
    raise ValueError(
        "ar_transform must be 'identity', 'log1p', 'indicator', or a callable."
    )


class AutoregressiveTransitionModel(HeterogeneousTransitionModel):
    """
    Autoregressive multinomial logit transition model:
        eta_{i,t,l,k} = a_{l,k} + X_{i,t}^T delta + rho * h(Y_{i,t-1}) [+ gamma * log(Delta_{i,t})].

    Parameters
    ----------
    n_states : int
        Number of hidden states K.
    parameterization : {"source_shared", "source_target"}, default="source_shared"
    ar_transform : {"identity", "log1p", "indicator"} or callable, default="identity"
        Transformation h(Y_{i, t-1}) applied to lagged observed response.
    include_covariates : bool, default=True
        If True, includes transition covariates X_trans alongside h(Y_{i, t-1}).
        If False, transitions depend solely on h(Y_{i, t-1}) (and log_delta_t if enabled).
    include_log_delta_t : bool, default=False
    l2_reg : float, default=1e-3
    max_iter : int, default=200
    """

    def __init__(
        self,
        n_states: int,
        parameterization: str = "source_shared",
        ar_transform: Union[str, Callable[[np.ndarray], np.ndarray]] = "identity",
        include_covariates: bool = True,
        include_log_delta_t: bool = False,
        l2_reg: float = 1e-3,
        max_iter: int = 200,
    ) -> None:
        super().__init__(
            n_states=n_states,
            parameterization=parameterization,
            include_log_delta_t=include_log_delta_t,
            l2_reg=l2_reg,
            max_iter=max_iter,
        )
        self.ar_transform_name = (
            ar_transform if isinstance(ar_transform, str) else "custom_ar"
        )
        self._ar_fn = _resolve_ar_transform(ar_transform)
        self.include_covariates = bool(include_covariates)

    def _build_transition_covariates(self, seq: PanelSequence) -> np.ndarray:
        T_i = seq.length
        if T_i <= 1:
            return np.empty((0, self.p_z_), dtype=float)

        parts: List[np.ndarray] = []
        if self.include_covariates:
            if seq.X_trans is not None:
                parts.append(seq.X_trans[1:])
            elif seq.X.shape[1] > 1:
                parts.append(seq.X[1:, 1:])

        # Lagged response feature h(Y_{i, t-1})
        ar_feat = np.asarray(self._ar_fn(seq.y[:-1]), dtype=float).reshape(T_i - 1, -1)
        parts.append(ar_feat)

        if self.include_log_delta_t:
            parts.append(np.log(np.maximum(seq.delta_t, 1e-12))[:, None])

        return np.hstack(parts)

    def _resolve_feature_names(self, dataset: PanelDataset) -> List[str]:
        names: List[str] = []
        if self.include_covariates:
            if dataset.feature_names_trans is not None:
                names.extend(dataset.feature_names_trans)
            elif dataset[0].X_trans is not None:
                names.extend([f"z_{j}" for j in range(dataset[0].X_trans.shape[1])])
            elif dataset[0].X.shape[1] > 1:
                names.extend(dataset.feature_names_emit[1:])
        names.append(f"h_y_lag1({self.ar_transform_name})")
        if self.include_log_delta_t:
            names.append("log_delta_t")
        return names