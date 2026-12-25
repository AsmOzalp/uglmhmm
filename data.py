"""
Data structures for unbalanced longitudinal panel datasets in U-GLM-HMM.

Supports variable-length individual sequences (including T_i = 1),
unequal observation intervals (Delta_{i,t}), exposure offsets,
entry-level initial covariates, and optional informative exit indicators.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class PanelSequence:
    """
    Single longitudinal entity sequence observed over T_i periods.

    Parameters
    ----------
    entity_id : Any
        Unique identifier for the subject / policyholder / unit.
    y : ndarray of shape (T_i,)
        Observed response vector.
    X : ndarray of shape (T_i, p_emit)
        Emission design matrix (include intercept column if desired).
    X_trans : ndarray of shape (T_i, p_trans), optional
        Transition covariates. Transition from t-1 to t uses row t (Z_{i,t}).
        If None, defaults to X without an intercept or as configured by the model.
    W_init : ndarray of shape (p_init,), optional
        Entry-time covariates W_{i, a_i} for initial-state modeling.
    Z_dropout : ndarray of shape (T_i, p_drop), optional
        Covariates for optional informative dropout / non-renewal model.
    dropout : ndarray of shape (T_i,), optional
        Binary exit indicator D_{i,t} in {0, 1} (1 if entity exits after period t).
    exposure : ndarray of shape (T_i,), optional
        Positive risk exposure e_{i,t}. Converted to log(e_{i,t}) offset
        when `offset` is not explicitly provided.
    offset : ndarray of shape (T_i,), optional
        Explicit linear predictor offset o_{i,t}. Overrides `exposure` if given.
    weights : ndarray of shape (T_i,), optional
        Prior observation weights w_{i,t}. Defaults to ones.
    trials : ndarray of shape (T_i,), optional
        Number of trials n_{i,t} for Binomial emissions. Defaults to ones.
    time : ndarray of shape (T_i,), optional
        Observation timestamps (numeric). Used to compute inter-observation
        gaps delta_t = diff(time) of shape (T_i - 1,).
    states : ndarray of shape (T_i,), optional
        True latent states (optional; used for simulation benchmarks).
    """

    entity_id: Any
    y: np.ndarray
    X: np.ndarray
    X_trans: Optional[np.ndarray] = None
    W_init: Optional[np.ndarray] = None
    Z_dropout: Optional[np.ndarray] = None
    dropout: Optional[np.ndarray] = None
    exposure: Optional[np.ndarray] = None
    offset: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    trials: Optional[np.ndarray] = None
    time: Optional[np.ndarray] = None
    states: Optional[np.ndarray] = None
    delta_t: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.y = np.asarray(self.y, dtype=float).reshape(-1)
        self.X = np.asarray(self.X, dtype=float)
        if self.X.ndim == 1:
            self.X = self.X[:, None]

        T_i = self.y.shape[0]
        if T_i == 0:
            raise ValueError(f"Entity {self.entity_id}: sequence length T_i must be >= 1.")
        if self.X.shape[0] != T_i:
            raise ValueError(
                f"Entity {self.entity_id}: X rows ({self.X.shape[0]}) != len(y) ({T_i})."
            )
        if np.any(~np.isfinite(self.y)) or np.any(~np.isfinite(self.X)):
            raise ValueError(f"Entity {self.entity_id}: NaN or Inf detected in y or X.")

        if self.X_trans is not None:
            self.X_trans = np.asarray(self.X_trans, dtype=float)
            if self.X_trans.ndim == 1:
                self.X_trans = self.X_trans[:, None]
            if self.X_trans.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: X_trans length mismatch.")

        if self.W_init is not None:
            self.W_init = np.asarray(self.W_init, dtype=float).reshape(-1)

        if self.Z_dropout is not None:
            self.Z_dropout = np.asarray(self.Z_dropout, dtype=float)
            if self.Z_dropout.ndim == 1:
                self.Z_dropout = self.Z_dropout[:, None]
            if self.Z_dropout.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: Z_dropout length mismatch.")

        if self.dropout is not None:
            self.dropout = np.asarray(self.dropout, dtype=float).reshape(-1)
            if self.dropout.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: dropout length mismatch.")

        if self.exposure is not None:
            self.exposure = np.asarray(self.exposure, dtype=float).reshape(-1)
            if self.exposure.shape[0] != T_i or np.any(self.exposure <= 0):
                raise ValueError(f"Entity {self.entity_id}: exposure must be positive of length T_i.")

        if self.offset is not None:
            self.offset = np.asarray(self.offset, dtype=float).reshape(-1)
            if self.offset.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: offset length mismatch.")
        elif self.exposure is not None:
            self.offset = np.log(self.exposure)
        else:
            self.offset = np.zeros(T_i, dtype=float)

        if self.weights is not None:
            self.weights = np.asarray(self.weights, dtype=float).reshape(-1)
            if self.weights.shape[0] != T_i or np.any(self.weights < 0):
                raise ValueError(f"Entity {self.entity_id}: weights must be non-negative of length T_i.")
        else:
            self.weights = np.ones(T_i, dtype=float)

        if self.trials is not None:
            self.trials = np.asarray(self.trials, dtype=float).reshape(-1)
            if self.trials.shape[0] != T_i or np.any(self.trials <= 0):
                raise ValueError(f"Entity {self.entity_id}: trials must be positive of length T_i.")
        else:
            self.trials = np.ones(T_i, dtype=float)

        if self.time is not None:
            self.time = np.asarray(self.time, dtype=float).reshape(-1)
            if self.time.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: time length mismatch.")
            if T_i > 1 and np.any(np.diff(self.time) <= 0):
                raise ValueError(f"Entity {self.entity_id}: time must be strictly increasing.")
            self.delta_t = np.diff(self.time) if T_i > 1 else np.empty(0, dtype=float)
        else:
            self.time = np.arange(T_i, dtype=float)
            self.delta_t = np.ones(max(T_i - 1, 0), dtype=float)

        if self.states is not None:
            self.states = np.asarray(self.states, dtype=int).reshape(-1)
            if self.states.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: states length mismatch.")

    @property
    def length(self) -> int:
        return int(self.y.shape[0])

    def slice_by_time(self, mask: np.ndarray) -> Optional["PanelSequence"]:
        """Return a new PanelSequence filtered by a boolean mask, or None if empty."""
        if not np.any(mask):
            return None
        return PanelSequence(
            entity_id=self.entity_id,
            y=self.y[mask],
            X=self.X[mask],
            X_trans=None if self.X_trans is None else self.X_trans[mask],
            W_init=None if self.W_init is None else self.W_init.copy(),
            Z_dropout=None if self.Z_dropout is None else self.Z_dropout[mask],
            dropout=None if self.dropout is None else self.dropout[mask],
            exposure=None if self.exposure is None else self.exposure[mask],
            offset=self.offset[mask],
            weights=self.weights[mask],
            trials=self.trials[mask],
            time=self.time[mask],
            states=None if self.states is None else self.states[mask],
        )


class PanelDataset:
    """
    Collection of variable-length PanelSequence objects representing
    an unbalanced longitudinal panel.
    """

    def __init__(
        self,
        sequences: Sequence[PanelSequence],
        feature_names_emit: Optional[List[str]] = None,
        feature_names_trans: Optional[List[str]] = None,
        feature_names_init: Optional[List[str]] = None,
        feature_names_dropout: Optional[List[str]] = None,
    ) -> None:
        if len(sequences) == 0:
            raise ValueError("PanelDataset requires at least one PanelSequence.")
        self.sequences: List[PanelSequence] = list(sequences)
        self._validate_dimensions()

        p_emit = self.sequences[0].X.shape[1]
        self.feature_names_emit = feature_names_emit or [f"x_{j}" for j in range(p_emit)]
        self.feature_names_trans = feature_names_trans
        self.feature_names_init = feature_names_init
        self.feature_names_dropout = feature_names_dropout

    def _validate_dimensions(self) -> None:
        p_emit = self.sequences[0].X.shape[1]
        has_trans = self.sequences[0].X_trans is not None
        p_trans = self.sequences[0].X_trans.shape[1] if has_trans else None
        has_init = self.sequences[0].W_init is not None
        p_init = self.sequences[0].W_init.shape[0] if has_init else None
        has_drop = self.sequences[0].dropout is not None

        for seq in self.sequences:
            if seq.X.shape[1] != p_emit:
                raise ValueError("Inconsistent X column count across sequences.")
            if (seq.X_trans is not None) != has_trans:
                raise ValueError("Inconsistent presence of X_trans across sequences.")
            if has_trans and seq.X_trans.shape[1] != p_trans:
                raise ValueError("Inconsistent X_trans column count across sequences.")
            if (seq.W_init is not None) != has_init:
                raise ValueError("Inconsistent presence of W_init across sequences.")
            if has_init and seq.W_init.shape[0] != p_init:
                raise ValueError("Inconsistent W_init dimension across sequences.")
            if (seq.dropout is not None) != has_drop:
                raise ValueError("Inconsistent presence of dropout across sequences.")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> PanelSequence:
        return self.sequences[idx]

    def __iter__(self) -> Iterator[PanelSequence]:
        return iter(self.sequences)

    @property
    def n_entities(self) -> int:
        return len(self.sequences)

    @property
    def n_obs(self) -> int:
        return int(sum(seq.length for seq in self.sequences))

    @property
    def n_transitions(self) -> int:
        return int(sum(max(seq.length - 1, 0) for seq in self.sequences))

    @property
    def lengths(self) -> np.ndarray:
        return np.array([seq.length for seq in self.sequences], dtype=int)

    def stacked_emission_arrays(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Concatenate y, X, offset, weights, trials across all entities for vectorized M-step."""
        y = np.concatenate([s.y for s in self.sequences])
        X = np.vstack([s.X for s in self.sequences])
        offset = np.concatenate([s.offset for s in self.sequences])
        weights = np.concatenate([s.weights for s in self.sequences])
        trials = np.concatenate([s.trials for s in self.sequences])
        return y, X, offset, weights, trials

    def summary(self) -> Dict[str, Any]:
        """Return descriptive statistics of the unbalanced panel structure."""
        lens = self.lengths
        return {
            "n_entities": self.n_entities,
            "n_obs": self.n_obs,
            "n_transitions": self.n_transitions,
            "T_min": int(lens.min()),
            "T_median": float(np.median(lens)),
            "T_mean": float(lens.mean()),
            "T_max": int(lens.max()),
            "n_single_obs_entities": int(np.sum(lens == 1)),
            "is_balanced": bool(np.all(lens == lens[0])),
        }

    def train_test_split_by_entity(
        self, test_size: float = 0.2, random_state: Optional[int] = 42
    ) -> Tuple["PanelDataset", "PanelDataset"]:
        """
        Split panel by entity ID to prevent data leakage across train/test sets.
        """
        if not (0.0 < test_size < 1.0):
            raise ValueError("test_size must be strictly between 0 and 1.")
        rng = np.random.default_rng(random_state)
        indices = np.arange(self.n_entities)
        rng.shuffle(indices)
        n_test = max(1, int(round(self.n_entities * test_size)))
        test_idx = set(indices[:n_test].tolist())

        train_seqs = [s for i, s in enumerate(self.sequences) if i not in test_idx]
        test_seqs = [s for i, s in enumerate(self.sequences) if i in test_idx]

        return (
            PanelDataset(
                train_seqs,
                self.feature_names_emit,
                self.feature_names_trans,
                self.feature_names_init,
                self.feature_names_dropout,
            ),
            PanelDataset(
                test_seqs,
                self.feature_names_emit,
                self.feature_names_trans,
                self.feature_names_init,
                self.feature_names_dropout,
            ),
        )

    def temporal_holdout_split(
        self, cutoff_time: float
    ) -> Tuple["PanelDataset", "PanelDataset"]:
        """
        Forward-looking temporal hold-out split:
        train contains observations with time <= cutoff_time,
        test contains observations with time > cutoff_time.
        """
        train_seqs: List[PanelSequence] = []
        test_seqs: List[PanelSequence] = []

        for seq in self.sequences:
            tr = seq.slice_by_time(seq.time <= cutoff_time)
            te = seq.slice_by_time(seq.time > cutoff_time)
            if tr is not None:
                train_seqs.append(tr)
            if te is not None:
                test_seqs.append(te)

        return (
            PanelDataset(
                train_seqs,
                self.feature_names_emit,
                self.feature_names_trans,
                self.feature_names_init,
                self.feature_names_dropout,
            ),
            PanelDataset(
                test_seqs,
                self.feature_names_emit,
                self.feature_names_trans,
                self.feature_names_init,
                self.feature_names_dropout,
            ),
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        id_col: str,
        time_col: str,
        y_col: str,
        emit_cols: List[str],
        trans_cols: Optional[List[str]] = None,
        init_cols: Optional[List[str]] = None,
        dropout_col: Optional[str] = None,
        dropout_cov_cols: Optional[List[str]] = None,
        exposure_col: Optional[str] = None,
        offset_col: Optional[str] = None,
        weight_col: Optional[str] = None,
        trials_col: Optional[str] = None,
        state_col: Optional[str] = None,
        add_intercept_emit: bool = True,
        add_intercept_init: bool = True,
        add_intercept_dropout: bool = True,
    ) -> "PanelDataset":
        """
        Build a PanelDataset from a long-format pandas DataFrame.
        Automatically sorts within each entity by `time_col`.
        """
        df_sorted = df.sort_values([id_col, time_col], kind="mergesort")
        sequences: List[PanelSequence] = []

        emit_names = (["intercept"] if add_intercept_emit else []) + list(emit_cols)
        trans_names = list(trans_cols) if trans_cols is not None else None
        init_names = (
            (["intercept"] if add_intercept_init else []) + list(init_cols)
            if init_cols is not None
            else None
        )
        drop_names = (
            (["intercept"] if add_intercept_dropout else []) + list(dropout_cov_cols)
            if dropout_cov_cols is not None
            else None
        )

        for entity_id, grp in df_sorted.groupby(id_col, sort=False):
            T_i = len(grp)
            y = grp[y_col].to_numpy(dtype=float)
            X_emit = grp[emit_cols].to_numpy(dtype=float) if emit_cols else np.empty((T_i, 0))
            if add_intercept_emit:
                X_emit = np.column_stack([np.ones(T_i, dtype=float), X_emit])

            X_trans = (
                grp[trans_cols].to_numpy(dtype=float) if trans_cols is not None else None
            )

            W_init = None
            if init_cols is not None:
                w_vals = grp[init_cols].iloc[0].to_numpy(dtype=float)
                W_init = np.concatenate([[1.0], w_vals]) if add_intercept_init else w_vals

            Z_dropout = None
            if dropout_cov_cols is not None:
                z_vals = grp[dropout_cov_cols].to_numpy(dtype=float)
                Z_dropout = (
                    np.column_stack([np.ones(T_i, dtype=float), z_vals])
                    if add_intercept_dropout
                    else z_vals
                )

            dropout = (
                grp[dropout_col].to_numpy(dtype=float) if dropout_col is not None else None
            )
            exposure = (
                grp[exposure_col].to_numpy(dtype=float) if exposure_col is not None else None
            )
            offset = (
                grp[offset_col].to_numpy(dtype=float) if offset_col is not None else None
            )
            weights = (
                grp[weight_col].to_numpy(dtype=float) if weight_col is not None else None
            )
            trials = (
                grp[trials_col].to_numpy(dtype=float) if trials_col is not None else None
            )
            time = grp[time_col].to_numpy(dtype=float)
            states = grp[state_col].to_numpy(dtype=int) if state_col is not None else None

            sequences.append(
                PanelSequence(
                    entity_id=entity_id,
                    y=y,
                    X=X_emit,
                    X_trans=X_trans,
                    W_init=W_init,
                    Z_dropout=Z_dropout,
                    dropout=dropout,
                    exposure=exposure,
                    offset=offset,
                    weights=weights,
                    trials=trials,
                    time=time,
                    states=states,
                )
            )

        return cls(
            sequences=sequences,
            feature_names_emit=emit_names,
            feature_names_trans=trans_names,
            feature_names_init=init_names,
            feature_names_dropout=drop_names,
        )