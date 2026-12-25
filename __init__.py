"""
uglmhmm: Unbalanced Generalized Linear Model-Hidden Markov Models (U-GLM-HMM).
"""

from .data import PanelDataset, PanelSequence
from .diagnostics import (
    adjusted_rand_index,
    bspline_basis,
    calibration_table,
    cluster_bootstrap_ci,
    compare_models,
    evaluate_monte_carlo,
    match_states_to_truth,
    out_of_sample_metrics,
    state_recovery_metrics,
)
from .dropout import InformativeDropoutModel
from .families import (
    BinomialFamily,
    ExponentialFamily,
    GammaFamily,
    GaussianFamily,
    InverseGaussianFamily,
    NegativeBinomialFamily,
    PoissonFamily,
    TweedieFamily,
    get_family,
)
from .inference import filter_predict_log, forward_backward_log, viterbi_log
from .initial import (
    BaseInitialModel,
    CovariateInitialModel,
    HomogeneousInitialModel,
)
from .models import (
    AutoregressiveUGLMHMM,
    HeterogeneousUGLMHMM,
    HomogeneousUGLMHMM,
    UnbalancedGLMHMM,
)
from .simulation import generate_scenario, sample_emission, simulate_panel
from .transitions import (
    AutoregressiveTransitionModel,
    BaseTransitionModel,
    HeterogeneousTransitionModel,
    HomogeneousTransitionModel,
)

__version__ = "0.1.0"

__all__ = [
    "PanelSequence",
    "PanelDataset",
    "InformativeDropoutModel",
    "ExponentialFamily",
    "PoissonFamily",
    "NegativeBinomialFamily",
    "BinomialFamily",
    "GaussianFamily",
    "GammaFamily",
    "InverseGaussianFamily",
    "TweedieFamily",
    "get_family",
    "forward_backward_log",
    "viterbi_log",
    "filter_predict_log",
    "BaseInitialModel",
    "HomogeneousInitialModel",
    "CovariateInitialModel",
    "BaseTransitionModel",
    "HomogeneousTransitionModel",
    "HeterogeneousTransitionModel",
    "AutoregressiveTransitionModel",
    "UnbalancedGLMHMM",
    "HomogeneousUGLMHMM",
    "HeterogeneousUGLMHMM",
    "AutoregressiveUGLMHMM",
    "sample_emission",
    "simulate_panel",
    "generate_scenario",
    "match_states_to_truth",
    "adjusted_rand_index",
    "state_recovery_metrics",
    "calibration_table",
    "out_of_sample_metrics",
    "compare_models",
    "cluster_bootstrap_ci",
    "evaluate_monte_carlo",
    "bspline_basis",
]