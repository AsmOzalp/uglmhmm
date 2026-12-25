from typing import Any

from .base import ExponentialFamily
from .binomial import BinomialFamily
from .gamma import GammaFamily
from .gaussian import GaussianFamily
from .inverse_gaussian import InverseGaussianFamily
from .negative_binomial import NegativeBinomialFamily
from .poisson import PoissonFamily
from .tweedie import TweedieFamily

FAMILY_REGISTRY = {
    "poisson": PoissonFamily,
    "negative_binomial": NegativeBinomialFamily,
    "nb": NegativeBinomialFamily,
    "binomial": BinomialFamily,
    "bernoulli": BinomialFamily,
    "gaussian": GaussianFamily,
    "normal": GaussianFamily,
    "gamma": GammaFamily,
    "inverse_gaussian": InverseGaussianFamily,
    "tweedie": TweedieFamily,
}


def get_family(family: Any, **kwargs: Any) -> ExponentialFamily:
    """Resolve a family name string or ExponentialFamily instance."""
    if isinstance(family, ExponentialFamily):
        return family
    if isinstance(family, str):
        key = family.strip().lower()
        if key not in FAMILY_REGISTRY:
            raise ValueError(
                f"Unknown family '{family}'. Available: {sorted(set(FAMILY_REGISTRY.keys()))}"
            )
        return FAMILY_REGISTRY[key](**kwargs)
    raise TypeError("family must be an ExponentialFamily instance or a valid family name string.")


__all__ = [
    "ExponentialFamily",
    "PoissonFamily",
    "NegativeBinomialFamily",
    "BinomialFamily",
    "GaussianFamily",
    "GammaFamily",
    "InverseGaussianFamily",
    "TweedieFamily",
    "FAMILY_REGISTRY",
    "get_family",
]