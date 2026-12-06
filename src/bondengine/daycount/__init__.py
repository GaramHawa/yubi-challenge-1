"""Day-count convention registry, scalar exact implementations, and vectorised arrays."""

from bondengine.daycount.base import DAYCOUNT_REGISTRY, DayCountConvention
from bondengine.daycount.conventions import (
    Act360,
    Act365F,
    ActActICMA,
    ActActISDA,
    Thirty360BondBasis,
    Thirty360US,
    ThirtyE360,
    ThirtyE360ISDA,
)
from bondengine.daycount.vectorized import year_fraction_vec

__all__ = [
    "DAYCOUNT_REGISTRY",
    "Act360",
    "Act365F",
    "ActActICMA",
    "ActActISDA",
    "DayCountConvention",
    "Thirty360BondBasis",
    "Thirty360US",
    "ThirtyE360",
    "ThirtyE360ISDA",
    "year_fraction_vec",
]
