"""Base interface and registry for day-count conventions (DCF-1..3, DOM-5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from fractions import Fraction

from bondengine.domain.registry import Registry


class DayCountConvention(ABC):
    """Abstract base class for exact scalar day-count conventions."""

    key: str
    description: str

    @abstractmethod
    def day_count(
        self,
        d1: date,
        d2: date,
        maturity_date: date | None = None,
    ) -> int:
        """Return numerator day count between `d1` and `d2`."""

    @abstractmethod
    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_period: tuple[date, date] | None = None,
        frequency: int | None = None,
        maturity_date: date | None = None,
    ) -> Fraction:
        """Return exact year fraction between `d1` and `d2` as a `Fraction`."""


DAYCOUNT_REGISTRY: Registry[DayCountConvention] = Registry("day-count convention", "day_count")
