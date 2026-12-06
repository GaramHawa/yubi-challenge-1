"""Curve interpolation convention classes and registry (MKT-2, DOM-5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal, localcontext

from bondengine.config import make_decimal_context
from bondengine.domain.registry import Registry


class CurveInterpolator(ABC):
    """Abstract base class for yield-curve interpolators."""

    key: str
    description: str

    @abstractmethod
    def zero_rate(
        self,
        t: Decimal,
        tenors: tuple[Decimal, ...],
        cont_zero_rates: tuple[Decimal, ...],
    ) -> Decimal:
        """Evaluate continuous zero rate at maturity `t` (years >= 0)."""

    def discount_factor(
        self,
        t: Decimal,
        tenors: tuple[Decimal, ...],
        cont_zero_rates: tuple[Decimal, ...],
    ) -> Decimal:
        """Evaluate discount factor DF(t) = exp(-r(t) * t) with DF(0) = 1 exactly."""
        with localcontext(make_decimal_context()):
            if t <= 0:
                return Decimal("1")
            r = self.zero_rate(t, tenors, cont_zero_rates)
            return (-r * t).exp()


def _find_bracket(t: Decimal, tenors: tuple[Decimal, ...]) -> int:
    """Return index `i` such that tenors[i] <= t <= tenors[i+1]."""
    for i in range(len(tenors) - 1):
        if t <= tenors[i + 1]:
            return i
    return len(tenors) - 2


class LinearZeroInterpolator(CurveInterpolator):
    """Linear interpolation on continuous zero rates with flat zero-rate extrapolation."""

    key = "linear_zero"
    description = "Linear interpolation on continuous zero rates"

    def zero_rate(
        self,
        t: Decimal,
        tenors: tuple[Decimal, ...],
        cont_zero_rates: tuple[Decimal, ...],
    ) -> Decimal:
        with localcontext(make_decimal_context()):
            if t <= 0:
                return Decimal("0")
            if t <= tenors[0]:
                return cont_zero_rates[0]
            if t >= tenors[-1]:
                return cont_zero_rates[-1]
            i = _find_bracket(t, tenors)
            t0, t1 = tenors[i], tenors[i + 1]
            r0, r1 = cont_zero_rates[i], cont_zero_rates[i + 1]
            if t == t0:
                return r0
            if t == t1:
                return r1
            w = (t - t0) / (t1 - t0)
            return r0 + (r1 - r0) * w


class LogLinearDFInterpolator(CurveInterpolator):
    """Log-linear interpolation on discount factors (piecewise-constant forwards)."""

    key = "loglinear_df"
    description = "Log-linear interpolation on discount factors"

    def zero_rate(
        self,
        t: Decimal,
        tenors: tuple[Decimal, ...],
        cont_zero_rates: tuple[Decimal, ...],
    ) -> Decimal:
        with localcontext(make_decimal_context()):
            if t <= 0:
                return Decimal("0")
            if t <= tenors[0]:
                return cont_zero_rates[0]
            if t >= tenors[-1]:
                return cont_zero_rates[-1]
            i = _find_bracket(t, tenors)
            t0, t1 = tenors[i], tenors[i + 1]
            r0, r1 = cont_zero_rates[i], cont_zero_rates[i + 1]
            if t == t0:
                return r0
            if t == t1:
                return r1
            ln_df0 = -r0 * t0
            ln_df1 = -r1 * t1
            w = (t - t0) / (t1 - t0)
            ln_df = ln_df0 + (ln_df1 - ln_df0) * w
            return -ln_df / t


INTERPOLATOR_REGISTRY: Registry[CurveInterpolator] = Registry(
    "curve interpolator", "interpolation"
)
INTERPOLATOR_REGISTRY.register(
    "linear_zero", LinearZeroInterpolator(), "Linear interpolation on continuous zero rates"
)
INTERPOLATOR_REGISTRY.register(
    "loglinear_df", LogLinearDFInterpolator(), "Log-linear interpolation on discount factors"
)
