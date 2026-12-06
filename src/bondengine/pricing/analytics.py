"""Exact Decimal analytic risk measures and scenario repricing (RSK-1, RSK-2)."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal, localcontext

from bondengine.config import make_decimal_context
from bondengine.domain.results import RiskMeasures, ScenarioPoint

SCENARIO_SHIFTS_BPS: tuple[int, ...] = (-200, -100, -50, -10, -1, 1, 10, 50, 100, 200)


def compute_risk_measures(
    dirty_per_100: Decimal,
    dirty_notional: Decimal,
    accrued_per_100: Decimal,
    street_yield_dec: Decimal,
    freq: int,
    t_periods: tuple[Decimal, ...],
    pvs_per_100: tuple[Decimal, ...],
    price_fn_from_street_yield: Callable[[Decimal], Decimal],
    simple_final_period: bool = False,
) -> RiskMeasures:
    """Compute exact analytic duration, convexity, DV01, elasticity, and scenario table."""
    with localcontext(make_decimal_context()):
        zero = Decimal("0")
        one = Decimal("1")
        two = Decimal("2")
        half = Decimal("0.5")
        bp = Decimal("0.0001")
        ten_thousand = Decimal("10000")
        hundred = Decimal("100")

        if dirty_per_100 <= zero or not t_periods:
            return RiskMeasures(
                macaulay_duration=zero,
                modified_duration=zero,
                convexity=zero,
                dv01_per_100=zero,
                dv01_per_notional=zero,
                price_yield_elasticity=zero,
                scenarios=(),
            )

        f_dec = Decimal(freq)
        if simple_final_period and len(t_periods) == 1:
            w = t_periods[0]
            denom = one + w * street_yield_dec / f_dec
            t_years = w / f_dec
            d_mac = t_years
            d_mod = t_years / denom
            conv = two * (t_years * t_years) / (denom * denom)
        else:
            one_plus_r = one + street_yield_dec / f_dec
            mac_sum = zero
            conv_sum = zero
            for t_k, pv_k in zip(t_periods, pvs_per_100, strict=True):
                mac_sum += (t_k / f_dec) * pv_k
                conv_sum += pv_k * t_k * (t_k + one)

            d_mac = mac_sum / dirty_per_100
            d_mod = d_mac / one_plus_r
            conv = conv_sum / (dirty_per_100 * f_dec * f_dec * one_plus_r * one_plus_r)

        dv01_100 = d_mod * dirty_per_100 * bp
        dv01_notional = d_mod * dirty_notional * bp
        elasticity = -d_mod * street_yield_dec

        scenarios: list[ScenarioPoint] = []
        for shift_bps in SCENARIO_SHIFTS_BPS:
            dy = Decimal(shift_bps) / ten_thousand
            y_shifted = street_yield_dec + dy
            if one + y_shifted / f_dec <= zero:
                continue
            if simple_final_period and len(t_periods) == 1 and (one + t_periods[0] * y_shifted / f_dec <= zero):
                continue
            p_shifted_dirty = price_fn_from_street_yield(y_shifted)
            p_shifted_clean = p_shifted_dirty - accrued_per_100
            actual_change = p_shifted_dirty - dirty_per_100
            approx_change = -d_mod * dirty_per_100 * dy + half * conv * dirty_per_100 * dy * dy
            approx_error = actual_change - approx_change
            scenarios.append(
                ScenarioPoint(
                    shift_bps=shift_bps,
                    shifted_yield_pct=y_shifted * hundred,
                    dirty_price=p_shifted_dirty,
                    clean_price=p_shifted_clean,
                    actual_change=actual_change,
                    approx_change=approx_change,
                    approx_error=approx_error,
                )
            )

        return RiskMeasures(
            macaulay_duration=d_mac,
            modified_duration=d_mod,
            convexity=conv,
            dv01_per_100=dv01_100,
            dv01_per_notional=dv01_notional,
            price_yield_elasticity=elasticity,
            scenarios=tuple(scenarios),
        )
