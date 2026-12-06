"""Tests for P1 features: ex-coupon, options (YTC/YTP/YTW), floaters, par bootstrap, effective duration, DEM-7."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import numpy as np

from bondengine.config import make_decimal_context
from bondengine.demand.analyzer import _bootstrap_slope_ci, _ols_simple
from bondengine.domain import TermSheet, ValuationRequest
from bondengine.market import bootstrap_par_curve, curve_discount_factor, parse_market_snapshot
from bondengine.pricing import (
    price_bond_from_curve_reference,
    price_bond_reference,
    price_floater_reference,
    price_yield_to_option,
    project_floater_schedule,
)


def test_ex_coupon_negative_accrued_and_dropped_coupon() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "EX-CPN-GILT",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2024-03-15",
            "maturity_date": "2030-03-15",
            "coupon_rate": "6.0",
            "frequency": 2,
            "day_count": "ACT/ACT ICMA",
            "business_day_convention": "following",
            "maturity_business_day_convention": "following",
            "ex_coupon_days": 7,
        }
    )
    # Next coupon is 2026-09-15 (Tue). 7 business days prior is 2026-09-04 -> 2026-09-10 is ex-coupon!
    req = ValuationRequest.from_dict(
        {"settlement_date": "2026-09-10", "mode": "price_from_yield", "yield_pct": "6.0"}, bond
    )
    res = price_bond_reference(bond, req)
    assert res.accrued_interest < Decimal("0")
    with localcontext(make_decimal_context()):
        assert abs(res.dirty_price - (res.clean_price + res.accrued_interest)) < Decimal("1e-35")
    # The 2026-09-15 coupon was dropped, so first remaining cashflow is 2027-03-15
    assert res.cashflows.rows[0].pay_date == date(2027, 3, 15)


def test_callable_puttable_ytc_ytp_ytw() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "CALLABLE-2031",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2024-03-15",
            "maturity_date": "2031-03-15",
            "coupon_rate": "9.0",
            "frequency": 2,
            "day_count": "30/360 US",
            "options": [
                {"type": "call", "date": "2028-03-15", "price": "101"},
                {"type": "put", "date": "2029-03-15", "price": "100"},
            ],
        }
    )
    # High price -> call is worst
    res_high = price_yield_to_option(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2026-06-18", "mode": "yield_to_worst", "clean_price": "106.50"},
            bond,
        ),
    )
    assert res_high.exercise_type == "call"
    assert res_high.exercise_date == date(2028, 3, 15)

    # Low price -> maturity is worst (below YTC and YTP)
    res_low = price_yield_to_option(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2026-06-18", "mode": "yield_to_worst", "clean_price": "92.00"},
            bond,
        ),
    )
    assert res_low.exercise_type == "maturity"
    assert res_low.exercise_date == date(2031, 3, 15)

    # Explicit yield_to_call and yield_to_put
    ytc = price_yield_to_option(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2026-06-18", "mode": "yield_to_call", "clean_price": "106.50"},
            bond,
        ),
    )
    ytp = price_yield_to_option(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2026-06-18", "mode": "yield_to_put", "clean_price": "98.00"},
            bond,
        ),
    )
    assert ytc.yield_pct is not None and ytp.yield_pct is not None


def test_floater_floor_cap_fixing_and_discount_margin() -> None:
    snap = parse_market_snapshot(
        {
            "as_of": "2026-06-18",
            "curves": {
                "INR-OIS": {
                    "compounding": "continuous",
                    "interpolation": "loglinear_df",
                    "nodes": [
                        {"tenor_years": "0.5", "rate": "0.060"},
                        {"tenor_years": "2.0", "rate": "0.065"},
                        {"tenor_years": "5.0", "rate": "0.070"},
                    ],
                }
            },
            "fixings": {"MIBOR-6M": {"2026-03-13": "0.055"}},
        }
    )
    # Floater with floor=7.00% and cap=8.00%
    frn = TermSheet.from_dict(
        {
            "instrument_id": "FRN-2029",
            "kind": "floating",
            "face_value": "100",
            "issue_date": "2026-03-15",
            "maturity_date": "2029-03-15",
            "frequency": 2,
            "day_count": "ACT/365F",
            "floating": {
                "index": "MIBOR-6M",
                "spread_bps": "100",
                "floor": "7.00",
                "cap": "8.00",
                "fixing_lag_days": 2,
            },
        }
    )
    sched = project_floater_schedule(frn, snap)
    # First period fixing 5.5% + 100bps = 6.5% -> bound by floor 7.00%!
    assert sched.rows[0].coupon_rate == Decimal("7.00")
    assert all(Decimal("7.00") <= r.coupon_rate <= Decimal("8.00") for r in sched.rows)

    req_p = ValuationRequest.from_dict(
        {"settlement_date": "2026-06-18", "mode": "price_from_curve", "z_spread_bps": "45"}, frn
    )
    rp = price_floater_reference(frn, req_p, snap)
    req_dm = ValuationRequest.from_dict(
        {"settlement_date": "2026-06-18", "mode": "discount_margin", "clean_price": str(rp.clean_price)},
        frn,
    )
    rdm = price_floater_reference(frn, req_dm, snap)
    assert rdm.z_spread_bps is not None
    assert abs(rdm.z_spread_bps - Decimal("45")) < Decimal("1e-10")


def test_par_curve_bootstrap_and_effective_duration() -> None:
    par_nodes = [
        (Decimal("0.5"), Decimal("0.060")),
        (Decimal("1.0"), Decimal("0.064")),
        (Decimal("1.5"), Decimal("0.067")),
        (Decimal("2.0"), Decimal("0.070")),
    ]
    zero_curve = bootstrap_par_curve("PAR-BOOT", par_nodes, as_of=date(2026, 6, 18), frequency=2)
    # Verify 2Y semi-annual par bond at 7.0% coupon prices to exactly 100 on zero_curve
    pv = Decimal("0")
    for k in range(1, 5):
        t_k = Decimal(k) / Decimal("2")
        df_k = curve_discount_factor(zero_curve, t_k)
        cf = Decimal("3.5") if k < 4 else Decimal("103.5")
        pv += cf * df_k
    assert abs(pv - Decimal("100")) < Decimal("1e-12")

    # Effective duration on curve-priced fixed bond
    bond = TermSheet.from_dict(
        {
            "instrument_id": "EFF-DUR",
            "kind": "fixed",
            "issue_date": "2024-06-18",
            "maturity_date": "2031-06-18",
            "coupon_rate": "7.5",
            "frequency": 2,
            "day_count": "30/360 US",
        }
    )
    snap = parse_market_snapshot(
        {
            "as_of": "2026-06-18",
            "curves": {
                "B": {
                    "nodes": [{"tenor_years": "1", "rate": "0.07"}, {"tenor_years": "10", "rate": "0.075"}]
                }
            },
        }
    )
    rc = price_bond_from_curve_reference(
        bond,
        ValuationRequest.from_dict({"settlement_date": "2026-06-18", "mode": "price_from_curve"}, bond),
        snap,
    )
    assert rc.risk is not None
    assert rc.risk.effective_duration is not None and rc.risk.effective_convexity is not None
    assert abs(rc.risk.effective_duration - rc.risk.modified_duration) < Decimal("0.2")


def test_dem_07_bootstrap_interval_coverage_calibration() -> None:
    """DEM-7: Across 1000 seeded simulations, 95% bootstrap CI coverage lies in 92%-98%."""
    rng = np.random.Generator(np.random.PCG64(777))
    true_e = -2.0
    n_pts = 40
    n_sims = 1000
    ln_p = np.log(np.linspace(95.0, 105.0, n_pts))
    covered = 0
    for sim in range(n_sims):
        noise = rng.normal(0.0, 0.02, size=n_pts)
        ln_q = 10.0 + true_e * ln_p + noise
        _, _, _ = _ols_simple(ln_p, ln_q)
        lo, hi = _bootstrap_slope_ci(ln_p, ln_q, n_resamples=600, seed=1000 + sim)
        if lo <= true_e <= hi:
            covered += 1
    coverage = covered / n_sims
    assert 0.92 <= coverage <= 0.98, f"Bootstrap coverage {coverage:.3f} outside [0.92, 0.98]"
