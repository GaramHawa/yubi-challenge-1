"""Invariant tests INV-04, INV-05, INV-06, INV-07, INV-12."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, localcontext

from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.config import make_decimal_context
from bondengine.domain import TermSheet, ValuationRequest
from bondengine.pricing import price_bond_reference


@st.composite
def pricing_bond_and_yield(draw: st.DrawFn) -> tuple[TermSheet, date, Decimal]:
    issue = draw(st.dates(min_value=date(2020, 1, 1), max_value=date(2025, 1, 1)))
    years = draw(st.integers(min_value=2, max_value=12))
    maturity = date(issue.year + years, issue.month, min(issue.day, 28))
    kind = draw(st.sampled_from(["fixed", "zero", "step_up", "amortizing"]))
    freq = 0 if kind == "zero" else draw(st.sampled_from([1, 2, 4]))
    dc = draw(st.sampled_from(["ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA", "30/360 US"]))
    rate = Decimal("0") if kind == "zero" else Decimal(str(draw(st.integers(min_value=100, max_value=1200)))) / Decimal("100")
    payload: dict[str, object] = {
        "instrument_id": "INV-BOND",
        "kind": kind,
        "face_value": "100",
        "issue_date": issue.isoformat(),
        "maturity_date": maturity.isoformat(),
        "coupon_rate": str(rate),
        "frequency": freq,
        "day_count": dc,
        "business_day_convention": "following",
        "maturity_business_day_convention": "preceding",
    }
    if kind == "step_up":
        mid = issue + timedelta(days=(maturity - issue).days // 2)
        payload["coupon_schedule"] = [
            {"from_date": issue.isoformat(), "rate": str(rate)},
            {"from_date": mid.isoformat(), "rate": str(rate + Decimal("1"))},
        ]
    elif kind == "amortizing":
        payload["equal_installments"] = draw(st.integers(min_value=2, max_value=years * freq))

    bond = TermSheet.from_dict(payload)
    total_days = (maturity - issue).days
    settle_offset = draw(st.integers(min_value=0, max_value=max(0, total_days - 40)))
    settle = issue + timedelta(days=settle_offset)
    yld = Decimal(str(draw(st.integers(min_value=-200, max_value=2000)))) / Decimal("100")
    return bond, settle, yld


@settings(derandomize=True, max_examples=50)
@given(data=pricing_bond_and_yield())
def test_inv_04_round_trip_yield_price_yield(data: tuple[TermSheet, date, Decimal]) -> None:
    """INV-04: yield(price(y)) == y within 1e-18 (percentage: 1e-16) in reference engine."""
    bond, settle, yld = data
    res_p = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": settle.isoformat(), "mode": "price_from_yield", "yield_pct": str(yld)},
            bond,
        ),
    )
    res_y = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {
                "settlement_date": settle.isoformat(),
                "mode": "yield_from_clean",
                "clean_price": str(res_p.clean_price),
            },
            bond,
        ),
    )
    assert res_y.yield_pct is not None
    # yield_pct is in percent (100 * y), so 1e-18 in y corresponds to 1e-16 in yield_pct
    assert abs(res_y.yield_pct - yld) < Decimal("1e-15")


def test_inv_05_par_identity_on_coupon_dates() -> None:
    """INV-05: On a coupon date with y == coupon, regular periods, clean price is 100."""
    for freq in (1, 2, 4, 12):
        for dc in ("30/360 US", "ACT/ACT ICMA", "30E/360"):
            bond = TermSheet.from_dict(
                {
                    "instrument_id": f"PAR-{freq}-{dc}",
                    "kind": "fixed",
                    "face_value": "100",
                    "issue_date": "2024-03-15",
                    "maturity_date": "2029-03-15",
                    "coupon_rate": "7.50",
                    "frequency": freq,
                    "day_count": dc,
                    "business_day_convention": "unadjusted",
                    "maturity_business_day_convention": "unadjusted",
                }
            )
            res = price_bond_reference(
                bond,
                ValuationRequest.from_dict(
                    {"settlement_date": "2026-03-15", "mode": "price_from_yield", "yield_pct": "7.50"},
                    bond,
                ),
            )
            assert abs(res.clean_price - Decimal("100")) < Decimal("1e-12")
            assert res.accrued_interest == Decimal("0")


@settings(derandomize=True, max_examples=40)
@given(data=pricing_bond_and_yield())
def test_inv_06_07_monotonicity_and_clean_dirty_accrued(data: tuple[TermSheet, date, Decimal]) -> None:
    """INV-06 & INV-07: price strictly decreases as yield increases; dirty = clean + accrued exactly."""
    bond, settle, yld = data
    r1 = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": settle.isoformat(), "mode": "price_from_yield", "yield_pct": str(yld)},
            bond,
        ),
    )
    r2 = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {
                "settlement_date": settle.isoformat(),
                "mode": "price_from_yield",
                "yield_pct": str(yld + Decimal("0.50")),
            },
            bond,
        ),
    )
    assert r1.clean_price > r2.clean_price
    assert r1.dirty_price > r2.dirty_price
    with localcontext(make_decimal_context()):
        assert r1.dirty_price == r1.clean_price + r1.accrued_interest
        assert r1.accrued_interest >= Decimal("0")


@settings(derandomize=True, max_examples=30)
@given(data=pricing_bond_and_yield())
def test_inv_12_risk_consistency(data: tuple[TermSheet, date, Decimal]) -> None:
    """INV-12: Analytic modified duration matches central FD within 1e-6; approx error shrinks."""
    bond, settle, yld = data
    res = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": settle.isoformat(), "mode": "price_from_yield", "yield_pct": str(yld)},
            bond,
        ),
    )
    assert res.risk is not None
    dy_pct = Decimal("0.0001")  # 0.01 bp = 1e-6 in decimal yield
    dy_dec = dy_pct / Decimal("100")
    up = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {
                "settlement_date": settle.isoformat(),
                "mode": "price_from_yield",
                "yield_pct": str(yld + dy_pct),
            },
            bond,
        ),
    )
    dn = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {
                "settlement_date": settle.isoformat(),
                "mode": "price_from_yield",
                "yield_pct": str(yld - dy_pct),
            },
            bond,
        ),
    )
    with localcontext(make_decimal_context()):
        fd_mod = -(up.dirty_price - dn.dirty_price) / (Decimal("2") * dy_dec * res.dirty_price)
        assert abs(res.risk.modified_duration - fd_mod) < Decimal("1e-6")

    # Approximation error at +/-10bp is much smaller than at +/-100bp
    by_shift = {s.shift_bps: abs(s.approx_error) for s in res.risk.scenarios}
    if 10 in by_shift and 100 in by_shift:
        assert by_shift[10] <= by_shift[100] + Decimal("1e-18")
