"""Invariant tests INV-08, INV-09, INV-10."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, localcontext
from fractions import Fraction

from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.config import make_decimal_context
from bondengine.daycount import DAYCOUNT_REGISTRY
from bondengine.domain import TermSheet
from bondengine.schedule import generate_schedule, remaining_cashflows


@st.composite
def valid_term_sheets(draw: st.DrawFn) -> TermSheet:
    issue = draw(st.dates(min_value=date(2020, 1, 1), max_value=date(2026, 12, 31)))
    years = draw(st.integers(min_value=1, max_value=15))
    maturity = date(issue.year + years, issue.month, min(issue.day, 28))
    kind = draw(st.sampled_from(["fixed", "zero", "step_up", "amortizing"]))
    freq = 0 if kind == "zero" else draw(st.sampled_from([1, 2, 4, 12]))
    dc = draw(
        st.sampled_from(
            ["ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA", "30/360 US", "30E/360"]
        )
    )
    bdc = draw(st.sampled_from(["following", "modified_following", "preceding", "modified_preceding"]))
    mat_bdc = draw(st.sampled_from(["following", "modified_following", "preceding", "unadjusted"]))
    face = Decimal(draw(st.sampled_from(["100", "1000", "250.50"])))
    rate = Decimal("0") if kind == "zero" else Decimal(str(draw(st.integers(min_value=0, max_value=1500))) ) / Decimal("100")

    payload: dict[str, object] = {
        "instrument_id": "PROP-BOND",
        "kind": kind,
        "currency": "INR",
        "face_value": str(face),
        "issue_date": issue.isoformat(),
        "maturity_date": maturity.isoformat(),
        "coupon_rate": str(rate),
        "frequency": freq,
        "day_count": dc,
        "business_day_convention": bdc,
        "maturity_business_day_convention": mat_bdc,
        "calendar": "sample-weekends-only",
        "end_of_month": draw(st.booleans()),
    }
    if kind == "step_up":
        mid = issue + timedelta(days=(maturity - issue).days // 2)
        payload["coupon_schedule"] = [
            {"from_date": issue.isoformat(), "rate": str(rate)},
            {"from_date": mid.isoformat(), "rate": str(rate + Decimal("1.5"))},
        ]
    elif kind == "amortizing":
        payload["equal_installments"] = draw(st.integers(min_value=1, max_value=max(1, years * freq)))
    return TermSheet.from_dict(payload)


@settings(derandomize=True, max_examples=80)
@given(bond=valid_term_sheets())
def test_inv_08_cashflow_conservation(bond: TermSheet) -> None:
    """INV-08: Principal repayments sum to face_value; outstanding non-increasing >=0; coupon=out*rate*DCF."""
    ctx = make_decimal_context()
    table = generate_schedule(bond)
    with localcontext(ctx):
        assert sum((r.principal_amount for r in table.rows), Decimal("0")) == bond.face_value
    prev_out = bond.face_value
    for r in table.rows:
        assert Decimal("0") <= r.outstanding_principal <= prev_out
        prev_out = r.outstanding_principal
        dcf_dec = ctx.divide(Decimal(r.day_count_fraction.numerator), Decimal(r.day_count_fraction.denominator))
        expected_coupon = ctx.multiply(
            ctx.multiply(r.outstanding_principal, ctx.divide(r.coupon_rate, Decimal("100"))),
            dcf_dec,
        )
        assert r.coupon_amount == expected_coupon


@settings(derandomize=True, max_examples=80)
@given(bond=valid_term_sheets())
def test_inv_09_schedule_validity(bond: TermSheet) -> None:
    """INV-09: Dates strictly increasing; pay_date business day; no cf <= settlement."""
    table = generate_schedule(bond)
    for idx, r in enumerate(table.rows):
        assert r.period_start < r.period_end
        if idx > 0:
            assert r.period_start == table.rows[idx - 1].period_end
            assert r.pay_date > table.rows[idx - 1].pay_date
        if bond.business_day_convention != "unadjusted" and idx < len(table.rows) - 1:
            assert bond.calendar.is_business_day(r.pay_date)
    if bond.maturity_business_day_convention != "unadjusted":
        assert bond.calendar.is_business_day(table.rows[-1].pay_date)
    assert table.rows[-1].pay_date == bond.calendar.adjust(
        bond.maturity_date, bond.maturity_business_day_convention
    )

    mid_settle = bond.issue_date + timedelta(days=(bond.maturity_date - bond.issue_date).days // 2)
    view = remaining_cashflows(bond, table, mid_settle)
    assert all(r.pay_date > mid_settle for r in view.remaining_rows)


def test_inv_10_daycount_properties() -> None:
    """INV-10: Non-negative, additive across split points for ACT/360, ACT/365F, ACT/ACT ISDA."""
    d1 = date(2023, 3, 15)
    d_mid = date(2024, 2, 29)
    d2 = date(2025, 1, 10)
    for key in ("ACT/360", "ACT/365F", "ACT/ACT ISDA"):
        conv = DAYCOUNT_REGISTRY.get(key)
        f_full = conv.year_fraction(d1, d2)
        f_part = conv.year_fraction(d1, d_mid) + conv.year_fraction(d_mid, d2)
        assert f_full >= Fraction(0)
        assert f_full == f_part

    for key in ("30/360 US", "30E/360", "30/360 Bond Basis", "30E/360 ISDA"):
        conv = DAYCOUNT_REGISTRY.get(key)
        assert Fraction(0) <= conv.year_fraction(d1, d2) <= Fraction((d2 - d1).days + 5, 360)
