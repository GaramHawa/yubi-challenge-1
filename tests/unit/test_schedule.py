"""Unit tests for cash-flow schedule generation and cache transparency."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

from bondengine.config import make_decimal_context
from bondengine.domain import TermSheet
from bondengine.schedule import ScheduleCache, generate_schedule, remaining_cashflows


def test_example_bond_schedule_and_differing_maturity_rule(example_bond_payload: dict[str, object]) -> None:
    bond = TermSheet.from_dict(example_bond_payload["bond"])  # type: ignore[arg-type]
    table = generate_schedule(bond)
    assert len(table.rows) == 14
    # 2026-09-15 is Tuesday, 2028-09-15 Friday, 2031-03-15 is Saturday!
    # maturity_business_day_convention is "preceding" -> Friday 2031-03-14
    assert table.rows[-1].period_end == date(2031, 3, 15)
    assert table.rows[-1].pay_date == date(2031, 3, 14)
    # Earlier Saturday coupon 2024-06/etc: 2029-09-15 is Saturday -> "following" -> 2029-09-17
    sep29 = next(r for r in table.rows if r.period_end == date(2029, 9, 15))
    assert sep29.pay_date == date(2029, 9, 17)


def test_step_up_and_amortizing_equal_installments() -> None:
    step_bond = TermSheet.from_dict(
        {
            "instrument_id": "STEP-1",
            "kind": "step_up",
            "face_value": "1000",
            "issue_date": "2024-01-01",
            "maturity_date": "2026-01-01",
            "coupon_rate": "6.0",
            "coupon_schedule": [
                {"from_date": "2024-01-01", "rate": "6.0"},
                {"from_date": "2025-01-01", "rate": "8.0"},
            ],
            "frequency": 1,
            "day_count": "ACT/365F",
        }
    )
    st = generate_schedule(step_bond)
    assert [r.coupon_rate for r in st.rows] == [Decimal("6.0"), Decimal("8.0")]

    amort_bond = TermSheet.from_dict(
        {
            "instrument_id": "AMORT-3",
            "kind": "amortizing",
            "face_value": "100",
            "issue_date": "2024-01-01",
            "maturity_date": "2027-01-01",
            "coupon_rate": "9.0",
            "frequency": 1,
            "day_count": "30/360 US",
            "equal_installments": 3,
        }
    )
    at = generate_schedule(amort_bond)
    with localcontext(make_decimal_context()):
        assert sum(r.principal_amount for r in at.rows) == Decimal("100")
    assert at.rows[0].outstanding_principal == Decimal("100")
    assert at.rows[1].outstanding_principal < at.rows[0].outstanding_principal
    assert at.rows[2].outstanding_principal > Decimal("0")


def test_eom_and_stubs() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "STUB-EOM",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2024-01-15",
            "first_coupon_date": "2024-08-31",
            "penultimate_coupon_date": "2025-08-31",
            "maturity_date": "2025-11-30",
            "coupon_rate": "7.5",
            "frequency": 2,
            "day_count": "ACT/ACT ICMA",
            "end_of_month": True,
        }
    )
    table = generate_schedule(bond)
    assert [r.period_end for r in table.rows] == [
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
        date(2025, 11, 30),
    ]


def test_schedule_cache_transparency(example_bond_payload: dict[str, object]) -> None:
    bond = TermSheet.from_dict(example_bond_payload["bond"])  # type: ignore[arg-type]
    cache = ScheduleCache()
    cold = generate_schedule(bond, cache=cache)
    warm = generate_schedule(bond, cache=cache)
    cache.enabled = False
    disabled = generate_schedule(bond, cache=cache)
    assert cold == warm == disabled


def test_remaining_cashflows_on_coupon_date(example_bond_payload: dict[str, object]) -> None:
    bond = TermSheet.from_dict(example_bond_payload["bond"])  # type: ignore[arg-type]
    table = generate_schedule(bond)
    view = remaining_cashflows(bond, table, date(2025, 3, 17))  # pay_date for 2025-03-15 (Sat->Mon)
    assert all(r.pay_date > date(2025, 3, 17) for r in view.remaining_rows)
    assert view.previous_coupon_date == date(2025, 3, 15)
