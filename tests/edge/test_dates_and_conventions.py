"""Edge-case tests for dates and conventions (section 9.2)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.domain import TermSheet, ValuationRequest
from bondengine.errors import BondEngineError
from bondengine.schedule import generate_schedule


def test_feb29_maturity_and_leap_year_eom() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "LEAP-EOM",
            "kind": "fixed",
            "issue_date": "2024-02-29",
            "maturity_date": "2028-02-29",
            "coupon_rate": "7.0",
            "frequency": 2,
            "day_count": "ACT/ACT ISDA",
            "end_of_month": True,
        }
    )
    table = generate_schedule(bond)
    assert table.rows[0].period_end == date(2024, 8, 31)
    assert table.rows[1].period_end == date(2025, 2, 28)
    assert table.rows[-1].period_end == date(2028, 2, 29)


def test_very_short_1day_and_100yr_and_range_limits() -> None:
    short_bond = TermSheet.from_dict(
        {
            "instrument_id": "ONE-DAY",
            "kind": "zero",
            "issue_date": "2026-06-18",
            "maturity_date": "2026-06-19",
            "day_count": "ACT/365F",
        }
    )
    assert len(generate_schedule(short_bond).rows) == 1

    century = TermSheet.from_dict(
        {
            "instrument_id": "CENTURY-100",
            "kind": "fixed",
            "issue_date": "2020-01-01",
            "maturity_date": "2120-01-01",
            "coupon_rate": "6.0",
            "frequency": 2,
            "day_count": "30/360 US",
        }
    )
    assert len(generate_schedule(century).rows) == 200

    limit_bond = TermSheet.from_dict(
        {
            "instrument_id": "LIMITS",
            "kind": "zero",
            "issue_date": "1900-01-01",
            "maturity_date": "2200-12-31",
            "day_count": "ACT/365F",
        }
    )
    assert len(generate_schedule(limit_bond).rows) == 1

    with pytest.raises(BondEngineError):
        TermSheet.from_dict(
            {
                "instrument_id": "OUT-OF-RANGE",
                "kind": "zero",
                "issue_date": "1899-12-31",
                "maturity_date": "2030-01-01",
            }
        )


def test_settlement_boundary_validation() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "SETTLE-BND",
            "kind": "fixed",
            "issue_date": "2025-01-01",
            "maturity_date": "2027-01-01",
            "coupon_rate": "5.0",
            "frequency": 2,
            "day_count": "ACT/365F",
        }
    )
    with pytest.raises(BondEngineError):
        ValuationRequest.from_dict({"settlement_date": "2024-12-31", "mode": "price_from_yield", "yield_pct": "5"}, bond)
    with pytest.raises(BondEngineError):
        ValuationRequest.from_dict({"settlement_date": "2027-01-02", "mode": "price_from_yield", "yield_pct": "5"}, bond)
    req_mat = ValuationRequest.from_dict(
        {"settlement_date": "2027-01-01", "mode": "price_from_yield", "yield_pct": "5"}, bond
    )
    assert req_mat.settlement_date == date(2027, 1, 1)


def test_amortizing_with_final_stub_and_explicit_schedule() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "AMORT-STUB",
            "kind": "amortizing",
            "face_value": "1000",
            "issue_date": "2024-01-01",
            "penultimate_coupon_date": "2025-01-01",
            "maturity_date": "2025-04-01",
            "coupon_rate": "8.0",
            "frequency": 2,
            "day_count": "ACT/ACT ICMA",
            "amortization": [
                {"date": "2024-07-01", "pct_of_original_face": "25"},
                {"date": "2025-01-01", "pct_of_original_face": "25"},
                {"date": "2025-04-01", "pct_of_original_face": "50"},
            ],
        }
    )
    table = generate_schedule(bond)
    assert [r.principal_amount for r in table.rows] == [
        Decimal("250"),
        Decimal("250"),
        Decimal("500"),
    ]


def test_reject_non_iso_dates_and_float_inputs() -> None:
    with pytest.raises(BondEngineError):
        TermSheet.from_dict(
            {
                "instrument_id": "BAD-DATE",
                "kind": "fixed",
                "issue_date": "15/03/2024",
                "maturity_date": "15/03/2031",
                "coupon_rate": "8.25",
            }
        )
    with pytest.raises(BondEngineError):
        TermSheet.from_dict(
            {
                "instrument_id": "BAD-FLOAT",
                "kind": "fixed",
                "issue_date": "2024-03-15",
                "maturity_date": "2031-03-15",
                "coupon_rate": 8.25,  # raw Python float rejected
            }
        )
