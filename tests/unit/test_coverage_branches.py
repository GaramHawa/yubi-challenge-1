"""Targeted unit tests for error branches and extra coverage across core packages."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondengine.calendars import Calendar, joint_calendar, resolve_calendar
from bondengine.daycount import DAYCOUNT_REGISTRY, year_fraction_vec
from bondengine.demand import parse_demand_json_bytes, parse_demand_rows
from bondengine.domain import TermSheet, ValuationRequest
from bondengine.errors import BondEngineError
from bondengine.market import bootstrap_par_curve, parse_market_snapshot
from bondengine.pricing import build_fast_table, price_bond_fast, price_bond_reference


def test_calendar_error_branches_and_joint_resolve() -> None:
    with pytest.raises(BondEngineError):
        Calendar(name="all-wknd", weekend_days=frozenset(range(7)))
    with pytest.raises(BondEngineError):
        Calendar(name="bad-day", weekend_days=frozenset({9}))
    with pytest.raises(BondEngineError):
        joint_calendar("empty", [])
    with pytest.raises(BondEngineError):
        resolve_calendar([])

    jc = resolve_calendar(["sample-weekends-only", "weekend-fri-sat"])
    assert not jc.is_business_day(date(2026, 6, 19))
    assert not jc.is_business_day(date(2026, 6, 21))

    jc_plus = resolve_calendar("sample-weekends-only+weekend-fri-sat")
    assert jc_plus.weekend_days == jc.weekend_days


def test_daycount_vectorized_icma_and_errors() -> None:
    icma = DAYCOUNT_REGISTRY.get("ACT/ACT ICMA")
    with pytest.raises(BondEngineError):
        icma.day_count(date(2026, 5, 1), date(2026, 1, 1))
    with pytest.raises(BondEngineError):
        icma.year_fraction(date(2026, 1, 1), date(2026, 7, 1), frequency=None)

    a1 = np.array(["2024-01-15", "2024-03-15"], dtype="datetime64[D]")
    a2 = np.array(["2024-09-15", "2024-09-15"], dtype="datetime64[D]")
    rs = np.array(["2024-03-15", "2024-03-15"], dtype="datetime64[D]")
    re_ = np.array(["2024-09-15", "2024-09-15"], dtype="datetime64[D]")
    vec = year_fraction_vec(a1, a2, "ACT/ACT ICMA", ref_start=rs, ref_end=re_, frequency=2)
    assert abs(vec[1] - 0.5) < 1e-12
    assert vec[0] > 0.5


def test_settlement_on_maturity_and_fast_empty_table() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "MAT-SETTLE",
            "kind": "fixed",
            "issue_date": "2025-01-01",
            "maturity_date": "2026-01-01",
            "coupon_rate": "6.0",
            "frequency": 2,
            "day_count": "ACT/365F",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    req = ValuationRequest.from_dict(
        {"settlement_date": "2026-01-01", "mode": "price_from_yield", "yield_pct": "6.0"}, bond
    )
    r_ref = price_bond_reference(bond, req)
    r_fast = price_bond_fast(bond, req)
    assert "NO_REMAINING_CASHFLOWS" in r_ref.warnings
    assert "NO_REMAINING_CASHFLOWS" in r_fast.warnings

    tbl, _ = build_fast_table([], [])
    assert tbl.bytes_per_cashflow_row() == 0.0


def test_market_error_branches_and_bootstrap_errors() -> None:
    with pytest.raises(BondEngineError):
        bootstrap_par_curve("EMPTY", [], date(2026, 6, 18))
    with pytest.raises(BondEngineError):
        bootstrap_par_curve("NEG-T", [(Decimal("-1"), Decimal("0.05"))], date(2026, 6, 18))
    with pytest.raises(BondEngineError):
        parse_market_snapshot(
            {
                "as_of": "2026-06-18",
                "curves": {"C": {"compounding": "bogus", "nodes": [{"tenor_years": "1", "rate": "0.05"}]}},
            }
        )


def test_demand_json_and_validation_errors() -> None:
    parsed = parse_demand_json_bytes(b'{"bids": [{"bidder_id": "A", "price": "100", "quantity_face": "10"}]}')
    assert len(parsed) == 1
    with pytest.raises(BondEngineError):
        parse_demand_rows([])
    with pytest.raises(BondEngineError):
        parse_demand_rows([{"bidder_id": "A", "price": "-5", "quantity_face": "10"}])
    with pytest.raises(BondEngineError):
        parse_demand_rows([{"bidder_id": "A", "yield_pct": "7.5", "quantity_face": "10"}])
