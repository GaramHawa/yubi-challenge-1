"""Edge-case tests for pricing numerics, simple final period, compounding, and explain trace."""

from __future__ import annotations

from decimal import Decimal

import pytest

from bondengine.domain import TermSheet, ValuationRequest
from bondengine.errors import BondEngineError
from bondengine.pricing import price_bond_reference


def test_zero_negative_and_huge_yields(example_bond_payload: dict[str, object]) -> None:
    bond = TermSheet.from_dict(example_bond_payload["bond"])  # type: ignore[arg-type]

    # Yield exactly 0
    r0 = price_bond_reference(
        bond,
        ValuationRequest.from_dict({"settlement_date": "2026-06-18", "mode": "price_from_yield", "yield_pct": "0"}, bond),
    )
    total_cf = sum(row.total_amount for row in r0.cashflows.rows)
    assert abs(r0.dirty_price - total_cf) < Decimal("1e-12")

    # Negative yield -> price above sum of all cash flows
    r_neg = price_bond_reference(
        bond,
        ValuationRequest.from_dict({"settlement_date": "2026-06-18", "mode": "price_from_yield", "yield_pct": "-2.5"}, bond),
    )
    assert r_neg.dirty_price > total_cf
    assert "NEGATIVE_YIELD" in r_neg.warnings

    # Round trip at negative yield and huge 1000% yield
    for target_y in ("-2.5", "1000"):
        rp = price_bond_reference(
            bond,
            ValuationRequest.from_dict(
                {"settlement_date": "2026-06-18", "mode": "price_from_yield", "yield_pct": target_y}, bond
            ),
        )
        ry = price_bond_reference(
            bond,
            ValuationRequest.from_dict(
                {"settlement_date": "2026-06-18", "mode": "yield_from_dirty", "dirty_price": str(rp.dirty_price)},
                bond,
            ),
        )
        assert ry.yield_pct is not None
        assert abs(ry.yield_pct - Decimal(target_y)) < Decimal("1e-12")


def test_final_period_simple_vs_compound_and_compounding_bases() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "FINAL-SIMP",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2025-03-15",
            "maturity_date": "2026-09-15",
            "coupon_rate": "8.0",
            "frequency": 2,
            "day_count": "30/360 US",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    r_simple = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {
                "settlement_date": "2026-06-15",
                "mode": "price_from_yield",
                "yield_pct": "6.0",
                "final_period_simple_interest": True,
            },
            bond,
        ),
    )
    r_comp = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {
                "settlement_date": "2026-06-15",
                "mode": "price_from_yield",
                "yield_pct": "6.0",
                "final_period_simple_interest": False,
            },
            bond,
        ),
    )
    # 104 / (1 + 0.5*0.03) vs 104 / (1.03)^0.5
    assert r_simple.dirty_price != r_comp.dirty_price

    # Compounding conversions: annual and continuous round trip
    for comp in ("annual", "continuous"):
        rp = price_bond_reference(
            bond,
            ValuationRequest.from_dict(
                {
                    "settlement_date": "2025-06-15",
                    "mode": "price_from_yield",
                    "yield_pct": "7.5",
                    "compounding": comp,
                },
                bond,
            ),
        )
        ry = price_bond_reference(
            bond,
            ValuationRequest.from_dict(
                {
                    "settlement_date": "2025-06-15",
                    "mode": "yield_from_clean",
                    "clean_price": str(rp.clean_price),
                    "compounding": comp,
                },
                bond,
            ),
        )
        assert ry.yield_pct is not None
        assert abs(ry.yield_pct - Decimal("7.5")) < Decimal("1e-12")


def test_explain_trace_and_out_of_range_error(example_bond_payload: dict[str, object]) -> None:
    bond = TermSheet.from_dict(example_bond_payload["bond"])  # type: ignore[arg-type]
    req = ValuationRequest.from_dict(example_bond_payload["valuation"], bond)  # type: ignore[arg-type]
    req_with_explain = ValuationRequest(
        settlement_date=req.settlement_date,
        mode=req.mode,
        yield_pct=req.yield_pct,
        compounding=req.compounding,
        explain=True,
    )
    res = price_bond_reference(bond, req_with_explain)
    assert len(res.explain_steps) == 5
    assert res.explain_steps[0]["step"] == "settlement"

    with pytest.raises(BondEngineError) as exc:
        price_bond_reference(
            bond,
            ValuationRequest.from_dict(
                {"settlement_date": "2026-06-18", "mode": "yield_from_dirty", "dirty_price": "-5"},
                bond,
            ),
        )
    assert exc.value.code.value == "OUT_OF_RANGE"


def test_coupon_zero_nonzero_redemption_and_freq_12() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "ZERO-CPN-PREM",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2025-01-01",
            "maturity_date": "2026-01-01",
            "coupon_rate": "0",
            "frequency": 12,
            "day_count": "30/360 US",
            "redemption_pct": "105",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    res = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2025-01-01", "mode": "price_from_yield", "yield_pct": "6.0"}, bond
        ),
    )
    expected = Decimal("105") / (Decimal("1.005") ** 12)
    assert abs(res.clean_price - expected) < Decimal("1e-12")
