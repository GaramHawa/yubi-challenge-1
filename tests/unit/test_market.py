"""Unit tests for MarketSnapshot, curves, interpolators, quotes, and Z-spread."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from bondengine.domain import TermSheet, ValuationRequest
from bondengine.market import (
    MarketSnapshotStore,
    curve_discount_factor,
    curve_zero_rate,
    parse_market_snapshot,
)
from bondengine.pricing import price_bond_from_curve_reference


def test_snapshot_content_addressing_and_store() -> None:
    payload = {
        "as_of": "2026-06-18",
        "curves": {
            "INR-GSEC": {
                "compounding": "semi_annual",
                "day_count": "ACT/365F",
                "interpolation": "loglinear_df",
                "nodes": [
                    {"tenor_years": "0.5", "rate": "0.065"},
                    {"tenor_years": "2.0", "rate": "0.070"},
                    {"tenor_years": "5.0", "rate": "0.074"},
                ],
            }
        },
    }
    s1 = parse_market_snapshot(payload)
    s2 = parse_market_snapshot(payload)
    assert s1.snapshot_id == s2.snapshot_id

    store = MarketSnapshotStore()
    store.put(s1)
    assert store.get(s1.snapshot_id) == s1
    assert store.get_active() == s1


def test_quote_policy_flags() -> None:
    snap = parse_market_snapshot(
        {
            "as_of": "2026-06-18",
            "max_quote_age_days": 1,
            "curves": {
                "BASE": {
                    "nodes": [{"tenor_years": "1", "rate": "0.07"}],
                }
            },
            "quotes": [
                {
                    "instrument_id": "Q1",
                    "bid": "101.0",
                    "ask": "100.5",
                    "timestamp": "2026-06-15",
                    "quote_type": "clean_price",
                },
                {
                    "instrument_id": "Q2",
                    "last": "150.0",
                    "timestamp": "2026-06-18",
                    "quote_type": "yield_pct",
                },
            ],
        }
    )
    assert "STALE:Q1" in snap.warnings
    assert "CROSSED:Q1" in snap.warnings
    assert "OUTLIER:Q2" in snap.warnings


def test_curve_date_nodes_and_linear_zero() -> None:
    snap = parse_market_snapshot(
        {
            "as_of": "2026-06-18",
            "curves": {
                "DATE-CURVE": {
                    "compounding": "continuous",
                    "day_count": "ACT/365F",
                    "interpolation": "linear_zero",
                    "nodes": [
                        {"date": "2027-06-18", "rate": "0.06"},
                        {"date": "2029-06-18", "rate": "0.08"},
                    ],
                }
            },
        }
    )
    c = snap.curves["DATE-CURVE"]
    assert curve_discount_factor(c, Decimal("0")) == Decimal("1")
    r_mid = curve_zero_rate(c, Decimal("2"))
    assert abs(r_mid - Decimal("0.07")) < Decimal("1e-3")


def test_zspread_pricing_and_solver(example_bond_payload: dict[str, object]) -> None:
    bond = TermSheet.from_dict(example_bond_payload["bond"])  # type: ignore[arg-type]
    snap = parse_market_snapshot(
        {
            "as_of": "2026-06-18",
            "curves": {
                "INR-BENCH": {
                    "compounding": "continuous",
                    "day_count": "ACT/365F",
                    "interpolation": "loglinear_df",
                    "nodes": [
                        {"tenor_years": "1", "rate": "0.068"},
                        {"tenor_years": "5", "rate": "0.072"},
                        {"tenor_years": "10", "rate": "0.075"},
                    ],
                }
            },
        }
    )
    req_p = ValuationRequest.from_dict(
        {
            "settlement_date": "2026-06-18",
            "mode": "price_from_curve",
            "z_spread_bps": "75.5",
        },
        bond,
    )
    res_p = price_bond_from_curve_reference(bond, req_p, snap)
    req_s = ValuationRequest.from_dict(
        {
            "settlement_date": "2026-06-18",
            "mode": "spread_from_price",
            "clean_price": str(res_p.clean_price),
        },
        bond,
    )
    res_s = price_bond_from_curve_reference(bond, req_s, snap)
    assert res_s.z_spread_bps is not None
    assert abs(res_s.z_spread_bps - Decimal("75.5")) < Decimal("1e-12")
    assert res_p.settlement_date == date(2026, 6, 18)
