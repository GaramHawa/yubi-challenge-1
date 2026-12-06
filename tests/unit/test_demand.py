"""Unit tests for demand curve, elasticity estimation, clearing, and what-if."""

from __future__ import annotations

from datetime import date
from typing import Any

from bondengine.demand import analyze_demand, parse_demand_csv_bytes, parse_demand_rows
from bondengine.domain import TermSheet


def test_bid_book_with_yield_bids_and_clearing(example_bond_payload: dict[str, Any]) -> None:
    bond = TermSheet.from_dict(example_bond_payload["bond"])
    csv_data = (
        b"bidder_id,timestamp,yield_pct,quantity_face\n"
        b"B1,2026-06-18T09:00:00Z,7.80,100\n"
        b"B2,2026-06-18T09:01:00Z,7.90,150\n"
        b"B3,2026-06-18T09:02:00Z,8.00,200\n"
        b"B4,2026-06-18T09:03:00Z,8.10,250\n"
    )
    raw_rows = parse_demand_csv_bytes(csv_data)
    bids, kind = parse_demand_rows(
        raw_rows, bond=bond, settlement_date=date(2026, 6, 18), compounding="semi_annual"
    )
    assert kind == "bid_book"

    analysis = analyze_demand(
        bids,
        source_kind=kind,
        bond=bond,
        settlement_date=date(2026, 6, 18),
        compounding="semi_annual",
        issue_size=300.0,
        lot_size=10.0,
        what_if_yield_pct=7.95,
    )
    assert analysis.constant_elasticity["available"] is True
    assert analysis.constant_elasticity["elasticity"] < 0
    assert analysis.clearing["clearing_price"] is not None
    assert analysis.clearing["cut_off_yield_pct"] is not None
    assert abs(analysis.clearing["cut_off_yield_pct"] - 8.0) < 1e-4
    assert analysis.what_if is not None
    assert "constant_elasticity_demand" in analysis.what_if
    assert "demand" in analysis.summary.lower()


def test_history_mode_demand_analysis() -> None:
    raw = [
        {"date": "2026-01-01", "price": "98.0", "quantity": "500"},
        {"date": "2026-02-01", "price": "99.0", "quantity": "420"},
        {"date": "2026-03-01", "price": "100.0", "quantity": "350"},
        {"date": "2026-04-01", "price": "101.0", "quantity": "280"},
    ]
    bids, kind = parse_demand_rows(raw)
    assert kind == "history"
    res = analyze_demand(bids, source_kind=kind, issue_size=350.0, what_if_price=99.5)
    assert res.constant_elasticity["available"] is True
    assert res.linear_demand["available"] is True
    assert res.clearing["clearing_price"] == 100.0
    assert res.what_if is not None and res.what_if["linear_demand"] > 0
