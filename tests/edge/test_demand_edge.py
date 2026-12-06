"""Edge-case tests for demand and elasticity (section 9.2)."""

from __future__ import annotations

from decimal import Decimal

from bondengine.demand import analyze_demand
from bondengine.domain import DemandBid


def test_fewer_than_3_levels_zero_quantities_and_ties() -> None:
    # 2 price levels + 1 zero-quantity bid
    bids = [
        DemandBid("B1", "t1", Decimal("99.50"), Decimal("100")),
        DemandBid("B2", "t2", Decimal("99.50"), Decimal("50")),  # tie
        DemandBid("B3", "t3", Decimal("100.00"), Decimal("80")),
        DemandBid("B4", "t4", Decimal("100.50"), Decimal("0")),  # zero qty
    ]
    res = analyze_demand(bids, source_kind="bid_book", issue_size=230.0)
    assert "FEWER_THAN_3_PRICE_LEVELS" in res.warnings
    assert res.constant_elasticity["available"] is False
    assert len(res.arc_elasticities) == 1
    # Issue size exactly equal to cumulative demand at 99.50 (100+50+80=230)
    assert res.clearing["clearing_price"] == 99.50
    assert res.clearing["oversubscription_ratio"] == 1.0


def test_all_bids_at_one_price_and_undersubscribed() -> None:
    bids = [
        DemandBid("B1", "t1", Decimal("100.00"), Decimal("50")),
        DemandBid("B2", "t2", Decimal("100.00"), Decimal("75")),
    ]
    res = analyze_demand(bids, source_kind="bid_book", issue_size=200.0)
    assert "UNDERSUBSCRIBED" in res.warnings
    assert res.clearing["undersubscribed"] is True
    assert res.clearing["clearing_price"] is None


def test_perfectly_inelastic_history() -> None:
    bids = [
        DemandBid("H1", "d1", Decimal("98.0"), Decimal("100")),
        DemandBid("H2", "d2", Decimal("99.0"), Decimal("100")),
        DemandBid("H3", "d3", Decimal("100.0"), Decimal("100")),
    ]
    res = analyze_demand(bids, source_kind="history")
    assert res.constant_elasticity["available"] is True
    assert res.constant_elasticity["elasticity"] == 0.0
    assert res.constant_elasticity["classification"] == "inelastic"
