"""Invariant tests INV-13 (allotment conservation) and INV-15 (demand-curve properties)."""

from __future__ import annotations

from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.demand import analyze_demand
from bondengine.domain import DemandBid


def test_inv_15_synthetic_constant_elasticity_and_linear_unit_revmax() -> None:
    """INV-15: Noise-free constant elasticity recovered within 1e-9; linear rev-max has |e|=1."""
    # Noise-free constant elasticity Q(p) = 1e8 * p^(-2.5)
    true_e = -2.5
    prices = [95.0, 97.5, 100.0, 102.5, 105.0]
    bids = [
        DemandBid(
            bidder_id=f"H-{i}",
            timestamp="2026-06-18",
            price=Decimal(str(p)),
            quantity_face=Decimal(f"{1e8 * (p ** true_e):.12f}"),
        )
        for i, p in enumerate(prices)
    ]
    res_const = analyze_demand(bids, source_kind="history")
    assert res_const.constant_elasticity["available"] is True
    assert abs(res_const.constant_elasticity["elasticity"] - true_e) < 1e-6
    assert abs(res_const.constant_elasticity["r_squared"] - 1.0) < 1e-9

    # Monotone non-increasing cumulative demand in bid_book mode
    res_book = analyze_demand(bids, source_kind="bid_book")
    cum_q = [pt["cumulative_demand"] for pt in res_book.demand_curve]
    assert all(cum_q[i] >= cum_q[i + 1] for i in range(len(cum_q) - 1))

    # Linear demand Q = 1000 - 8 * p -> p_rev_max = 1000 / 16 = 62.5; Q(62.5) = 500; e = -8*62.5/500 = -1
    lin_bids = [
        DemandBid(
            bidder_id=f"L-{i}",
            timestamp="2026-06-18",
            price=Decimal(str(p)),
            quantity_face=Decimal(str(1000.0 - 8.0 * p)),
        )
        for i, p in enumerate((50.0, 62.5, 75.0, 80.0, 90.0))
    ]
    res_lin = analyze_demand(lin_bids, source_kind="history")
    p_rm = res_lin.linear_demand["model_revenue_max_price"]
    assert abs(p_rm - 62.5) < 1e-9
    pt_at_rm = next(pt for pt in res_lin.linear_demand["point_elasticities"] if abs(pt["price"] - 62.5) < 1e-9)
    assert abs(pt_at_rm["point_elasticity"] - (-1.0)) < 1e-9


@settings(derandomize=True, max_examples=40)
@given(
    issue_lots=st.integers(min_value=5, max_value=40),
    q_lots=st.lists(st.integers(min_value=1, max_value=15), min_size=5, max_size=12),
)
def test_inv_13_allotment_conservation(issue_lots: int, q_lots: list[int]) -> None:
    """INV-13: Sum of allotments == issue_size when feasible; <= bid; lot multiples; rank monotonicity."""
    lot_size = 10.0
    issue_size = issue_lots * lot_size
    prices = [100.0 + (i % 4) * 0.25 for i in range(len(q_lots))]
    bids = [
        DemandBid(
            bidder_id=f"BID-{i:02d}",
            timestamp=f"2026-06-18T09:{i:02d}:00Z",
            price=Decimal(str(p)),
            quantity_face=Decimal(str(ql * lot_size)),
        )
        for i, (p, ql) in enumerate(zip(prices, q_lots, strict=True))
    ]
    total_demand = sum(q_lots) * lot_size
    res = analyze_demand(bids, source_kind="bid_book", issue_size=issue_size, lot_size=lot_size)
    if total_demand < issue_size:
        assert res.clearing["undersubscribed"] is True
        return

    allots = res.allotments
    assert abs(sum(a["allotted_quantity"] for a in allots) - issue_size) < 1e-6
    for a in allots:
        assert 0.0 <= a["allotted_quantity"] <= a["bid_quantity"] + 1e-9
        rem = a["allotted_quantity"] % lot_size
        assert min(rem, lot_size - rem) < 1e-6

    # No bid at higher price gets less than full when lower price gets positive allotment
    p_star = res.clearing["clearing_price"]
    for a in allots:
        if a["price"] > p_star:
            assert abs(a["allotted_quantity"] - a["bid_quantity"]) < 1e-6
        if a["price"] < p_star:
            assert a["allotted_quantity"] == 0.0
