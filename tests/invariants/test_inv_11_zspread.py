"""Invariant tests INV-11 (curve properties) and Z-spread round trip."""

from __future__ import annotations

from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.domain import TermSheet, ValuationRequest
from bondengine.market import curve_discount_factor, curve_zero_rate, parse_market_snapshot
from bondengine.pricing import price_bond_from_curve_reference


def test_inv_11_curve_properties() -> None:
    """INV-11: DF(0)=1; nodes reproduced exactly; DF>0; flat extrapolation; negative forwards flagged."""
    for interp in ("linear_zero", "loglinear_df"):
        snap = parse_market_snapshot(
            {
                "as_of": "2026-06-18",
                "curves": {
                    "TEST": {
                        "compounding": "continuous",
                        "interpolation": interp,
                        "nodes": [
                            {"tenor_years": "1", "rate": "0.08"},
                            {"tenor_years": "2", "rate": "0.03"},  # implies negative forward
                            {"tenor_years": "5", "rate": "0.06"},
                        ],
                    }
                },
            }
        )
        assert "NEGATIVE_FORWARD_RATE" in snap.warnings
        c = snap.curves["TEST"]
        assert curve_discount_factor(c, Decimal("0")) == Decimal("1")
        for node in c.nodes:
            assert curve_zero_rate(c, node.tenor_years) == node.rate
            assert curve_discount_factor(c, node.tenor_years) > 0
        # Flat extrapolation below min and above max
        assert curve_zero_rate(c, Decimal("0.25")) == c.nodes[0].rate
        assert curve_zero_rate(c, Decimal("10")) == c.nodes[-1].rate


@settings(derandomize=True, max_examples=25)
@given(
    z_bps=st.decimals(min_value=Decimal("-300"), max_value=Decimal("800"), places=2),
    interp=st.sampled_from(["linear_zero", "loglinear_df"]),
)
def test_zspread_round_trip(z_bps: Decimal, interp: str) -> None:
    """INV-04 (Z-spread): spread_from_price(price_from_curve(z)) == z."""
    bond = TermSheet.from_dict(
        {
            "instrument_id": "EXAMPLE-NCD-2031",
            "kind": "fixed",
            "currency": "INR",
            "face_value": "100",
            "issue_date": "2024-03-15",
            "maturity_date": "2031-03-15",
            "coupon_rate": "8.25",
            "frequency": 2,
            "day_count": "30/360 US",
            "business_day_convention": "following",
            "maturity_business_day_convention": "preceding",
            "calendar": "sample-weekends-only",
            "end_of_month": False,
            "redemption_pct": "100",
        }
    )
    snap = parse_market_snapshot(
        {
            "as_of": "2026-06-18",
            "curves": {
                "INR": {
                    "compounding": "semi_annual",
                    "interpolation": interp,
                    "nodes": [
                        {"tenor_years": "0.5", "rate": "0.062"},
                        {"tenor_years": "2", "rate": "0.067"},
                        {"tenor_years": "5", "rate": "0.071"},
                        {"tenor_years": "10", "rate": "0.075"},
                    ],
                }
            },
        }
    )
    rp = price_bond_from_curve_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2026-06-18", "mode": "price_from_curve", "z_spread_bps": str(z_bps)},
            bond,
        ),
        snap,
    )
    rs = price_bond_from_curve_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2026-06-18", "mode": "spread_from_price", "clean_price": str(rp.clean_price)},
            bond,
        ),
        snap,
    )
    assert rs.z_spread_bps is not None
    assert abs(rs.z_spread_bps - z_bps) < Decimal("1e-12")
