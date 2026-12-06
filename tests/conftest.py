"""Shared pytest fixtures for bondengine tests."""

from __future__ import annotations

import pytest


@pytest.fixture
def example_bond_payload() -> dict[str, object]:
    """Return the specification's example single-bond request payload."""
    return {
        "bond": {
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
        },
        "valuation": {
            "settlement_date": "2026-06-18",
            "mode": "price_from_yield",
            "yield_pct": "7.90",
            "compounding": "semi_annual",
        },
        "explain": True,
    }
