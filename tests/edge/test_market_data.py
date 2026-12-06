"""Edge-case tests for market data validation (section 9.2)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from bondengine.errors import BondEngineError
from bondengine.market import curve_zero_rate, parse_market_snapshot


def test_reject_duplicate_unsorted_negative_tenors_and_missing_as_of() -> None:
    with pytest.raises(BondEngineError):
        parse_market_snapshot({"curves": {"A": {"nodes": [{"tenor_years": "1", "rate": "0.05"}]}}})

    for bad_nodes in (
        [{"tenor_years": "1", "rate": "0.05"}, {"tenor_years": "1", "rate": "0.06"}],
        [{"tenor_years": "2", "rate": "0.05"}, {"tenor_years": "1", "rate": "0.06"}],
        [{"tenor_years": "-1", "rate": "0.05"}],
        [],
    ):
        with pytest.raises(BondEngineError):
            parse_market_snapshot({"as_of": "2026-06-18", "curves": {"C1": {"nodes": bad_nodes}}})


def test_single_node_curve_and_negative_rate_flag() -> None:
    snap = parse_market_snapshot(
        {
            "as_of": "2026-06-18",
            "curves": {"SINGLE": {"nodes": [{"tenor_years": "3", "rate": "-0.005"}]}},
        }
    )
    assert "NEGATIVE_RATE" in snap.warnings
    c = snap.curves["SINGLE"]
    assert curve_zero_rate(c, Decimal("0.5")) == Decimal("-0.005")
    assert curve_zero_rate(c, Decimal("10")) == Decimal("-0.005")
