"""Invariant tests INV-01, INV-02, INV-03, INV-14, INV-17."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.batch import run_batch
from bondengine.domain import TermSheet, ValuationRequest
from bondengine.market import parse_market_snapshot
from bondengine.pricing import price_bond_both, price_bond_fast, price_bond_reference
from bondengine.schedule import ScheduleCache


def _make_sample_items(n: int = 12) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(n):
        items.append(
            {
                "bond": {
                    "instrument_id": f"DET-{i:03d}",
                    "kind": "fixed" if i % 3 != 0 else "amortizing",
                    "currency": "INR",
                    "face_value": "100",
                    "issue_date": "2024-03-15",
                    "maturity_date": f"{2028 + (i % 5)}-03-15",
                    "coupon_rate": f"{6.5 + (i % 4) * 0.5:.2f}",
                    "frequency": 2 if i % 2 == 0 else 4,
                    "day_count": "30/360 US" if i % 2 == 0 else "ACT/365F",
                    "business_day_convention": "following",
                    "maturity_business_day_convention": "preceding",
                    **({"equal_installments": 4} if i % 3 == 0 else {}),
                },
                "valuation": {
                    "settlement_date": "2026-06-18",
                    "mode": "price_from_yield" if i % 2 == 0 else "yield_from_clean",
                    **({"yield_pct": f"{7.0 + i * 0.1:.2f}"} if i % 2 == 0 else {"clean_price": "99.50"}),
                },
            }
        )
    return items


def test_inv_01_determinism_subprocesses_and_hashseed() -> None:
    """INV-01: Identical input gives identical output_hash across subprocesses and PYTHONHASHSEED."""
    items = _make_sample_items(10)
    code = (
        "import json, sys; "
        "from bondengine.batch import run_batch; "
        "items = json.loads(sys.stdin.read()); "
        "out = run_batch(items, workers=1, chunk_size=4); "
        "print(out.summary['output_hash'])"
    )
    hashes: list[str] = []
    for seed in ("0", "42", "99999"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run(
            [sys.executable, "-c", code],
            input=json.dumps(items),
            text=True,
            capture_output=True,
            env=env,
            check=True,
        )
        hashes.append(proc.stdout.strip())
    assert len(set(hashes)) == 1


def test_inv_02_order_and_partition_independence() -> None:
    """INV-02: Permuting batch permutes results; worker counts & chunk sizes yield identical outputs."""
    items = _make_sample_items(16)
    base = run_batch(items, workers=1, chunk_size=2048)
    chunked = run_batch(items, workers=1, chunk_size=3)
    multi = run_batch(items, workers=2, chunk_size=5)

    assert base.summary["output_hash"] == chunked.summary["output_hash"]
    assert base.summary["output_hash"] == multi.summary["output_hash"]

    rev_items = list(reversed(items))
    rev_out = run_batch(rev_items, workers=1, chunk_size=4)
    base_by_id = {r["instrument_id"]: (r["clean_price"], r["yield_pct"]) for r in base.results}
    rev_by_id = {r["instrument_id"]: (r["clean_price"], r["yield_pct"]) for r in rev_out.results}
    assert base_by_id == rev_by_id


@settings(derandomize=True, max_examples=40, deadline=None)
@given(
    years=st.integers(min_value=2, max_value=12),
    freq=st.sampled_from([1, 2, 4, 12]),
    dc=st.sampled_from(["ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA", "30/360 US", "30E/360"]),
    coupon=st.decimals(min_value=Decimal("0"), max_value=Decimal("12"), places=2),
    yld=st.decimals(min_value=Decimal("-2"), max_value=Decimal("18"), places=2),
    settle_days=st.integers(min_value=0, max_value=300),
)
def test_inv_03_fast_vs_reference_parity(
    years: int,
    freq: int,
    dc: str,
    coupon: Decimal,
    yld: Decimal,
    settle_days: int,
) -> None:
    """INV-03: Fast vs reference clean price within 1e-8 and yield within 1e-10."""
    issue = date(2024, 3, 15)
    maturity = date(2024 + years, 3, 15)
    settle = issue + timedelta(days=settle_days)
    bond = TermSheet.from_dict(
        {
            "instrument_id": "PARITY",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": issue.isoformat(),
            "maturity_date": maturity.isoformat(),
            "coupon_rate": str(coupon),
            "frequency": freq,
            "day_count": dc,
        }
    )
    req_p = ValuationRequest.from_dict(
        {"settlement_date": settle.isoformat(), "mode": "price_from_yield", "yield_pct": str(yld)},
        bond,
    )
    ref_p, fast_p, parity_p = price_bond_both(bond, req_p)
    assert parity_p["within_inv03"]
    assert abs(ref_p.clean_price - fast_p.clean_price) <= Decimal("1e-8")

    req_y = ValuationRequest.from_dict(
        {
            "settlement_date": settle.isoformat(),
            "mode": "yield_from_clean",
            "clean_price": str(ref_p.clean_price),
        },
        bond,
    )
    ref_y, fast_y, parity_y = price_bond_both(bond, req_y)
    assert parity_y["within_inv03"]
    assert ref_y.yield_pct is not None and fast_y.yield_pct is not None
    assert abs(ref_y.yield_pct - fast_y.yield_pct) / Decimal("100") <= Decimal("1e-10")


def test_inv_03_curve_parity() -> None:
    """INV-03: Fast vs reference parity for curve pricing and Z-spread solver."""
    bond = TermSheet.from_dict(
        {
            "instrument_id": "CURVE-PARITY",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2024-03-15",
            "maturity_date": "2031-03-15",
            "coupon_rate": "8.25",
            "frequency": 2,
            "day_count": "30/360 US",
        }
    )
    snap = parse_market_snapshot(
        {
            "as_of": "2026-06-18",
            "curves": {
                "INR": {
                    "compounding": "semi_annual",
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
    req_c = ValuationRequest.from_dict(
        {"settlement_date": "2026-06-18", "mode": "price_from_curve", "z_spread_bps": "65"}, bond
    )
    _, _, parity_c = price_bond_both(bond, req_c, snapshot=snap)
    assert parity_c["within_inv03"]

    req_s = ValuationRequest.from_dict(
        {"settlement_date": "2026-06-18", "mode": "spread_from_price", "clean_price": "102.50"}, bond
    )
    ref_s, fast_s, parity_s = price_bond_both(bond, req_s, snapshot=snap)
    assert parity_s["within_inv03"]
    assert ref_s.z_spread_bps is not None and fast_s.z_spread_bps is not None
    assert abs(ref_s.z_spread_bps - fast_s.z_spread_bps) <= Decimal("1e-6")


def test_inv_14_no_silent_failure_and_row_conservation() -> None:
    """INV-14: Invalid rows and duplicate IDs never abort batch; len(results)+len(errors)==len(inputs)."""
    items = _make_sample_items(4)
    # Inject bad date row, duplicate id row, and unachievable price row
    items.append(
        {
            "bond": {
                "instrument_id": "BAD-1",
                "issue_date": "15/03/2024",
                "maturity_date": "2026-03-15",
            },
            "valuation": {},
        }
    )
    items.append(items[0])  # duplicate instrument_id
    items.append(
        {
            "bond": {
                "instrument_id": "UNSOLVABLE",
                "kind": "fixed",
                "issue_date": "2024-01-01",
                "maturity_date": "2026-01-01",
                "coupon_rate": "5.0",
                "frequency": 2,
                "day_count": "ACT/365F",
            },
            "valuation": {"settlement_date": "2025-01-01", "mode": "yield_from_dirty", "dirty_price": "-10"},
        }
    )
    out = run_batch(items, workers=1, chunk_size=2)
    assert len(out.results) + len(out.errors) == len(items)
    codes = {e["code"] for e in out.errors}
    assert "INVALID_DATE" in codes
    assert "DUPLICATE_ID" in codes
    assert "OUT_OF_RANGE" in codes
    for row in out.results:
        for v in row.values():
            if isinstance(v, str):
                assert "NaN" not in v and "Infinity" not in v


def test_inv_17_cache_transparency(example_bond_payload: dict[str, Any]) -> None:
    """INV-17: Cold, warm, and disabled cache give identical outputs."""
    bond = TermSheet.from_dict(example_bond_payload["bond"])
    req = ValuationRequest.from_dict(example_bond_payload["valuation"], bond)
    cache = ScheduleCache()
    r_cold = price_bond_reference(bond, req, cache=cache)
    r_warm = price_bond_reference(bond, req, cache=cache)
    cache.enabled = False
    r_off = price_bond_reference(bond, req, cache=cache)
    assert r_cold.output_hash == r_warm.output_hash == r_off.output_hash

    f_cold = price_bond_fast(bond, req, cache=ScheduleCache())
    cache2 = ScheduleCache()
    cache2.enabled = False
    f_off = price_bond_fast(bond, req, cache=cache2)
    assert f_cold.output_hash == f_off.output_hash

    items = _make_sample_items(6)
    b_on = run_batch(items, cache_enabled=True)
    b_off = run_batch(items, cache_enabled=False)
    assert b_on.summary["output_hash"] == b_off.summary["output_hash"]
