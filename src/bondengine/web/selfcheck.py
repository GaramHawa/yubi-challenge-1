"""Fast deterministic invariant self-check suite (at most 20s, section 6.1 & 8.6)."""

from __future__ import annotations

import time
from datetime import date
from decimal import Decimal
from typing import Any

from bondengine.batch import run_batch
from bondengine.daycount import DAYCOUNT_REGISTRY
from bondengine.demand import analyze_demand
from bondengine.domain import DemandBid, TermSheet, ValuationRequest
from bondengine.market import curve_discount_factor, parse_market_snapshot
from bondengine.pricing import price_bond_both, price_bond_reference
from bondengine.schedule import ScheduleCache, generate_schedule


def run_selfcheck() -> dict[str, Any]:
    """Run core invariant smoke checks and return structured pass/fail report."""
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    def _record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    # 1. Appendix C & INV-05 par identity
    try:
        par_bond = TermSheet.from_dict(
            {
                "instrument_id": "SC-PAR",
                "kind": "fixed",
                "issue_date": "2024-03-15",
                "maturity_date": "2029-03-15",
                "coupon_rate": "7.50",
                "frequency": 2,
                "day_count": "ACT/ACT ICMA",
                "business_day_convention": "unadjusted",
                "maturity_business_day_convention": "unadjusted",
            }
        )
        res = price_bond_reference(
            par_bond,
            ValuationRequest.from_dict(
                {"settlement_date": "2026-03-15", "mode": "price_from_yield", "yield_pct": "7.50"},
                par_bond,
            ),
        )
        ok = abs(res.clean_price - Decimal("100")) < Decimal("1e-12") and res.accrued_interest == 0
        _record("INV-05/07 Par & Zero Accrued", ok, f"clean={res.clean_price:.6f}, accrued={res.accrued_interest}")
    except Exception as exc:
        _record("INV-05/07 Par & Zero Accrued", False, str(exc))

    # 2. INV-03 & INV-04 Parity + Round trip
    try:
        b = TermSheet.from_dict(
            {
                "instrument_id": "SC-PARITY",
                "kind": "fixed",
                "issue_date": "2024-03-15",
                "maturity_date": "2031-03-15",
                "coupon_rate": "8.25",
                "frequency": 2,
                "day_count": "30/360 US",
                "business_day_convention": "following",
                "maturity_business_day_convention": "preceding",
            }
        )
        req_p = ValuationRequest.from_dict(
            {"settlement_date": "2026-06-18", "mode": "price_from_yield", "yield_pct": "7.90"}, b
        )
        ref_p, _fast_p, parity = price_bond_both(b, req_p)
        req_y = ValuationRequest.from_dict(
            {"settlement_date": "2026-06-18", "mode": "yield_from_clean", "clean_price": str(ref_p.clean_price)}, b
        )
        ref_y = price_bond_reference(b, req_y)
        rt_err = abs((ref_y.yield_pct or Decimal("0")) - Decimal("7.90"))
        ok = bool(parity["within_inv03"]) and rt_err < Decimal("1e-14")
        _record("INV-03/04 Parity & Round-trip", ok, f"clean_diff={parity['clean_abs_diff']}, rt_err={rt_err}")
    except Exception as exc:
        _record("INV-03/04 Parity & Round-trip", False, str(exc))

    # 3. INV-08 Cash-flow conservation & INV-17 Cache transparency
    try:
        amort = TermSheet.from_dict(
            {
                "instrument_id": "SC-AMORT",
                "kind": "amortizing",
                "face_value": "1000",
                "issue_date": "2024-01-01",
                "maturity_date": "2027-01-01",
                "coupon_rate": "8.0",
                "frequency": 2,
                "day_count": "ACT/365F",
                "equal_installments": 4,
            }
        )
        c1 = ScheduleCache()
        t_cold = generate_schedule(amort, cache=c1)
        t_warm = generate_schedule(amort, cache=c1)
        c1.enabled = False
        t_off = generate_schedule(amort, cache=c1)
        ok = t_cold == t_warm == t_off and len(t_cold.rows) == 6
        _record("INV-08/17 Schedule & Cache", ok, f"rows={len(t_cold.rows)}, hash={t_cold.schedule_hash[:12]}")
    except Exception as exc:
        _record("INV-08/17 Schedule & Cache", False, str(exc))

    # 4. INV-10 Day count Appendix C distinction
    try:
        d_us = DAYCOUNT_REGISTRY.get("30/360 US").day_count(date(2023, 2, 28), date(2023, 3, 31))
        d_bb = DAYCOUNT_REGISTRY.get("30/360 Bond Basis").day_count(date(2023, 2, 28), date(2023, 3, 31))
        _record("INV-10 Day-count Feb-end", d_us == 30 and d_bb == 33, f"US={d_us}, BondBasis={d_bb}")
    except Exception as exc:
        _record("INV-10 Day-count Feb-end", False, str(exc))

    # 5. INV-11 Curve properties
    try:
        snap = parse_market_snapshot(
            {
                "as_of": "2026-06-18",
                "curves": {
                    "C": {
                        "interpolation": "loglinear_df",
                        "nodes": [{"tenor_years": "1", "rate": "0.07"}, {"tenor_years": "5", "rate": "0.075"}],
                    }
                },
            }
        )
        df0 = curve_discount_factor(snap.curves["C"], Decimal("0"))
        _record("INV-11 Curve DF(0)=1", df0 == Decimal("1"), f"DF(0)={df0}")
    except Exception as exc:
        _record("INV-11 Curve DF(0)=1", False, str(exc))

    # 6. INV-02 Batch partition independence & INV-14 Row conservation
    try:
        items = [
            {
                "bond": {
                    "instrument_id": f"SC-{i}",
                    "kind": "fixed",
                    "issue_date": "2024-01-01",
                    "maturity_date": "2028-01-01",
                    "coupon_rate": "7.25",
                    "frequency": 2,
                    "day_count": "30/360 US",
                },
                "valuation": {"settlement_date": "2026-06-18", "mode": "price_from_yield", "yield_pct": "7.5"},
            }
            for i in range(6)
        ]
        items.append({"bond": {"instrument_id": "BAD", "issue_date": "bad"}, "valuation": {}})
        b1 = run_batch(items, workers=1, chunk_size=2)
        b2 = run_batch(items, workers=1, chunk_size=5)
        ok = (
            b1.summary["output_hash"] == b2.summary["output_hash"]
            and len(b1.results) + len(b1.errors) == len(items)
        )
        _record("INV-02/14 Batch Partition & Conservation", ok, f"valid={len(b1.results)}, err={len(b1.errors)}")
    except Exception as exc:
        _record("INV-02/14 Batch Partition & Conservation", False, str(exc))

    # 7. INV-15 Demand recovery
    try:
        bids = [
            DemandBid(f"H{i}", "2026", Decimal(str(p)), Decimal(f"{1e6 * (p ** -2.0):.8f}"))
            for i, p in enumerate((96.0, 98.0, 100.0, 102.0))
        ]
        da = analyze_demand(bids, source_kind="history")
        est_e = float(da.constant_elasticity["elasticity"])
        ok = abs(est_e - (-2.0)) < 1e-5
        _record("INV-15 Demand Elasticity Recovery", ok, f"estimated_e={est_e}")
    except Exception as exc:
        _record("INV-15 Demand Elasticity Recovery", False, str(exc))

    passed = all(c["ok"] for c in checks)
    return {
        "passed": passed,
        "duration_s": round(time.perf_counter() - t0, 3),
        "checks": checks,
    }
