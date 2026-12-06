"""Canonical JSON/CSV serialization and batch output writers (BAT-6, IO-1)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from bondengine.config import DEFAULT_ROUNDING_POLICY, RoundingPolicy
from bondengine.domain.results import PricingResult


def pricing_result_to_dict(
    res: PricingResult,
    rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY,
    include_cashflows: bool = True,
) -> dict[str, Any]:
    """Serialize a PricingResult to JSON-safe dict with policy-rounded string decimals."""
    payload: dict[str, Any] = {
        "instrument_id": res.instrument_id,
        "settlement_date": res.settlement_date.isoformat(),
        "mode": res.mode,
        "clean_price": rounding.quantize_str(res.clean_price, rounding.price_dp),
        "accrued_interest": rounding.quantize_str(res.accrued_interest, rounding.accrued_dp),
        "dirty_price": rounding.quantize_str(res.dirty_price, rounding.price_dp),
        "yield_pct": (
            rounding.quantize_str(res.yield_pct, rounding.yield_dp)
            if res.yield_pct is not None
            else None
        ),
        "compounding": res.compounding,
        "z_spread_bps": (
            rounding.quantize_str(res.z_spread_bps, rounding.yield_dp)
            if res.z_spread_bps is not None
            else None
        ),
        "risk": (
            {
                "macaulay_duration": rounding.quantize_str(res.risk.macaulay_duration, 6),
                "modified_duration": rounding.quantize_str(res.risk.modified_duration, 6),
                "convexity": rounding.quantize_str(res.risk.convexity, 6),
                "dv01_per_100": rounding.quantize_str(res.risk.dv01_per_100, 6),
                "dv01_per_notional": rounding.quantize_str(res.risk.dv01_per_notional, 6),
                "price_yield_elasticity": rounding.quantize_str(res.risk.price_yield_elasticity, 6),
                "scenarios": [
                    {
                        "shift_bps": s.shift_bps,
                        "shifted_yield_pct": rounding.quantize_str(s.shifted_yield_pct, rounding.yield_dp),
                        "dirty_price": rounding.quantize_str(s.dirty_price, rounding.price_dp),
                        "clean_price": rounding.quantize_str(s.clean_price, rounding.price_dp),
                        "actual_change": rounding.quantize_str(s.actual_change, rounding.price_dp),
                        "approx_change": rounding.quantize_str(s.approx_change, rounding.price_dp),
                        "approx_error": rounding.quantize_str(s.approx_error, rounding.price_dp),
                    }
                    for s in res.risk.scenarios
                ],
                "effective_duration": (
                    rounding.quantize_str(res.risk.effective_duration, 6)
                    if res.risk.effective_duration is not None
                    else None
                ),
                "effective_convexity": (
                    rounding.quantize_str(res.risk.effective_convexity, 6)
                    if res.risk.effective_convexity is not None
                    else None
                ),
            }
            if res.risk is not None
            else None
        ),
        "warnings": list(res.warnings),
        "input_hash": res.input_hash,
        "output_hash": res.output_hash,
        "engine": res.engine,
        "engine_version": res.engine_version,
        "rounding_policy": res.rounding_policy,
    }
    if res.exercise_date is not None:
        payload["exercise_date"] = res.exercise_date.isoformat()
        payload["exercise_type"] = res.exercise_type
    if res.explain_steps:
        payload["explain"] = list(res.explain_steps)
    if include_cashflows:
        payload["cashflows"] = [
            {
                "period_start": r.period_start.isoformat(),
                "period_end": r.period_end.isoformat(),
                "pay_date": r.pay_date.isoformat(),
                "days": r.days,
                "day_count_fraction": f"{r.day_count_fraction.numerator}/{r.day_count_fraction.denominator}",
                "outstanding_principal": rounding.quantize_str(r.outstanding_principal, rounding.amount_dp),
                "coupon_rate": rounding.quantize_str(r.coupon_rate, 6),
                "coupon_amount": rounding.quantize_str(r.coupon_amount, rounding.amount_dp),
                "principal_amount": rounding.quantize_str(r.principal_amount, rounding.amount_dp),
                "total_amount": rounding.quantize_str(r.total_amount, rounding.amount_dp),
                "t_periods": (
                    rounding.quantize_str(r.t_periods, 8) if r.t_periods is not None else None
                ),
                "t_years": rounding.quantize_str(r.t_years, 8) if r.t_years is not None else None,
                "discount_factor": (
                    rounding.quantize_str(r.discount_factor, 10)
                    if r.discount_factor is not None
                    else None
                ),
                "present_value": (
                    rounding.quantize_str(r.present_value, rounding.amount_dp)
                    if r.present_value is not None
                    else None
                ),
            }
            for r in res.cashflows.rows
        ]
    return payload


BATCH_CSV_COLUMNS: tuple[str, ...] = (
    "row_index",
    "instrument_id",
    "settlement_date",
    "mode",
    "clean_price",
    "accrued_interest",
    "dirty_price",
    "yield_pct",
    "compounding",
    "z_spread_bps",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01_per_100",
    "price_yield_elasticity",
    "warnings",
    "input_hash",
    "output_hash",
)


def write_batch_outputs(
    out_dir: Path,
    results: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    summary: dict[str, Any],
    manifest: dict[str, Any],
    cashflows_rows: list[dict[str, Any]] | None = None,
) -> None:
    """Write standard batch artifact files under `out_dir` (BAT-6)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "prices.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(BATCH_CSV_COLUMNS))
        writer.writeheader()
        for row in results:
            writer.writerow({col: row.get(col, "") for col in BATCH_CSV_COLUMNS})

    (out_dir / "prices.json").write_text(
        json.dumps(results, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "errors.json").write_text(
        json.dumps(errors, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    if cashflows_rows is not None:
        cf_cols = [
            "instrument_id",
            "period_start",
            "period_end",
            "pay_date",
            "days",
            "day_count_fraction",
            "outstanding_principal",
            "coupon_rate",
            "coupon_amount",
            "principal_amount",
            "total_amount",
        ]
        with (out_dir / "cashflows.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cf_cols)
            writer.writeheader()
            for row in cashflows_rows:
                writer.writerow({col: row.get(col, "") for col in cf_cols})
