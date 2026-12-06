"""Deterministic chunked batch pricing runner with ProcessPoolExecutor (spawn) and audit (BAT-2..7)."""

from __future__ import annotations

import math
import multiprocessing
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np

from bondengine.batch.parser import ValidBatchRow, validate_batch_items
from bondengine.config import (
    DEFAULT_AUDIT_PCT,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_ROUNDING_POLICY,
    ENGINE_VERSION,
    MAX_BATCH_ROWS,
    RoundingPolicy,
)
from bondengine.daycount.base import DAYCOUNT_REGISTRY
from bondengine.domain.enums import PricingMode
from bondengine.domain.results import MarketSnapshot
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.errors import ErrorCode
from bondengine.io.hashing import sha256_canonical
from bondengine.market.snapshot import parse_market_snapshot
from bondengine.pricing.fast import (
    build_fast_table,
    evaluate_curve_vec,
    price_with_risk_vec,
    quoted_to_street_yield_vec,
    solve_yield_vec,
    street_to_quoted_yield_vec,
)
from bondengine.pricing.fast_single import _solve_zspread_single_fast
from bondengine.pricing.reference import price_bond_reference
from bondengine.pricing.spread import price_bond_from_curve_reference, select_curve
from bondengine.schedule.cache import ScheduleCache


@dataclass(frozen=True)
class BatchOutput:
    """Complete batch execution result, errors, summary, and manifest."""

    results: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    summary: dict[str, Any]
    manifest: dict[str, Any]


def _format_fast_row(
    row_index: int,
    bond: TermSheet,
    req: ValuationRequest,
    clean_f: float,
    accrued_f: float,
    dirty_f: float,
    yield_out_f: float,
    z_bps_f: float | None,
    d_mac_f: float,
    d_mod_f: float,
    conv_f: float,
    dv01_f: float,
    y_street_f: float,
    rounding: RoundingPolicy,
    extra_warnings: tuple[str, ...],
) -> dict[str, Any]:
    """Format a single fast-engine batch row deterministically."""
    clean_d = Decimal(repr(clean_f))
    acc_d = Decimal(repr(accrued_f))
    dirty_d = Decimal(repr(dirty_f))
    yld_d = Decimal(repr(yield_out_f))
    z_d = Decimal(repr(z_bps_f)) if z_bps_f is not None else None
    dmac_d = Decimal(repr(d_mac_f))
    dmod_d = Decimal(repr(d_mod_f))
    conv_d = Decimal(repr(conv_f))
    dv01_d = Decimal(repr(dv01_f))
    elas_d = Decimal(repr(-d_mod_f * y_street_f))

    warns = list(extra_warnings)
    if y_street_f < 0.0 and "NEGATIVE_YIELD" not in warns:
        warns.append("NEGATIVE_YIELD")

    clean_s = rounding.quantize_str(clean_d, rounding.price_dp)
    acc_s = rounding.quantize_str(acc_d, rounding.accrued_dp)
    dirty_s = rounding.quantize_str(dirty_d, rounding.price_dp)
    yld_s = rounding.quantize_str(yld_d, rounding.yield_dp)
    z_s = rounding.quantize_str(z_d, rounding.yield_dp) if z_d is not None else ""

    in_hash = sha256_canonical(
        {
            "instrument_id": bond.instrument_id,
            "settlement_date": req.settlement_date.isoformat(),
            "mode": req.mode,
            "yield_pct": req.yield_pct,
            "clean_price": req.clean_price,
            "dirty_price": req.dirty_price,
            "z_spread_bps": req.z_spread_bps,
            "compounding": req.compounding,
        },
        rounding,
    )
    out_hash = sha256_canonical(
        {
            "instrument_id": bond.instrument_id,
            "settlement_date": req.settlement_date.isoformat(),
            "mode": req.mode,
            "clean_price": clean_s,
            "accrued_interest": acc_s,
            "dirty_price": dirty_s,
            "yield_pct": yld_s,
            "z_spread_bps": z_s,
        },
        rounding,
    )

    return {
        "row_index": row_index,
        "instrument_id": bond.instrument_id,
        "settlement_date": req.settlement_date.isoformat(),
        "mode": req.mode,
        "clean_price": clean_s,
        "accrued_interest": acc_s,
        "dirty_price": dirty_s,
        "yield_pct": yld_s,
        "compounding": req.compounding,
        "z_spread_bps": z_s,
        "macaulay_duration": rounding.quantize_str(dmac_d, 6),
        "modified_duration": rounding.quantize_str(dmod_d, 6),
        "convexity": rounding.quantize_str(conv_d, 6),
        "dv01_per_100": rounding.quantize_str(dv01_d, 6),
        "price_yield_elasticity": rounding.quantize_str(elas_d, 6),
        "warnings": ";".join(warns),
        "input_hash": in_hash,
        "output_hash": out_hash,
        "_raw_clean": clean_f,
        "_raw_yield": yield_out_f,
    }


def _process_chunk_worker(
    chunk_payload: tuple[
        list[tuple[int, dict[str, Any], dict[str, Any]]],
        dict[str, Any] | None,
        str | None,
        dict[str, int | str],
        bool,
    ],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Process one fixed-size chunk deterministically inside a worker or main process."""
    chunk_items, snapshot_raw, curve_id, rounding_dict, cache_enabled = chunk_payload
    rounding = RoundingPolicy(
        price_dp=int(rounding_dict["price_dp"]),
        yield_dp=int(rounding_dict["yield_dp"]),
        accrued_dp=int(rounding_dict["accrued_dp"]),
        amount_dp=int(rounding_dict["amount_dp"]),
        rounding=str(rounding_dict["rounding"]),
    )
    cache = ScheduleCache()
    cache.enabled = cache_enabled

    snapshot: MarketSnapshot | None = (
        parse_market_snapshot(snapshot_raw) if snapshot_raw is not None else None
    )

    bonds: list[TermSheet] = []
    reqs: list[ValuationRequest] = []
    row_indices: list[int] = []
    for row_idx, b_dict, v_dict in chunk_items:
        b = TermSheet.from_dict(b_dict)
        r = ValuationRequest.from_dict(v_dict, b)
        bonds.append(b)
        reqs.append(r)
        row_indices.append(row_idx)

    # Group indices by (mode, compounding) so each vectorised call is uniform
    groups: dict[tuple[str, str], list[int]] = {}
    for local_idx, req in enumerate(reqs):
        groups.setdefault((req.mode, req.compounding), []).append(local_idx)

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for (mode, compounding), local_indices in sorted(groups.items()):
        sub_bonds = [bonds[i] for i in local_indices]
        sub_reqs = [reqs[i] for i in local_indices]
        sub_row_indices = [row_indices[i] for i in local_indices]
        table_csr, preps = build_fast_table(sub_bonds, sub_reqs, cache=cache)

        if mode == PricingMode.PRICE_FROM_YIELD.value:
            y_q = np.array([float(r.yield_pct or 0) / 100.0 for r in sub_reqs], dtype=np.float64)
            y_s = quoted_to_street_yield_vec(y_q, compounding, table_csr.street_freq)
            dirty_a, d_mac_a, d_mod_a, conv_a, dv01_a, _, _ = price_with_risk_vec(table_csr, y_s)
            for k in range(len(sub_bonds)):
                if not bool(table_csr.has_cf_mask[k]):
                    results.append(
                        _format_fast_row(
                            sub_row_indices[k],
                            sub_bonds[k],
                            sub_reqs[k],
                            0.0,
                            0.0,
                            0.0,
                            float(sub_reqs[k].yield_pct or 0),
                            None,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            rounding,
                            ("NO_REMAINING_CASHFLOWS",),
                        )
                    )
                    continue
                acc_f = float(table_csr.accrued_per_100[k])
                d_f = float(dirty_a[k])
                results.append(
                    _format_fast_row(
                        sub_row_indices[k],
                        sub_bonds[k],
                        sub_reqs[k],
                        d_f - acc_f,
                        acc_f,
                        d_f,
                        float(sub_reqs[k].yield_pct or 0),
                        None,
                        float(d_mac_a[k]),
                        float(d_mod_a[k]),
                        float(conv_a[k]),
                        float(dv01_a[k]),
                        float(y_s[k]),
                        rounding,
                        (),
                    )
                )

        elif mode in (PricingMode.YIELD_FROM_CLEAN.value, PricingMode.YIELD_FROM_DIRTY.value):
            targets = np.empty(len(sub_bonds), dtype=np.float64)
            for k, r in enumerate(sub_reqs):
                acc_f = float(table_csr.accrued_per_100[k])
                if mode == PricingMode.YIELD_FROM_CLEAN.value:
                    targets[k] = float(r.clean_price or 0) + acc_f
                else:
                    targets[k] = float(r.dirty_price or 0)
            y_s, ok_mask = solve_yield_vec(table_csr, targets)
            y_q = street_to_quoted_yield_vec(np.where(ok_mask, y_s, 0.0), compounding, table_csr.street_freq)
            _, d_mac_a, d_mod_a, conv_a, dv01_a, _, _ = price_with_risk_vec(
                table_csr, np.where(ok_mask, y_s, 0.0)
            )
            for k in range(len(sub_bonds)):
                if not bool(ok_mask[k]):
                    errors.append(
                        {
                            "row_index": sub_row_indices[k],
                            "instrument_id": sub_bonds[k].instrument_id,
                            "code": ErrorCode.OUT_OF_RANGE.value,
                            "field": "clean_price"
                            if mode == PricingMode.YIELD_FROM_CLEAN.value
                            else "dirty_price",
                            "message": "Fast solver failed to converge for target price.",
                            "details": {},
                        }
                    )
                    continue
                acc_f = float(table_csr.accrued_per_100[k])
                d_f = float(targets[k])
                results.append(
                    _format_fast_row(
                        sub_row_indices[k],
                        sub_bonds[k],
                        sub_reqs[k],
                        d_f - acc_f,
                        acc_f,
                        d_f,
                        float(y_q[k]) * 100.0,
                        None,
                        float(d_mac_a[k]),
                        float(d_mod_a[k]),
                        float(conv_a[k]),
                        float(dv01_a[k]),
                        float(y_s[k]),
                        rounding,
                        (),
                    )
                )

        elif mode in (PricingMode.PRICE_FROM_CURVE.value, PricingMode.SPREAD_FROM_PRICE.value):
            if snapshot is None:
                for k in range(len(sub_bonds)):
                    errors.append(
                        {
                            "row_index": sub_row_indices[k],
                            "instrument_id": sub_bonds[k].instrument_id,
                            "code": ErrorCode.INVALID_MARKET_DATA.value,
                            "field": "snapshot",
                            "message": f"Mode '{mode}' requires a MarketSnapshot.",
                            "details": {},
                        }
                    )
                continue
            curve = select_curve(snapshot, curve_id)
            dc_conv = DAYCOUNT_REGISTRY.get(curve.day_count)
            for k in range(len(sub_bonds)):
                prep = preps[k]
                if not prep.view.remaining_rows:
                    results.append(
                        _format_fast_row(
                            sub_row_indices[k],
                            sub_bonds[k],
                            sub_reqs[k],
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            rounding,
                            ("NO_REMAINING_CASHFLOWS", *snapshot.warnings),
                        )
                    )
                    continue
                if sub_reqs[k].settlement_date < curve.as_of:
                    errors.append(
                        {
                            "row_index": sub_row_indices[k],
                            "instrument_id": sub_bonds[k].instrument_id,
                            "code": ErrorCode.INVALID_MARKET_DATA.value,
                            "field": "settlement_date",
                            "message": "Settlement date cannot precede curve as_of date.",
                            "details": {},
                        }
                    )
                    continue

                t_settle = float(dc_conv.year_fraction(curve.as_of, sub_reqs[k].settlement_date))
                df_settle = float(evaluate_curve_vec(curve, np.array([t_settle], dtype=np.float64))[0])
                t_from_settle = np.array(
                    [
                        float(dc_conv.year_fraction(sub_reqs[k].settlement_date, r.pay_date))
                        for r in prep.view.remaining_rows
                    ],
                    dtype=np.float64,
                )
                t_from_asof = np.array(
                    [float(dc_conv.year_fraction(curve.as_of, r.pay_date)) for r in prep.view.remaining_rows],
                    dtype=np.float64,
                )
                base_df = evaluate_curve_vec(curve, t_from_asof) / df_settle
                start, end = int(table_csr.offsets[k]), int(table_csr.offsets[k + 1])
                cfs = table_csr.cf_total[start:end]
                acc_f = float(table_csr.accrued_per_100[k])

                if mode == PricingMode.PRICE_FROM_CURVE.value:
                    z_bps_f = float(sub_reqs[k].z_spread_bps or 0)
                    z_dec_f = z_bps_f / 10000.0
                    d_f = float(np.sum(cfs * base_df * np.exp(-z_dec_f * t_from_settle)))
                    c_f = d_f - acc_f
                else:
                    if sub_reqs[k].clean_price is not None:
                        c_f = float(sub_reqs[k].clean_price)
                        d_f = c_f + acc_f
                    else:
                        d_f = float(sub_reqs[k].dirty_price or 0)
                        c_f = d_f - acc_f
                    z_dec_f = _solve_zspread_single_fast(cfs, base_df, t_from_settle, d_f)
                    z_bps_f = z_dec_f * 10000.0

                # Single-row solve for risk consistency
                sub1_table, _ = build_fast_table([sub_bonds[k]], [sub_reqs[k]], cache=cache)
                y_s1, _ = solve_yield_vec(sub1_table, np.array([d_f], dtype=np.float64))
                y_q1 = street_to_quoted_yield_vec(y_s1, compounding, sub1_table.street_freq)
                _, d_mac1, d_mod1, conv1, dv011, _, _ = price_with_risk_vec(sub1_table, y_s1)
                results.append(
                    _format_fast_row(
                        sub_row_indices[k],
                        sub_bonds[k],
                        sub_reqs[k],
                        c_f,
                        acc_f,
                        d_f,
                        float(y_q1[0]) * 100.0,
                        z_bps_f,
                        float(d_mac1[0]),
                        float(d_mod1[0]),
                        float(conv1[0]),
                        float(dv011[0]),
                        float(y_s1[0]),
                        rounding,
                        snapshot.warnings,
                    )
                )
        else:
            for k in range(len(sub_bonds)):
                errors.append(
                    {
                        "row_index": sub_row_indices[k],
                        "instrument_id": sub_bonds[k].instrument_id,
                        "code": ErrorCode.VALIDATION_ERROR.value,
                        "field": "mode",
                        "message": f"Mode '{mode}' is not supported in batch runner.",
                        "details": {},
                    }
                )

    return results, errors


def _audit_sample(
    valid_by_row: dict[int, ValidBatchRow],
    results: list[dict[str, Any]],
    snapshot: MarketSnapshot | None,
    curve_id: str | None,
    audit_pct: float,
    rounding: RoundingPolicy,
) -> dict[str, Any]:
    """Run reference engine on deterministic audit sample + all warning rows (BAT-2, INV-03)."""
    if not results:
        return {
            "audited_count": 0,
            "max_abs_clean_diff": "0",
            "mean_abs_clean_diff": "0",
            "max_abs_yield_diff": "0",
            "rounding_boundary_mismatches": 0,
            "parity_failures": 0,
        }

    # Always include every row with warnings + deterministic sample
    selected: set[int] = {i for i, r in enumerate(results) if r.get("warnings")}
    n_sample = math.ceil(len(results) * max(0.0, audit_pct) / 100.0) if audit_pct > 0 else 0
    if n_sample > 0:
        rng = np.random.Generator(np.random.PCG64(42))
        perm = rng.permutation(len(results))
        for idx in perm[:n_sample]:
            selected.add(int(idx))

    clean_diffs: list[Decimal] = []
    yield_diffs: list[Decimal] = []
    boundary_mismatches = 0
    parity_failures = 0
    quantum = Decimal(10) ** -rounding.price_dp

    for idx in sorted(selected):
        res_row = results[idx]
        row_idx = int(res_row["row_index"])
        vrow = valid_by_row[row_idx]
        if vrow.request.mode in (PricingMode.PRICE_FROM_CURVE.value, PricingMode.SPREAD_FROM_PRICE.value):
            if snapshot is None:
                continue
            ref = price_bond_from_curve_reference(
                vrow.bond, vrow.request, snapshot, curve_id=curve_id, rounding=rounding
            )
        else:
            ref = price_bond_reference(vrow.bond, vrow.request, rounding=rounding)

        fast_clean = Decimal(repr(float(res_row["_raw_clean"])))
        c_diff = abs(ref.clean_price - fast_clean)
        clean_diffs.append(c_diff)

        fast_yield = Decimal(repr(float(res_row["_raw_yield"])))
        y_diff = abs(ref.yield_pct - fast_yield) if ref.yield_pct is not None else Decimal("0")
        yield_diffs.append(y_diff)

        if c_diff > Decimal("1e-8") or (y_diff / Decimal("100")) > Decimal("1e-10"):
            parity_failures += 1

        ref_rounded = rounding.quantize_str(ref.clean_price, rounding.price_dp)
        if ref_rounded != res_row["clean_price"]:
            # Check if within 1e-8 of a half-way rounding boundary
            scaled = ref.clean_price / quantum
            frac = abs(scaled - round(scaled))
            if abs(frac - Decimal("0.5")) * quantum <= Decimal("1e-8"):
                boundary_mismatches += 1
            else:
                parity_failures += 1

    max_c = max(clean_diffs, default=Decimal("0"))
    mean_c = sum(clean_diffs, Decimal("0")) / Decimal(len(clean_diffs)) if clean_diffs else Decimal("0")
    max_y = max(yield_diffs, default=Decimal("0"))
    return {
        "audited_count": len(clean_diffs),
        "max_abs_clean_diff": format(max_c, ".12f"),
        "mean_abs_clean_diff": format(mean_c, ".12f"),
        "max_abs_yield_diff": format(max_y, ".12f"),
        "rounding_boundary_mismatches": boundary_mismatches,
        "parity_failures": parity_failures,
    }


def run_batch(
    raw_items: list[dict[str, Any]],
    snapshot: MarketSnapshot | None = None,
    snapshot_raw: dict[str, Any] | None = None,
    curve_id: str | None = None,
    workers: int = 1,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    audit_pct: float = DEFAULT_AUDIT_PCT,
    rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY,
    cache_enabled: bool = True,
    max_rows: int = MAX_BATCH_ROWS,
) -> BatchOutput:
    """Execute full deterministic batch pipeline over `raw_items` (BAT-1..7)."""
    t_start = time.perf_counter()
    valid_rows, parse_errors = validate_batch_items(raw_items, max_rows=max_rows)
    valid_by_row = {vr.row_index: vr for vr in valid_rows}

    chunk_payloads: list[
        tuple[
            list[tuple[int, dict[str, Any], dict[str, Any]]],
            dict[str, Any] | None,
            str | None,
            dict[str, int | str],
            bool,
        ]
    ] = []
    rounding_dict = rounding.to_dict()
    for i in range(0, len(valid_rows), chunk_size):
        slice_rows = valid_rows[i : i + chunk_size]
        chunk_items = [(vr.row_index, vr.bond_dict, vr.valuation_dict) for vr in slice_rows]
        chunk_payloads.append((chunk_items, snapshot_raw, curve_id, rounding_dict, cache_enabled))

    all_results: list[dict[str, Any]] = []
    all_errors: list[dict[str, Any]] = list(parse_errors)

    if workers > 1 and len(chunk_payloads) > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
            futures = [(payload[0], pool.submit(_process_chunk_worker, payload)) for payload in chunk_payloads]
            for chunk_items, fut in futures:
                try:
                    c_res, c_err = fut.result()
                    all_results.extend(c_res)
                    all_errors.extend(c_err)
                except Exception as exc:
                    for row_idx, b_dict, _ in chunk_items:
                        all_errors.append(
                            {
                                "row_index": row_idx,
                                "instrument_id": str(b_dict.get("instrument_id", "")),
                                "code": ErrorCode.WORKER_CRASHED.value,
                                "field": "worker",
                                "message": f"Batch worker crashed: {type(exc).__name__}: {exc}",
                                "details": {},
                            }
                        )
    else:
        for payload in chunk_payloads:
            c_res, c_err = _process_chunk_worker(payload)
            all_results.extend(c_res)
            all_errors.extend(c_err)

    all_results.sort(key=lambda r: int(r["row_index"]))
    all_errors.sort(key=lambda e: int(e["row_index"]))

    parity_stats = _audit_sample(
        valid_by_row=valid_by_row,
        results=all_results,
        snapshot=snapshot,
        curve_id=curve_id,
        audit_pct=audit_pct,
        rounding=rounding,
    )

    # Strip internal raw float audit fields before final hashing & serialization
    clean_results: list[dict[str, Any]] = []
    for r in all_results:
        cleaned = {k: v for k, v in r.items() if not k.startswith("_")}
        clean_results.append(cleaned)

    wall_time = max(time.perf_counter() - t_start, 1e-9)
    total_count = len(raw_items)
    bps = len(clean_results) / wall_time

    batch_input_hash = sha256_canonical(raw_items, rounding)
    batch_output_hash = sha256_canonical({"results": clean_results, "errors": all_errors}, rounding)

    summary = {
        "count": total_count,
        "valid_count": len(clean_results),
        "error_count": len(all_errors),
        "wall_time_s": round(wall_time, 6),
        "bonds_per_second": round(bps, 2),
        "parity": parity_stats,
        "input_hash": batch_input_hash,
        "output_hash": batch_output_hash,
    }
    manifest = {
        "input_hash": batch_input_hash,
        "output_hash": batch_output_hash,
        "snapshot_id": snapshot.snapshot_id if snapshot is not None else None,
        "engine": "fast",
        "engine_version": ENGINE_VERSION,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "workers": workers,
        "chunk_size": chunk_size,
        "audit_pct": audit_pct,
        "wall_time_s": round(wall_time, 6),
    }
    return BatchOutput(
        results=clean_results,
        errors=all_errors,
        summary=summary,
        manifest=manifest,
    )
