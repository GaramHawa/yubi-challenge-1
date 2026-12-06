"""Batch row formatting and reference parity audit sampling (BAT-2, INV-03)."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import numpy as np

from bondengine.batch.parser import ValidBatchRow
from bondengine.config import RoundingPolicy
from bondengine.domain.enums import PricingMode
from bondengine.domain.results import MarketSnapshot
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.io.hashing import sha256_canonical
from bondengine.pricing.reference import price_bond_reference
from bondengine.pricing.spread import price_bond_from_curve_reference


def format_fast_row(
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


def audit_sample(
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
        if vrow.request.mode in (
            PricingMode.PRICE_FROM_CURVE.value,
            PricingMode.SPREAD_FROM_PRICE.value,
        ):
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
            scaled = ref.clean_price / quantum
            frac = abs(scaled - round(scaled))
            if abs(frac - Decimal("0.5")) * quantum <= Decimal("1e-8"):
                boundary_mismatches += 1
            else:
                parity_failures += 1

    max_c = max(clean_diffs, default=Decimal("0"))
    mean_c = (
        sum(clean_diffs, Decimal("0")) / Decimal(len(clean_diffs)) if clean_diffs else Decimal("0")
    )
    max_y = max(yield_diffs, default=Decimal("0"))
    return {
        "audited_count": len(clean_diffs),
        "max_abs_clean_diff": format(max_c, ".12f"),
        "mean_abs_clean_diff": format(mean_c, ".12f"),
        "max_abs_yield_diff": format(max_y, ".12f"),
        "rounding_boundary_mismatches": boundary_mismatches,
        "parity_failures": parity_failures,
    }
