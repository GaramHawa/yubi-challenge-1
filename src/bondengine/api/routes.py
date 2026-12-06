"""HTTP JSON API routes under /api/v1 (section 6.2)."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from bondengine.batch import parse_batch_csv_bytes, parse_batch_json_bytes, run_batch
from bondengine.calendars import BDC_REGISTRY, CALENDAR_REGISTRY
from bondengine.config import DEFAULT_ROUNDING_POLICY, ENGINE_VERSION, MAX_BODY_BYTES
from bondengine.daycount import DAYCOUNT_REGISTRY
from bondengine.demand import analyze_demand, parse_demand_rows
from bondengine.domain import (
    COMPOUNDING_REGISTRY,
    FREQUENCY_REGISTRY,
    INSTRUMENT_KIND_REGISTRY,
    MarketSnapshot,
    PricingMode,
    TermSheet,
    ValuationRequest,
    parse_decimal,
    parse_int,
    parse_iso_date,
    parse_json_strict,
)
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.io import pricing_result_to_dict, validate_input_path
from bondengine.market import INTERPOLATOR_REGISTRY, MarketSnapshotStore, parse_market_snapshot
from bondengine.pricing import (
    price_bond_both,
    price_bond_fast,
    price_bond_reference,
    price_floater_reference,
    price_yield_to_option,
)
from bondengine.pricing.spread import price_bond_from_curve_reference
from bondengine.schedule import generate_schedule

router = APIRouter(prefix="/api/v1")


def _snapshot_to_dict(snap: MarketSnapshot) -> dict[str, Any]:
    """Serialize MarketSnapshot to JSON-safe dictionary with decimal strings."""
    return {
        "snapshot_id": snap.snapshot_id,
        "as_of": snap.as_of.isoformat(),
        "label": snap.label,
        "warnings": list(snap.warnings),
        "curves": {
            cid: {
                "curve_id": c.curve_id,
                "as_of": c.as_of.isoformat(),
                "compounding": c.compounding,
                "day_count": c.day_count,
                "interpolation": c.interpolation,
                "nodes": [
                    {
                        "tenor_years": format(n.tenor_years.normalize(), "f"),
                        "rate": format(n.rate.normalize(), "f"),
                        "node_date": n.node_date.isoformat() if n.node_date else None,
                    }
                    for n in c.nodes
                ],
            }
            for cid, c in sorted(snap.curves.items())
        },
        "quotes": [
            {
                "instrument_id": q.instrument_id,
                "bid": str(q.bid) if q.bid is not None else None,
                "ask": str(q.ask) if q.ask is not None else None,
                "last": str(q.last) if q.last is not None else None,
                "quote_type": q.quote_type,
                "timestamp": q.timestamp.isoformat() if q.timestamp else None,
                "source": q.source,
            }
            for q in snap.quotes
        ],
    }


async def _read_strict_json_body(request: Request) -> dict[str, Any]:
    """Read request body with 50 MB guard and strict Decimal JSON parsing."""
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:
        raise BondEngineError(
            code=ErrorCode.FILE_TOO_LARGE,
            field="body",
            message=f"Request body exceeds maximum {MAX_BODY_BYTES} bytes.",
        )
    parsed = parse_json_strict(raw)
    if not isinstance(parsed, dict):
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="body",
            message="JSON request body must be an object.",
        )
    return parsed


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "engine_version": ENGINE_VERSION}


@router.get("/version")
async def version() -> dict[str, str]:
    """Return engine, Python, NumPy, and platform build versions."""
    return {
        "engine_version": ENGINE_VERSION,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
    }


@router.get("/conventions")
async def list_conventions() -> dict[str, Any]:
    """Return all registered conventions directly from live registries (DOM-5)."""
    return {
        "day_counts": [
            {"key": e.key, "description": e.description} for e in DAYCOUNT_REGISTRY.entries()
        ],
        "business_day_conventions": [
            {"key": e.key, "description": e.description} for e in BDC_REGISTRY.entries()
        ],
        "calendars": [
            {"key": e.key, "description": e.description} for e in CALENDAR_REGISTRY.entries()
        ],
        "frequencies": [
            {"key": e.key, "value": e.item, "description": e.description}
            for e in FREQUENCY_REGISTRY.entries()
        ],
        "instrument_kinds": [
            {"key": e.key, "description": e.description}
            for e in INSTRUMENT_KIND_REGISTRY.entries()
        ],
        "compounding": [
            {"key": e.key, "description": e.description}
            for e in COMPOUNDING_REGISTRY.entries()
        ],
        "interpolators": [
            {"key": e.key, "description": e.description}
            for e in INTERPOLATOR_REGISTRY.entries()
        ],
        "pricing_modes": [m.value for m in PricingMode],
    }


@router.post("/market-data")
async def store_market_data(request: Request) -> dict[str, Any]:
    """Parse, validate, content-address, and store a MarketSnapshot."""
    body = await _read_strict_json_body(request)
    snap = parse_market_snapshot(body)
    store: MarketSnapshotStore = request.app.state.market_store
    store.put(snap, activate=True)
    return _snapshot_to_dict(snap)


@router.get("/market-data/{snapshot_id}")
async def fetch_market_data(snapshot_id: str, request: Request) -> dict[str, Any]:
    """Fetch a previously stored MarketSnapshot by its content-addressed SHA-256 ID."""
    store: MarketSnapshotStore = request.app.state.market_store
    snap = store.get(snapshot_id)
    if snap is None:
        raise BondEngineError(
            code=ErrorCode.INVALID_MARKET_DATA,
            field="snapshot_id",
            message=f"Market snapshot '{snapshot_id}' not found.",
        )
    return _snapshot_to_dict(snap)


@router.post("/schedule")
async def schedule_only(request: Request) -> dict[str, Any]:
    """Generate validated cash-flow schedule for a TermSheet."""
    body = await _read_strict_json_body(request)
    bond_data = body.get("bond", body)
    bond = TermSheet.from_dict(bond_data)
    table = generate_schedule(bond)
    rounding = DEFAULT_ROUNDING_POLICY
    return {
        "instrument_id": table.instrument_id,
        "schedule_hash": table.schedule_hash,
        "cashflows": [
            {
                "period_start": r.period_start.isoformat(),
                "period_end": r.period_end.isoformat(),
                "pay_date": r.pay_date.isoformat(),
                "days": r.days,
                "day_count_fraction": f"{r.day_count_fraction.numerator}/{r.day_count_fraction.denominator}",
                "outstanding_principal": rounding.quantize_str(
                    r.outstanding_principal, rounding.amount_dp
                ),
                "coupon_rate": rounding.quantize_str(r.coupon_rate, 6),
                "coupon_amount": rounding.quantize_str(r.coupon_amount, rounding.amount_dp),
                "principal_amount": rounding.quantize_str(r.principal_amount, rounding.amount_dp),
                "total_amount": rounding.quantize_str(r.total_amount, rounding.amount_dp),
            }
            for r in table.rows
        ],
    }


@router.post("/price")
async def price_single(request: Request) -> dict[str, Any]:
    """Price a single bond using reference, fast, or both engines."""
    body = await _read_strict_json_body(request)
    if "bond" not in body or "valuation" not in body:
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="body",
            message="Request must contain 'bond' and 'valuation' objects.",
        )
    bond = TermSheet.from_dict(body["bond"])
    val_dict = dict(body["valuation"])
    if "explain" in body:
        val_dict["explain"] = body["explain"]
    req = ValuationRequest.from_dict(val_dict, bond)

    store: MarketSnapshotStore = request.app.state.market_store
    snapshot: MarketSnapshot | None = None
    if body.get("market") is not None:
        snapshot = parse_market_snapshot(body["market"])
    elif req.snapshot_id is not None:
        snapshot = store.get(req.snapshot_id)
        if snapshot is None:
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field="snapshot_id",
                message=f"Market snapshot '{req.snapshot_id}' not found.",
            )
    elif req.mode in (
        PricingMode.PRICE_FROM_CURVE.value,
        PricingMode.SPREAD_FROM_PRICE.value,
        PricingMode.DISCOUNT_MARGIN.value,
    ) or bond.kind == "floating":
        snapshot = store.get_active()
        if snapshot is None:
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field="market",
                message="Curve/floater pricing mode requires 'market' or a stored snapshot.",
            )

    engine = str(body.get("engine", "reference"))
    curve_id = body.get("curve_id")
    if engine == "reference":
        if bond.kind == "floating" or req.mode == PricingMode.DISCOUNT_MARGIN.value:
            assert snapshot is not None
            res = price_floater_reference(bond, req, snapshot, curve_id=curve_id)
        elif req.mode in (
            PricingMode.YIELD_TO_CALL.value,
            PricingMode.YIELD_TO_PUT.value,
            PricingMode.YIELD_TO_WORST.value,
        ):
            res = price_yield_to_option(bond, req)
        elif req.mode in (PricingMode.PRICE_FROM_CURVE.value, PricingMode.SPREAD_FROM_PRICE.value):
            assert snapshot is not None
            res = price_bond_from_curve_reference(bond, req, snapshot, curve_id=curve_id)
        else:
            res = price_bond_reference(bond, req)
        return pricing_result_to_dict(res)
    if engine == "fast":
        res = price_bond_fast(bond, req, snapshot=snapshot, curve_id=curve_id)
        return pricing_result_to_dict(res)
    if engine == "both":
        ref, fast, parity = price_bond_both(bond, req, snapshot=snapshot, curve_id=curve_id)
        return {
            "reference": pricing_result_to_dict(ref),
            "fast": pricing_result_to_dict(fast),
            "parity": parity,
        }
    raise BondEngineError(
        code=ErrorCode.VALIDATION_ERROR,
        field="engine",
        message="engine must be 'reference', 'fast', or 'both'.",
    )


@router.post("/batch")
async def price_batch(request: Request) -> dict[str, Any]:
    """Run batch pricing from JSON body or multipart file upload without blocking event loop."""
    content_type = request.headers.get("content-type", "")
    store: MarketSnapshotStore = request.app.state.market_store
    snapshot = store.get_active()
    snapshot_raw: dict[str, Any] | None = None
    workers = 1
    audit_pct = 1.0
    curve_id: str | None = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="file",
                message="Multipart upload requires a 'file' field (.json or .csv).",
            )
        filename = upload.filename or ""
        validate_input_path(filename)
        raw_bytes = await upload.read()
        if len(raw_bytes) > MAX_BODY_BYTES:
            raise BondEngineError(
                code=ErrorCode.FILE_TOO_LARGE,
                field="file",
                message=f"Uploaded file exceeds {MAX_BODY_BYTES} bytes.",
            )
        raw_items = (
            parse_batch_csv_bytes(raw_bytes)
            if Path(filename).suffix.lower() == ".csv"
            else parse_batch_json_bytes(raw_bytes)
        )
        if form.get("workers") not in (None, ""):
            workers = max(1, parse_int(form.get("workers"), "workers"))
        if form.get("audit_pct") not in (None, ""):
            audit_pct = float(parse_decimal(form.get("audit_pct"), "audit_pct"))
        if form.get("snapshot_id") not in (None, ""):
            sid = str(form.get("snapshot_id"))
            snapshot = store.get(sid)
    else:
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            raise BondEngineError(
                code=ErrorCode.FILE_TOO_LARGE,
                field="body",
                message=f"Request body exceeds {MAX_BODY_BYTES} bytes.",
            )
        parsed = parse_json_strict(raw)
        if isinstance(parsed, dict):
            workers = max(1, parse_int(parsed.get("workers", 1), "workers"))
            audit_pct = float(parse_decimal(parsed.get("audit_pct", "1"), "audit_pct"))
            curve_id = parsed.get("curve_id")
            if parsed.get("market") is not None:
                snapshot_raw = parsed["market"]
                snapshot = parse_market_snapshot(snapshot_raw)
            elif parsed.get("snapshot_id") is not None:
                snapshot = store.get(str(parsed["snapshot_id"]))
            raw_items = parse_batch_json_bytes(raw)
        else:
            raw_items = parse_batch_json_bytes(raw)

    if snapshot is not None and snapshot_raw is None:
        snapshot_raw = {
            "as_of": snapshot.as_of.isoformat(),
            "label": snapshot.label,
            "curves": {
                cid: {
                    "compounding": c.compounding,
                    "day_count": c.day_count,
                    "interpolation": c.interpolation,
                    "nodes": [
                        {"tenor_years": str(n.tenor_years), "rate": str(n.rate)} for n in c.nodes
                    ],
                }
                for cid, c in snapshot.curves.items()
            },
        }

    out = await run_in_threadpool(
        run_batch,
        raw_items,
        snapshot=snapshot,
        snapshot_raw=snapshot_raw,
        curve_id=curve_id,
        workers=workers,
        audit_pct=audit_pct,
    )
    return {
        "results": out.results,
        "errors": out.errors,
        "summary": out.summary,
        "manifest": out.manifest,
    }


@router.post("/demand/analyze")
async def demand_analyze(request: Request) -> dict[str, Any]:
    """Analyze demand elasticity, clearing price, allotment, and what-if."""
    body = await _read_strict_json_body(request)
    raw_rows = body.get("bids") or body.get("history") or body.get("rows")
    if not isinstance(raw_rows, list):
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="bids",
            message="Provide a non-empty 'bids' or 'history' list.",
        )

    bond = TermSheet.from_dict(body["bond"]) if body.get("bond") is not None else None
    settle = (
        parse_iso_date(body["settlement_date"], "settlement_date")
        if body.get("settlement_date")
        else None
    )
    compounding = str(body.get("compounding", "street"))
    bids, source_kind = parse_demand_rows(
        raw_rows, bond=bond, settlement_date=settle, compounding=compounding
    )

    issue_size = (
        float(parse_decimal(body["issue_size"], "issue_size"))
        if body.get("issue_size") not in (None, "")
        else None
    )
    lot_size = (
        float(parse_decimal(body["lot_size"], "lot_size"))
        if body.get("lot_size") not in (None, "")
        else 1.0
    )
    what_if_price = (
        float(parse_decimal(body["what_if_price"], "what_if_price"))
        if body.get("what_if_price") not in (None, "")
        else None
    )
    what_if_yield_pct = (
        float(parse_decimal(body["what_if_yield_pct"], "what_if_yield_pct"))
        if body.get("what_if_yield_pct") not in (None, "")
        else None
    )

    res = analyze_demand(
        bids=bids,
        source_kind=source_kind,
        bond=bond,
        settlement_date=settle,
        compounding=compounding,
        issue_size=issue_size,
        lot_size=lot_size,
        what_if_price=what_if_price,
        what_if_yield_pct=what_if_yield_pct,
    )
    return {
        "summary": res.summary,
        "demand_curve": list(res.demand_curve),
        "arc_elasticities": list(res.arc_elasticities),
        "constant_elasticity": res.constant_elasticity,
        "linear_demand": res.linear_demand,
        "clearing": res.clearing,
        "allotments": list(res.allotments),
        "what_if": res.what_if,
        "warnings": list(res.warnings),
        "input_hash": res.input_hash,
        "output_hash": res.output_hash,
    }
