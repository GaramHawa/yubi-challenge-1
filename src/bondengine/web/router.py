"""Server-rendered Jinja2 HTML routes for Price and Batch pages (works with JS disabled)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import jinja2
from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.datastructures import UploadFile

from bondengine.batch import parse_batch_csv_bytes, parse_batch_json_bytes, run_batch
from bondengine.calendars import BDC_REGISTRY, CALENDAR_REGISTRY
from bondengine.config import ENGINE_VERSION, MAX_BODY_BYTES
from bondengine.daycount import DAYCOUNT_REGISTRY
from bondengine.domain import (
    COMPOUNDING_REGISTRY,
    FREQUENCY_REGISTRY,
    INSTRUMENT_KIND_REGISTRY,
    PricingMode,
    TermSheet,
    ValuationRequest,
    parse_decimal,
    parse_int,
    parse_json_strict,
)
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.io import BATCH_CSV_COLUMNS, pricing_result_to_dict, validate_input_path
from bondengine.market import MarketSnapshotStore
from bondengine.pricing import price_bond_fast, price_bond_reference
from bondengine.pricing.spread import price_bond_from_curve_reference

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample"

_jinja_env = jinja2.Environment(
    loader=jinja2.FileSystemLoader(str(_TEMPLATES_DIR)),
    autoescape=True,
)
templates = Jinja2Templates(env=_jinja_env)
web_router = APIRouter()

EXAMPLE_FORM: dict[str, Any] = {
    "instrument_id": "EXAMPLE-NCD-2031",
    "kind": "fixed",
    "currency": "INR",
    "face_value": "100",
    "issue_date": "2024-03-15",
    "maturity_date": "2031-03-15",
    "first_coupon_date": "",
    "penultimate_coupon_date": "",
    "coupon_rate": "8.25",
    "frequency": "2",
    "day_count": "30/360 US",
    "business_day_convention": "following",
    "maturity_business_day_convention": "preceding",
    "calendar": "sample-weekends-only",
    "end_of_month": False,
    "redemption_pct": "100",
    "coupon_schedule": "",
    "equal_installments": "",
    "amortization": "",
    "settlement_date": "2026-06-18",
    "trade_date": "",
    "settlement_lag_days": "1",
    "mode": "price_from_yield",
    "yield_pct": "7.90",
    "clean_price": "",
    "dirty_price": "",
    "z_spread_bps": "",
    "compounding": "semi_annual",
    "engine": "reference",
    "final_period_simple_interest": True,
}

BLANK_FORM: dict[str, Any] = {
    **EXAMPLE_FORM,
    "instrument_id": "",
    "face_value": "100",
    "issue_date": "",
    "maturity_date": "",
    "coupon_rate": "",
    "settlement_date": "",
    "yield_pct": "",
}


def conventions_ctx() -> dict[str, Any]:
    """Return registry entries for dynamic UI dropdowns (DOM-5)."""
    return {
        "day_counts": DAYCOUNT_REGISTRY.entries(),
        "business_day_conventions": BDC_REGISTRY.entries(),
        "calendars": CALENDAR_REGISTRY.entries(),
        "frequencies": FREQUENCY_REGISTRY.entries(),
        "instrument_kinds": INSTRUMENT_KIND_REGISTRY.entries(),
        "compounding": COMPOUNDING_REGISTRY.entries(),
    }


def base_ctx(
    request: Request, active_nav: str, errors: list[dict[str, str]] | None = None
) -> dict[str, Any]:
    """Build shared Jinja2 template context for header, navigation, errors, and footer."""
    store: MarketSnapshotStore = request.app.state.market_store
    snap = store.get_active()
    return {
        "request": request,
        "active_nav": active_nav,
        "engine_version": ENGINE_VERSION,
        "active_snapshot_id": snap.snapshot_id if snap else None,
        "active_snapshot_as_of": snap.as_of.isoformat() if snap else None,
        "errors": errors or [],
        "field_errors": {e["field"]: e["message"] for e in (errors or [])},
    }


def _format_price_result_ui(res: Any) -> dict[str, Any]:
    """Format PricingResult with UI display precision (4 dp prices/yields, thousands separators)."""
    raw = pricing_result_to_dict(res)
    risk = raw.get("risk") or {}

    def fmt4(v: Any) -> str:
        if v is None or v == "":
            return "n/a"
        return f"{float(v):,.4f}"

    cf_ui = [
        {
            **r,
            "outstanding_principal": f"{float(r['outstanding_principal']):,.2f}",
            "coupon_rate": f"{float(r['coupon_rate']):.4f}",
            "coupon_amount": f"{float(r['coupon_amount']):,.4f}",
            "principal_amount": f"{float(r['principal_amount']):,.4f}",
            "total_amount": f"{float(r['total_amount']):,.4f}",
            "discount_factor": f"{float(r['discount_factor']):.6f}" if r["discount_factor"] else "n/a",
            "present_value": f"{float(r['present_value']):,.4f}" if r["present_value"] else "n/a",
        }
        for r in raw.get("cashflows", [])
    ]
    scen_ui = [
        {
            "shift_bps": s["shift_bps"],
            "shifted_yield_pct": fmt4(s["shifted_yield_pct"]),
            "dirty_price": fmt4(s["dirty_price"]),
            "clean_price": fmt4(s["clean_price"]),
            "actual_change": fmt4(s["actual_change"]),
            "approx_change": fmt4(s["approx_change"]),
            "approx_error": f"{float(s['approx_error']):.6f}",
        }
        for s in risk.get("scenarios", [])
    ]
    return {
        "clean_price": fmt4(raw["clean_price"]),
        "accrued_interest": fmt4(raw["accrued_interest"]),
        "dirty_price": fmt4(raw["dirty_price"]),
        "yield_pct": fmt4(raw["yield_pct"]),
        "compounding": raw["compounding"],
        "z_spread_bps": fmt4(raw["z_spread_bps"]) if raw.get("z_spread_bps") else None,
        "macaulay_duration": fmt4(risk.get("macaulay_duration")),
        "modified_duration": fmt4(risk.get("modified_duration")),
        "convexity": fmt4(risk.get("convexity")),
        "dv01_per_100": fmt4(risk.get("dv01_per_100")),
        "dv01_per_notional": fmt4(risk.get("dv01_per_notional")),
        "price_yield_elasticity": fmt4(risk.get("price_yield_elasticity")),
        "scenarios": scen_ui,
        "cashflows": cf_ui,
        "explain_steps": raw.get("explain", []),
        "warnings": raw.get("warnings", []),
        "input_hash": raw["input_hash"],
        "output_hash": raw["output_hash"],
        "engine": raw["engine"],
    }


@web_router.get("/", response_class=HTMLResponse)
async def ui_price_get(request: Request, example: int = 0, reset: int = 0) -> HTMLResponse:
    """Render the main Price page."""
    form = dict(BLANK_FORM) if reset else dict(EXAMPLE_FORM)
    ctx = {
        **base_ctx(request, "price"),
        "form": form,
        "conventions": conventions_ctx(),
        "result": None,
    }
    return templates.TemplateResponse(request, "price.html", ctx)


@web_router.post("/", response_class=HTMLResponse)
async def ui_price_post(request: Request) -> HTMLResponse:
    """Handle Price form POST (works with JavaScript disabled)."""
    form_raw = await request.form()
    form: dict[str, Any] = {k: str(form_raw.get(k, "")) for k in EXAMPLE_FORM}
    form["end_of_month"] = form_raw.get("end_of_month") == "true"
    form["final_period_simple_interest"] = form_raw.get("final_period_simple_interest") == "true"
    if not form["engine"]:
        form["engine"] = "reference"

    errors: list[dict[str, str]] = []
    result_ui: dict[str, Any] | None = None
    try:
        bond_payload: dict[str, Any] = {
            "instrument_id": form["instrument_id"],
            "kind": form["kind"],
            "currency": form["currency"],
            "face_value": form["face_value"] or "100",
            "issue_date": form["issue_date"],
            "maturity_date": form["maturity_date"],
            "coupon_rate": form["coupon_rate"] or "0",
            "frequency": int(form["frequency"]) if form["frequency"] else 2,
            "day_count": form["day_count"],
            "business_day_convention": form["business_day_convention"],
            "maturity_business_day_convention": form["maturity_business_day_convention"],
            "calendar": form["calendar"],
            "end_of_month": form["end_of_month"],
            "redemption_pct": form["redemption_pct"] or "100",
            "settlement_lag_days": int(form["settlement_lag_days"]) if form["settlement_lag_days"] else 1,
        }
        if form["first_coupon_date"].strip():
            bond_payload["first_coupon_date"] = form["first_coupon_date"].strip()
        if form["penultimate_coupon_date"].strip():
            bond_payload["penultimate_coupon_date"] = form["penultimate_coupon_date"].strip()
        if form["coupon_schedule"].strip():
            bond_payload["coupon_schedule"] = parse_json_strict(form["coupon_schedule"])
        if form["equal_installments"].strip():
            bond_payload["equal_installments"] = int(form["equal_installments"].strip())
        if form["amortization"].strip():
            bond_payload["amortization"] = parse_json_strict(form["amortization"])

        bond = TermSheet.from_dict(bond_payload)
        val_payload: dict[str, Any] = {
            "mode": form["mode"],
            "compounding": form["compounding"],
            "final_period_simple_interest": form["final_period_simple_interest"],
            "explain": True,
        }
        for key in ("settlement_date", "trade_date", "yield_pct", "clean_price", "dirty_price", "z_spread_bps"):
            if form[key].strip():
                val_payload[key] = form[key].strip()

        req = ValuationRequest.from_dict(val_payload, bond)
        store: MarketSnapshotStore = request.app.state.market_store
        snap = store.get_active()
        if req.mode in (PricingMode.PRICE_FROM_CURVE.value, PricingMode.SPREAD_FROM_PRICE.value):
            if snap is None:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field="mode",
                    message="No active market snapshot loaded for curve pricing.",
                )
            res = (
                price_bond_fast(bond, req, snapshot=snap)
                if form["engine"] == "fast"
                else price_bond_from_curve_reference(bond, req, snap)
            )
        else:
            res = (
                price_bond_fast(bond, req)
                if form["engine"] == "fast"
                else price_bond_reference(bond, req)
            )
        result_ui = _format_price_result_ui(res)
    except BondEngineError as exc:
        errors.append({"field": exc.field, "message": exc.message})
    except ValueError as exc:
        errors.append({"field": "payload", "message": str(exc)})

    ctx = {
        **base_ctx(request, "price", errors),
        "form": form,
        "conventions": conventions_ctx(),
        "result": result_ui,
    }
    return templates.TemplateResponse(request, "price.html", ctx)


@web_router.get("/batch", response_class=HTMLResponse)
async def ui_batch_get(request: Request, page: int = 1, demo: int = 0) -> HTMLResponse:
    """Render Batch page (or execute demo batch on ?demo=1)."""
    if demo and (_SAMPLE_DIR / "bonds_sample.json").is_file():
        raw_items = parse_batch_json_bytes((_SAMPLE_DIR / "bonds_sample.json").read_bytes())
        out = await run_in_threadpool(run_batch, raw_items, workers=1, audit_pct=10.0)
        request.app.state.last_batch = out
        page = 1

    last_out = getattr(request.app.state, "last_batch", None)
    return _render_batch_page(request, last_out, page=page, workers=1, audit_pct="1", errors=[])


@web_router.post("/batch", response_class=HTMLResponse)
async def ui_batch_post(request: Request) -> HTMLResponse:
    """Handle batch file upload and run batch pricing."""
    form = await request.form()
    upload = form.get("file")
    workers = 1
    audit_pct_str = str(form.get("audit_pct", "1") or "1")
    errors: list[dict[str, str]] = []
    last_out = getattr(request.app.state, "last_batch", None)

    try:
        workers = max(1, parse_int(form.get("workers", "1") or "1", "workers"))
        audit_pct = float(parse_decimal(audit_pct_str, "audit_pct"))
        if not isinstance(upload, UploadFile) or not upload.filename:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="file",
                message="Please choose a .json or .csv file to upload.",
            )
        validate_input_path(upload.filename)
        raw_bytes = await upload.read()
        if len(raw_bytes) > MAX_BODY_BYTES:
            raise BondEngineError(
                code=ErrorCode.FILE_TOO_LARGE,
                field="file",
                message="Uploaded file exceeds 50 MB limit.",
            )
        raw_items = (
            parse_batch_csv_bytes(raw_bytes)
            if Path(upload.filename).suffix.lower() == ".csv"
            else parse_batch_json_bytes(raw_bytes)
        )
        store: MarketSnapshotStore = request.app.state.market_store
        snap = store.get_active()
        last_out = await run_in_threadpool(
            run_batch, raw_items, snapshot=snap, workers=workers, audit_pct=audit_pct
        )
        request.app.state.last_batch = last_out
    except BondEngineError as exc:
        errors.append({"field": exc.field, "message": exc.message})

    return _render_batch_page(
        request, last_out, page=1, workers=workers, audit_pct=audit_pct_str, errors=errors
    )


def _render_batch_page(
    request: Request,
    last_out: Any,
    page: int,
    workers: int,
    audit_pct: str,
    errors: list[dict[str, str]],
) -> HTMLResponse:
    page_size = 100
    if last_out is not None:
        total_pages = max(1, (len(last_out.results) + page_size - 1) // page_size)
        page = max(1, min(page, total_pages))
        start = (page - 1) * page_size
        page_results = last_out.results[start : start + page_size]
        summary = last_out.summary
        batch_errors = last_out.errors
    else:
        total_pages = 1
        page_results = []
        summary = None
        batch_errors = []

    ctx = {
        **base_ctx(request, "batch", errors),
        "workers": workers,
        "audit_pct": audit_pct,
        "batch_summary": summary,
        "batch_errors": batch_errors,
        "page_results": page_results,
        "page": page,
        "total_pages": total_pages,
    }
    return templates.TemplateResponse(request, "batch.html", ctx)


@web_router.get("/batch/template.csv")
async def batch_template_csv() -> Response:
    """Downloadable flat CSV template for batch uploads."""
    sample_path = _SAMPLE_DIR / "bonds_sample.csv"
    content = sample_path.read_text(encoding="utf-8") if sample_path.is_file() else ""
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="bonds_template.csv"'},
    )


@web_router.get("/batch/sample/{filename}")
async def batch_sample_file(filename: str) -> Response:
    """Serve sample bonds JSON/CSV files."""
    if filename == "bonds.json":
        content = (_SAMPLE_DIR / "bonds_sample.json").read_text(encoding="utf-8")
        return Response(content=content, media_type="application/json")
    if filename == "bonds.csv":
        content = (_SAMPLE_DIR / "bonds_sample.csv").read_text(encoding="utf-8")
        return Response(content=content, media_type="text/csv")
    return Response(content="Not found", status_code=404)


@web_router.get("/batch/download/{artifact}")
async def batch_download_artifact(artifact: str, request: Request) -> Response:
    """Download prices.csv, errors.json, or manifest.json from the latest UI batch run."""
    last_out = getattr(request.app.state, "last_batch", None)
    if last_out is None:
        return Response(content="No batch run available", status_code=404)
    if artifact == "prices.csv":
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(BATCH_CSV_COLUMNS))
        writer.writeheader()
        for row in last_out.results:
            writer.writerow({c: row.get(c, "") for c in BATCH_CSV_COLUMNS})
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="prices.csv"'},
        )
    if artifact == "errors.json":
        return Response(
            content=json.dumps(last_out.errors, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="errors.json"'},
        )
    if artifact == "manifest.json":
        return Response(
            content=json.dumps(last_out.manifest, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="manifest.json"'},
        )
    return Response(content="Not found", status_code=404)
