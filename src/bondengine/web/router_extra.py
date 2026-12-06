"""Server-rendered HTML routes for Market data, Demand, and Verify pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from starlette.datastructures import UploadFile

from bondengine.demand import (
    analyze_demand,
    parse_demand_csv_bytes,
    parse_demand_json_bytes,
    parse_demand_rows,
)
from bondengine.domain import TermSheet, parse_decimal, parse_iso_date, parse_json_strict
from bondengine.errors import BondEngineError
from bondengine.io import validate_input_path
from bondengine.market import MarketSnapshotStore, curve_discount_factor, parse_market_snapshot
from bondengine.web.charts import build_curve_svg, build_demand_svgs
from bondengine.web.router import EXAMPLE_FORM, base_ctx, templates
from bondengine.web.selfcheck import run_selfcheck

_SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample"
_OUT_DIR = Path(__file__).resolve().parents[3] / "out"

extra_web_router = APIRouter()


@extra_web_router.get("/market", response_class=HTMLResponse)
async def ui_market_get(request: Request, reset: int = 0) -> HTMLResponse:
    """Render Market data page with active snapshot, curves SVG, and quotes."""
    store: MarketSnapshotStore = request.app.state.market_store
    if reset and (_SAMPLE_DIR / "market_sample.json").is_file():
        snap = parse_market_snapshot(
            parse_json_strict((_SAMPLE_DIR / "market_sample.json").read_bytes())
        )
        store.put(snap, activate=True)
    raw_json = (
        (_SAMPLE_DIR / "market_sample.json").read_text(encoding="utf-8")
        if (_SAMPLE_DIR / "market_sample.json").is_file()
        else ""
    )
    return _render_market_page(request, raw_json=raw_json, errors=[])


@extra_web_router.post("/market", response_class=HTMLResponse)
async def ui_market_post(request: Request) -> HTMLResponse:
    """Upload or paste JSON to replace active market snapshot."""
    form = await request.form()
    raw_text = str(form.get("market_json", "") or "")
    upload = form.get("file")
    errors: list[dict[str, str]] = []
    try:
        if isinstance(upload, UploadFile) and upload.filename:
            validate_input_path(upload.filename, allowed_extensions=(".json",))
            raw_bytes = await upload.read()
            raw_text = raw_bytes.decode("utf-8-sig")
        parsed = parse_json_strict(raw_text)
        snap = parse_market_snapshot(parsed)
        store: MarketSnapshotStore = request.app.state.market_store
        store.put(snap, activate=True)
    except BondEngineError as exc:
        errors.append({"field": exc.field, "message": exc.message})
    return _render_market_page(request, raw_json=raw_text, errors=errors)


def _render_market_page(
    request: Request, raw_json: str, errors: list[dict[str, str]]
) -> HTMLResponse:
    store: MarketSnapshotStore = request.app.state.market_store
    snap = store.get_active()
    curves_view: dict[str, Any] = {}
    quotes_view: list[dict[str, Any]] = []

    if snap is not None:
        for cid, curve in sorted(snap.curves.items()):
            nodes_list = []
            for n in curve.nodes:
                df = curve_discount_factor(curve, n.tenor_years)
                nodes_list.append(
                    {
                        "tenor": f"{float(n.tenor_years):.2f}",
                        "tenor_num": float(n.tenor_years),
                        "rate_pct": f"{float(n.rate) * 100:.4f}",
                        "rate_pct_num": float(n.rate) * 100.0,
                        "df": f"{float(df):.6f}",
                    }
                )
            svg = build_curve_svg(nodes_list)
            curves_view[cid] = {
                "interpolation": curve.interpolation,
                "day_count": curve.day_count,
                "nodes": nodes_list,
                **svg,
            }
        for q in snap.quotes:
            q_flags = [w.split(":")[0] for w in snap.warnings if w.endswith(f":{q.instrument_id}")]
            quotes_view.append(
                {
                    "instrument_id": q.instrument_id,
                    "quote_type": q.quote_type,
                    "bid": str(q.bid) if q.bid is not None else "n/a",
                    "ask": str(q.ask) if q.ask is not None else "n/a",
                    "last": str(q.last) if q.last is not None else "n/a",
                    "timestamp": q.timestamp.isoformat() if q.timestamp else "n/a",
                    "flags": ", ".join(q_flags) if q_flags else "OK",
                }
            )

    ctx = {
        **base_ctx(request, "market", errors),
        "snapshot": snap,
        "curves_view": curves_view,
        "quotes_view": quotes_view,
        "raw_json": raw_json,
    }
    return templates.TemplateResponse(request, "market.html", ctx)


@extra_web_router.get("/demand", response_class=HTMLResponse)
async def ui_demand_get(request: Request, sample: int = 0) -> HTMLResponse:
    """Render Demand & elasticity page."""
    sample_csv = (
        (_SAMPLE_DIR / "demand_sample.csv").read_text(encoding="utf-8")
        if (_SAMPLE_DIR / "demand_sample.csv").is_file()
        else ""
    )
    default_bond_json = json.dumps(
        {
            k: v
            for k, v in EXAMPLE_FORM.items()
            if k
            in (
                "instrument_id",
                "kind",
                "currency",
                "face_value",
                "issue_date",
                "maturity_date",
                "coupon_rate",
                "frequency",
                "day_count",
                "business_day_convention",
                "maturity_business_day_convention",
                "calendar",
                "end_of_month",
                "redemption_pct",
            )
        },
        indent=2,
    )
    form = {
        "issue_size": "1500",
        "lot_size": "10",
        "settlement_date": "2026-06-18",
        "book_csv": sample_csv if sample else "",
        "bond_json": default_bond_json,
        "what_if_price": "",
        "what_if_yield_pct": "",
    }
    analysis = None
    charts: dict[str, str] = {}
    if sample and sample_csv:
        bond = TermSheet.from_dict(parse_json_strict(default_bond_json))
        bids, kind = parse_demand_rows(
            parse_demand_csv_bytes(sample_csv.encode("utf-8")),
            bond=bond,
            settlement_date=parse_iso_date("2026-06-18", "settlement_date"),
            compounding="semi_annual",
        )
        analysis = analyze_demand(
            bids,
            source_kind=kind,
            bond=bond,
            settlement_date=parse_iso_date("2026-06-18", "settlement_date"),
            compounding="semi_annual",
            issue_size=1500.0,
            lot_size=10.0,
        )
        charts = build_demand_svgs(list(analysis.demand_curve))

    ctx = {
        **base_ctx(request, "demand"),
        "form": form,
        "analysis": analysis,
        "charts": charts,
    }
    return templates.TemplateResponse(request, "demand.html", ctx)


@extra_web_router.post("/demand", response_class=HTMLResponse)
async def ui_demand_post(request: Request) -> HTMLResponse:
    """Analyze pasted or uploaded demand order book."""
    form_raw = await request.form()
    form = {
        "issue_size": str(form_raw.get("issue_size", "") or ""),
        "lot_size": str(form_raw.get("lot_size", "1") or "1"),
        "settlement_date": str(form_raw.get("settlement_date", "2026-06-18") or "2026-06-18"),
        "book_csv": str(form_raw.get("book_csv", "") or ""),
        "bond_json": str(form_raw.get("bond_json", "") or ""),
        "what_if_price": str(form_raw.get("what_if_price", "") or ""),
        "what_if_yield_pct": str(form_raw.get("what_if_yield_pct", "") or ""),
    }
    errors: list[dict[str, str]] = []
    analysis = None
    charts: dict[str, str] = {}

    try:
        upload = form_raw.get("file")
        if isinstance(upload, UploadFile) and upload.filename:
            validate_input_path(upload.filename)
            raw_bytes = await upload.read()
            raw_rows = (
                parse_demand_json_bytes(raw_bytes)
                if Path(upload.filename).suffix.lower() == ".json"
                else parse_demand_csv_bytes(raw_bytes)
            )
            form["book_csv"] = raw_bytes.decode("utf-8-sig")
        else:
            raw_rows = parse_demand_csv_bytes(form["book_csv"].encode("utf-8"))

        bond = TermSheet.from_dict(parse_json_strict(form["bond_json"])) if form["bond_json"].strip() else None
        settle = parse_iso_date(form["settlement_date"], "settlement_date") if form["settlement_date"].strip() else None
        bids, kind = parse_demand_rows(raw_rows, bond=bond, settlement_date=settle, compounding="semi_annual")
        issue_sz = float(parse_decimal(form["issue_size"], "issue_size")) if form["issue_size"].strip() else None
        lot_sz = float(parse_decimal(form["lot_size"], "lot_size")) if form["lot_size"].strip() else 1.0
        wi_p = float(parse_decimal(form["what_if_price"], "what_if_price")) if form["what_if_price"].strip() else None
        wi_y = (
            float(parse_decimal(form["what_if_yield_pct"], "what_if_yield_pct"))
            if form["what_if_yield_pct"].strip()
            else None
        )
        analysis = analyze_demand(
            bids,
            source_kind=kind,
            bond=bond,
            settlement_date=settle,
            compounding="semi_annual",
            issue_size=issue_sz,
            lot_size=lot_sz,
            what_if_price=wi_p,
            what_if_yield_pct=wi_y,
        )
        charts = build_demand_svgs(list(analysis.demand_curve))
    except BondEngineError as exc:
        errors.append({"field": exc.field, "message": exc.message})

    ctx = {
        **base_ctx(request, "demand", errors),
        "form": form,
        "analysis": analysis,
        "charts": charts,
    }
    return templates.TemplateResponse(request, "demand.html", ctx)


@extra_web_router.get("/verify", response_class=HTMLResponse)
async def ui_verify_get(request: Request) -> HTMLResponse:
    """Render Verify status page."""
    return _render_verify_page(request)


@extra_web_router.post("/verify", response_class=HTMLResponse)
async def ui_verify_post(request: Request) -> HTMLResponse:
    """Run fast self-check suite and display results."""
    report = await run_in_threadpool(run_selfcheck)
    request.app.state.last_selfcheck = report
    return _render_verify_page(request)


def _render_verify_page(request: Request) -> HTMLResponse:
    report = getattr(request.app.state, "last_selfcheck", None)
    bench_summary = None
    bench_path = _OUT_DIR / "bench" / "bench_summary.json"
    if bench_path.is_file():
        bench_summary = bench_path.read_text(encoding="utf-8")
    ctx = {
        **base_ctx(request, "verify"),
        "selfcheck_report": report,
        "bench_summary": bench_summary,
    }
    return templates.TemplateResponse(request, "verify.html", ctx)
