"""FastAPI application factory with structured error handlers and offline web UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from bondengine.api.routes import router as api_router
from bondengine.config import ENGINE_VERSION
from bondengine.domain import parse_json_strict
from bondengine.errors import BondEngineError
from bondengine.market import MarketSnapshotStore, parse_market_snapshot
from bondengine.web import extra_web_router, web_router

_STATIC_DIR = Path(__file__).resolve().parents[1] / "web" / "static"
_SAMPLE_MARKET = Path(__file__).resolve().parents[3] / "data" / "sample" / "market_sample.json"


def create_app() -> FastAPI:
    """Create and configure the Bond Pricing Engine FastAPI application."""
    app = FastAPI(
        title="Bond Pricing Engine",
        version=ENGINE_VERSION,
        docs_url="/api/docs",
        redoc_url=None,
    )

    store = MarketSnapshotStore()
    if _SAMPLE_MARKET.is_file():
        snap = parse_market_snapshot(parse_json_strict(_SAMPLE_MARKET.read_bytes()))
        store.put(snap, activate=True)
    app.state.market_store = store
    app.state.last_batch = None
    app.state.last_selfcheck = None

    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
    app.include_router(api_router)
    app.include_router(web_router)
    app.include_router(extra_web_router)

    @app.exception_handler(BondEngineError)
    async def domain_error_handler(_request: Request, exc: BondEngineError) -> JSONResponse:
        return JSONResponse(status_code=400, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def schema_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errs = exc.errors()
        first: dict[str, Any] = dict(errs[0]) if errs else {}
        loc = ".".join(str(x) for x in first.get("loc", ("payload",)))
        return JSONResponse(
            status_code=422,
            content={
                "code": "SCHEMA_VALIDATION_ERROR",
                "field": loc,
                "message": str(first.get("msg", "Invalid request schema.")),
                "details": {"errors": errs},
            },
        )

    return app


app = create_app()
