"""Content-addressed MarketSnapshot parsing, quote policy checks, and thread-safe store (MKT-1, MKT-4..6)."""

from __future__ import annotations

import threading
from datetime import date
from decimal import Decimal
from typing import Any

from bondengine.config import (
    DEFAULT_MAX_QUOTE_AGE_DAYS,
    DEFAULT_MAX_YIELD_PCT,
    DEFAULT_MIN_YIELD_PCT,
)
from bondengine.domain.parsers import parse_decimal, parse_int, parse_iso_date
from bondengine.domain.results import MarketSnapshot, Quote
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.io.hashing import sha256_canonical
from bondengine.market.curves import parse_and_validate_curve


def parse_quotes(
    raw_quotes: Any,
    as_of: date,
    max_quote_age_days: int = DEFAULT_MAX_QUOTE_AGE_DAYS,
    min_yield_pct: Decimal = DEFAULT_MIN_YIELD_PCT,
    max_yield_pct: Decimal = DEFAULT_MAX_YIELD_PCT,
) -> tuple[tuple[Quote, ...], tuple[str, ...]]:
    """Parse market quotes and emit non-silent policy flags in warnings (MKT-4)."""
    if raw_quotes is None:
        return (), ()
    if not isinstance(raw_quotes, list):
        raise BondEngineError(
            code=ErrorCode.INVALID_MARKET_DATA,
            field="quotes",
            message="quotes must be a list.",
        )

    quotes: list[Quote] = []
    warnings: list[str] = []
    for idx, q in enumerate(raw_quotes):
        qfield = f"quotes[{idx}]"
        if not isinstance(q, dict):
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field=qfield,
                message="Quote entry must be an object.",
            )
        inst_id = str(q.get("instrument_id", "")).strip()
        if not inst_id:
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field=f"{qfield}.instrument_id",
                message="Quote instrument_id is required.",
            )
        bid = parse_decimal(q["bid"], f"{qfield}.bid") if q.get("bid") is not None else None
        ask = parse_decimal(q["ask"], f"{qfield}.ask") if q.get("ask") is not None else None
        last = parse_decimal(q["last"], f"{qfield}.last") if q.get("last") is not None else None
        quote_type = str(q.get("quote_type", "clean_price"))
        ts = parse_iso_date(q["timestamp"], f"{qfield}.timestamp") if q.get("timestamp") else None
        source = str(q.get("source", "synthetic"))

        if ts is not None and (as_of - ts).days > max_quote_age_days:
            warnings.append(f"STALE:{inst_id}")
        if bid is not None and ask is not None:
            if quote_type == "yield_pct":
                # In yield terms bid yield < ask yield is crossed (or check standard price bid > ask)
                if bid < ask:
                    warnings.append(f"CROSSED:{inst_id}")
            elif bid > ask:
                warnings.append(f"CROSSED:{inst_id}")

        for val in (bid, ask, last):
            if val is not None:
                if quote_type == "yield_pct":
                    if val < min_yield_pct or val > max_yield_pct:
                        flag = f"OUTLIER:{inst_id}"
                        if flag not in warnings:
                            warnings.append(flag)
                    if val < 0:
                        flag_n = f"NEGATIVE_RATE:{inst_id}"
                        if flag_n not in warnings:
                            warnings.append(flag_n)
                elif val <= 0:
                    flag = f"OUTLIER:{inst_id}"
                    if flag not in warnings:
                        warnings.append(flag)

        quotes.append(
            Quote(
                instrument_id=inst_id,
                bid=bid,
                ask=ask,
                last=last,
                quote_type=quote_type,
                timestamp=ts,
                source=source,
            )
        )
    return tuple(quotes), tuple(warnings)


def parse_market_snapshot(data: dict[str, Any]) -> MarketSnapshot:
    """Parse, validate, and content-address a MarketSnapshot (MKT-1, MKT-6)."""
    if not isinstance(data, dict):
        raise BondEngineError(
            code=ErrorCode.INVALID_MARKET_DATA,
            field="market",
            message="Market snapshot must be a JSON object.",
        )
    if "as_of" not in data or data["as_of"] in (None, ""):
        raise BondEngineError(
            code=ErrorCode.INVALID_MARKET_DATA,
            field="as_of",
            message="Market snapshot requires an explicit as_of date.",
        )
    as_of = parse_iso_date(data["as_of"], "as_of")

    max_age = (
        parse_int(data["max_quote_age_days"], "max_quote_age_days")
        if data.get("max_quote_age_days") is not None
        else DEFAULT_MAX_QUOTE_AGE_DAYS
    )
    min_yld = (
        parse_decimal(data["min_yield_pct"], "min_yield_pct")
        if data.get("min_yield_pct") is not None
        else DEFAULT_MIN_YIELD_PCT
    )
    max_yld = (
        parse_decimal(data["max_yield_pct"], "max_yield_pct")
        if data.get("max_yield_pct") is not None
        else DEFAULT_MAX_YIELD_PCT
    )

    raw_curves = data.get("curves", {})
    if not isinstance(raw_curves, dict) or not raw_curves:
        raise BondEngineError(
            code=ErrorCode.INVALID_MARKET_DATA,
            field="curves",
            message="Market snapshot must contain at least one named curve.",
        )

    curves: dict[str, Any] = {}
    all_warnings: list[str] = []
    for cid in sorted(raw_curves.keys()):
        curve, c_warns = parse_and_validate_curve(cid, raw_curves[cid], as_of)
        curves[cid] = curve
        all_warnings.extend(c_warns)

    quotes, q_warns = parse_quotes(
        data.get("quotes"),
        as_of=as_of,
        max_quote_age_days=max_age,
        min_yield_pct=min_yld,
        max_yield_pct=max_yld,
    )
    all_warnings.extend(q_warns)

    fixings: dict[str, dict[date, Decimal]] | None = None
    if data.get("fixings") is not None:
        raw_fix = data["fixings"]
        if not isinstance(raw_fix, dict):
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field="fixings",
                message="fixings must be a mapping of index -> {date: rate}.",
            )
        fixings = {}
        for idx_name, entries in raw_fix.items():
            if not isinstance(entries, dict):
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field=f"fixings.{idx_name}",
                    message="Index fixings must map ISO dates to numeric rates.",
                )
            fixings[str(idx_name)] = {
                parse_iso_date(dt_k, f"fixings.{idx_name}.{dt_k}"): parse_decimal(
                    rate_v, f"fixings.{idx_name}.{dt_k}"
                )
                for dt_k, rate_v in entries.items()
            }

    credit_spreads: dict[str, Decimal] | None = None
    if data.get("credit_spreads") is not None:
        raw_cs = data["credit_spreads"]
        if not isinstance(raw_cs, dict):
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field="credit_spreads",
                message="credit_spreads must map bucket name to spread in bps.",
            )
        credit_spreads = {
            str(k): parse_decimal(v, f"credit_spreads.{k}") for k, v in raw_cs.items()
        }

    canon_payload = {
        "as_of": as_of.isoformat(),
        "curves": {
            cid: {
                "day_count": c.day_count,
                "interpolation": c.interpolation,
                "nodes": [
                    {"tenor_years": n.tenor_years, "rate": n.rate} for n in c.nodes
                ],
            }
            for cid, c in sorted(curves.items())
        },
        "quotes": [
            {
                "instrument_id": q.instrument_id,
                "bid": q.bid,
                "ask": q.ask,
                "last": q.last,
                "quote_type": q.quote_type,
                "timestamp": q.timestamp.isoformat() if q.timestamp else None,
                "source": q.source,
            }
            for q in quotes
        ],
        "fixings": (
            {
                k: {d.isoformat(): v for d, v in sorted(dmap.items())}
                for k, dmap in sorted(fixings.items())
            }
            if fixings is not None
            else None
        ),
        "credit_spreads": (
            {k: v for k, v in sorted(credit_spreads.items())}
            if credit_spreads is not None
            else None
        ),
    }
    snap_id = sha256_canonical(canon_payload)
    label = str(data.get("label", "synthetic, illustrative"))

    return MarketSnapshot(
        snapshot_id=snap_id,
        as_of=as_of,
        curves=curves,
        quotes=quotes,
        fixings=fixings,
        credit_spreads=credit_spreads,
        warnings=tuple(all_warnings),
        label=label,
    )


class MarketSnapshotStore:
    """Thread-safe in-memory store for content-addressed MarketSnapshots."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshots: dict[str, MarketSnapshot] = {}
        self._active_id: str | None = None

    def put(self, snapshot: MarketSnapshot, activate: bool = True) -> MarketSnapshot:
        """Store a MarketSnapshot by its content-addressed ID."""
        with self._lock:
            self._snapshots[snapshot.snapshot_id] = snapshot
            if activate or self._active_id is None:
                self._active_id = snapshot.snapshot_id
            return snapshot

    def get(self, snapshot_id: str) -> MarketSnapshot | None:
        """Fetch a MarketSnapshot by ID."""
        with self._lock:
            return self._snapshots.get(snapshot_id)

    def get_active(self) -> MarketSnapshot | None:
        """Return currently active MarketSnapshot, if any."""
        with self._lock:
            if self._active_id is None:
                return None
            return self._snapshots.get(self._active_id)

    def list_ids(self) -> list[str]:
        """List stored snapshot IDs in insertion order."""
        with self._lock:
            return list(self._snapshots.keys())


DEFAULT_MARKET_STORE = MarketSnapshotStore()
