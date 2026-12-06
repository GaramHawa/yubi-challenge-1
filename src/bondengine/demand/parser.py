"""Order-book and demand-history parsing for elasticity analysis (DEM-1)."""

from __future__ import annotations

import csv
import io
from datetime import date
from decimal import Decimal
from typing import Any

from bondengine.domain.parsers import parse_decimal, parse_json_strict
from bondengine.domain.results import DemandBid
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.pricing.reference import price_bond_reference


def parse_demand_rows(
    raw_items: list[dict[str, Any]],
    bond: TermSheet | None = None,
    settlement_date: date | None = None,
    compounding: str = "street",
) -> tuple[list[DemandBid], str]:
    """Parse bid-book or history rows into `DemandBid` objects and source kind."""
    if not raw_items:
        raise BondEngineError(
            code=ErrorCode.INSUFFICIENT_DATA,
            field="book",
            message="Demand input cannot be empty.",
        )

    is_history = "bidder_id" not in raw_items[0] and "date" in raw_items[0]
    kind = "history" if is_history else "bid_book"
    bids: list[DemandBid] = []

    for idx, row in enumerate(raw_items):
        if not isinstance(row, dict):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"book[{idx}]",
                message="Each demand row must be an object.",
            )

        if is_history:
            bidder_id = f"HIST-{idx:06d}"
            timestamp = str(row.get("date", "")).strip()
            qty_raw = row.get("quantity", row.get("quantity_face"))
        else:
            bidder_id = str(row.get("bidder_id", "")).strip()
            if not bidder_id:
                raise BondEngineError(
                    code=ErrorCode.VALIDATION_ERROR,
                    field=f"book[{idx}].bidder_id",
                    message="bidder_id is required for bid book entries.",
                )
            timestamp = str(row.get("timestamp", "")).strip()
            qty_raw = row.get("quantity_face", row.get("quantity"))

        if qty_raw is None or (isinstance(qty_raw, str) and not qty_raw.strip()):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"book[{idx}].quantity",
                message="Quantity is required.",
            )
        qty = parse_decimal(qty_raw, f"book[{idx}].quantity")
        if qty < 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"book[{idx}].quantity",
                message="Quantity must be >= 0.",
            )

        yld_dec: Decimal | None = None
        if row.get("price") not in (None, ""):
            price = parse_decimal(row["price"], f"book[{idx}].price")
        elif row.get("yield_pct") not in (None, ""):
            if bond is None or settlement_date is None:
                raise BondEngineError(
                    code=ErrorCode.VALIDATION_ERROR,
                    field="bond",
                    message="Yield bids require a bond term sheet and settlement_date.",
                )
            yld_dec = parse_decimal(row["yield_pct"], f"book[{idx}].yield_pct")
            req = ValuationRequest(
                settlement_date=settlement_date,
                mode="price_from_yield",
                yield_pct=yld_dec,
                compounding=compounding,
            )
            res = price_bond_reference(bond, req)
            price = res.clean_price
        else:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"book[{idx}].price",
                message="Each demand row requires either price or yield_pct.",
            )

        if price <= 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"book[{idx}].price",
                message="Price must be > 0.",
            )

        bids.append(
            DemandBid(
                bidder_id=bidder_id,
                timestamp=timestamp,
                price=price,
                quantity_face=qty,
                yield_pct=yld_dec,
            )
        )

    return bids, kind


def parse_demand_csv_bytes(raw: bytes) -> list[dict[str, Any]]:
    """Parse demand bid book or history from UTF-8 CSV bytes."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BondEngineError(
            code=ErrorCode.PARSE_ERROR,
            field="book",
            message="CSV file must be valid UTF-8.",
        ) from exc
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        return []
    return [dict(row) for row in reader]


def parse_demand_json_bytes(raw: bytes) -> list[dict[str, Any]]:
    """Parse demand bid book or history from JSON bytes."""
    parsed = parse_json_strict(raw)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict) and isinstance(parsed.get("bids"), list):
        return list(parsed["bids"])
    if isinstance(parsed, dict) and isinstance(parsed.get("history"), list):
        return list(parsed["history"])
    raise BondEngineError(
        code=ErrorCode.PARSE_ERROR,
        field="book",
        message="Demand JSON must be a list of bids/history or an object with 'bids'/'history'.",
    )
