"""Batch input parsing (JSON and flat CSV) with per-row validation (BAT-1, BAT-4)."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import Any

from bondengine.config import MAX_BATCH_ROWS
from bondengine.domain.parsers import parse_json_strict
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.errors import BondEngineError, ErrorCode


@dataclass(frozen=True)
class ValidBatchRow:
    """A validated batch input row preserving original index and raw dicts."""

    row_index: int
    bond_dict: dict[str, Any]
    valuation_dict: dict[str, Any]
    bond: TermSheet
    request: ValuationRequest


def _split_flat_row(flat: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a flat CSV/JSON row dict into `(bond_dict, valuation_dict)`."""
    bond_keys = {
        "instrument_id",
        "kind",
        "currency",
        "face_value",
        "issue_date",
        "maturity_date",
        "first_coupon_date",
        "penultimate_coupon_date",
        "coupon_rate",
        "coupon_schedule",
        "frequency",
        "day_count",
        "business_day_convention",
        "maturity_business_day_convention",
        "calendar",
        "end_of_month",
        "accrual_adjustment",
        "redemption_pct",
        "amortization",
        "equal_installments",
        "ex_coupon_days",
        "floating",
        "options",
        "settlement_lag_days",
    }
    val_keys = {
        "settlement_date",
        "trade_date",
        "settlement_lag_days",
        "mode",
        "yield_pct",
        "clean_price",
        "dirty_price",
        "z_spread_bps",
        "compounding",
        "final_period_simple_interest",
        "explain",
        "snapshot_id",
    }
    bond_dict: dict[str, Any] = {}
    val_dict: dict[str, Any] = {}

    for k, v in flat.items():
        if v is None or (isinstance(v, str) and v.strip() == ""):
            continue
        if k in ("coupon_schedule", "amortization", "floating", "options") and isinstance(v, str):
            v = parse_json_strict(v)
        if k == "calendar" and isinstance(v, str) and v.strip().startswith("{"):
            v = parse_json_strict(v)
        if k in bond_keys:
            bond_dict[k] = v
        if k in val_keys:
            val_dict[k] = v

    # Map generic CSV `value` column based on mode
    mode = str(val_dict.get("mode", "price_from_yield"))
    raw_val = flat.get("value")
    if raw_val is not None and (not isinstance(raw_val, str) or raw_val.strip() != ""):
        if mode == "price_from_yield" and "yield_pct" not in val_dict:
            val_dict["yield_pct"] = raw_val
        elif mode in ("yield_from_clean", "spread_from_price", "yield_to_call", "yield_to_put", "yield_to_worst", "discount_margin") and "clean_price" not in val_dict:
            val_dict["clean_price"] = raw_val
        elif mode == "yield_from_dirty" and "dirty_price" not in val_dict:
            val_dict["dirty_price"] = raw_val
        elif mode == "price_from_curve" and "z_spread_bps" not in val_dict:
            val_dict["z_spread_bps"] = raw_val

    return bond_dict, val_dict


def parse_batch_json_bytes(raw: bytes) -> list[dict[str, Any]]:
    """Parse batch items from JSON bytes (array of items or `{items}` / `{bonds, requests}`)."""
    parsed = parse_json_strict(raw)
    if isinstance(parsed, list):
        return [item if isinstance(item, dict) else {"_invalid": item} for item in parsed]
    if isinstance(parsed, dict):
        if "items" in parsed and isinstance(parsed["items"], list):
            return [
                item if isinstance(item, dict) else {"_invalid": item}
                for item in parsed["items"]
            ]
        if "bonds" in parsed and isinstance(parsed["bonds"], list):
            bonds_list = parsed["bonds"]
            reqs_list = parsed.get("requests")
            default_val = parsed.get("valuation", {})
            items: list[dict[str, Any]] = []
            for idx, b in enumerate(bonds_list):
                if isinstance(reqs_list, list) and idx < len(reqs_list):
                    v = reqs_list[idx]
                else:
                    v = default_val
                items.append({"bond": b, "valuation": v})
            return items
    raise BondEngineError(
        code=ErrorCode.PARSE_ERROR,
        field="batch",
        message="Batch JSON must be a list of items or an object with 'items' or 'bonds'.",
    )


def parse_batch_csv_bytes(raw: bytes) -> list[dict[str, Any]]:
    """Parse batch items from UTF-8 CSV bytes (supporting BOM)."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BondEngineError(
            code=ErrorCode.PARSE_ERROR,
            field="batch",
            message="CSV file must be valid UTF-8.",
        ) from exc

    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        return []
    items: list[dict[str, Any]] = []
    for row in reader:
        bond_dict, val_dict = _split_flat_row(dict(row))
        items.append({"bond": bond_dict, "valuation": val_dict})
    return items


def validate_batch_items(
    raw_items: list[dict[str, Any]],
    max_rows: int = MAX_BATCH_ROWS,
) -> tuple[list[ValidBatchRow], list[dict[str, Any]]]:
    """Validate all batch rows without aborting on individual row errors (BAT-4)."""
    if len(raw_items) > max_rows:
        raise BondEngineError(
            code=ErrorCode.BATCH_LIMIT_EXCEEDED,
            field="batch",
            message=f"Batch row count {len(raw_items)} exceeds limit of {max_rows}.",
            details={"count": len(raw_items), "max_rows": max_rows},
        )

    valid: list[ValidBatchRow] = []
    errors: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(raw_items):
        inst_id = ""
        try:
            if "_invalid" in item:
                raise BondEngineError(
                    code=ErrorCode.VALIDATION_ERROR,
                    field="row",
                    message="Batch row must be a JSON object.",
                )
            if "bond" in item and "valuation" in item:
                bond_dict = item["bond"]
                val_dict = item["valuation"]
            else:
                bond_dict, val_dict = _split_flat_row(item)

            if isinstance(bond_dict, dict):
                inst_id = str(bond_dict.get("instrument_id", ""))
            bond = TermSheet.from_dict(bond_dict)
            inst_id = bond.instrument_id
            if inst_id in seen_ids:
                raise BondEngineError(
                    code=ErrorCode.DUPLICATE_ID,
                    field="instrument_id",
                    message=f"Duplicate instrument_id '{inst_id}' within batch.",
                    details={"instrument_id": inst_id},
                )
            seen_ids.add(inst_id)
            req = ValuationRequest.from_dict(val_dict, bond)
            valid.append(
                ValidBatchRow(
                    row_index=idx,
                    bond_dict=bond_dict,
                    valuation_dict=val_dict,
                    bond=bond,
                    request=req,
                )
            )
        except BondEngineError as exc:
            err_dict = exc.to_dict()
            err_dict["row_index"] = idx
            err_dict["instrument_id"] = inst_id
            errors.append(err_dict)

    return valid, errors
