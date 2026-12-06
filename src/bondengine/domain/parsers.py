"""Strict ISO date, Decimal, and JSON parsing utilities (DOM-2)."""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from bondengine.config import MAX_DATE, MAX_JSON_DEPTH, MAX_SCI_EXPONENT, MIN_DATE, MIN_SCI_EXPONENT
from bondengine.errors import BondEngineError, ErrorCode

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DECIMAL_STR_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _check_json_depth(obj: Any, depth: int = 0) -> None:
    """Reject JSON payloads nested deeper than MAX_JSON_DEPTH."""
    if depth > MAX_JSON_DEPTH:
        raise BondEngineError(
            code=ErrorCode.PARSE_ERROR,
            field="payload",
            message=f"JSON nesting depth exceeds maximum of {MAX_JSON_DEPTH}.",
            details={"max_depth": MAX_JSON_DEPTH},
        )
    if isinstance(obj, dict):
        for v in obj.values():
            _check_json_depth(v, depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            _check_json_depth(item, depth + 1)


def _reject_json_constant(token: str) -> Any:
    """Reject NaN, Infinity, -Infinity constants during JSON parsing."""
    raise BondEngineError(
        code=ErrorCode.INVALID_DECIMAL,
        field="payload",
        message=f"Non-finite JSON constant '{token}' is not allowed.",
        details={"token": token},
    )


def parse_json_strict(raw: str | bytes) -> Any:
    """Parse JSON using Decimal for all JSON floats and rejecting non-finite constants."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise BondEngineError(
                code=ErrorCode.PARSE_ERROR,
                field="payload",
                message="Input must be valid UTF-8.",
            ) from exc
    else:
        text = raw.lstrip("\ufeff")

    try:
        parsed = json.loads(
            text,
            parse_float=Decimal,
            parse_constant=_reject_json_constant,
        )
    except BondEngineError:
        raise
    except json.JSONDecodeError as exc:
        raise BondEngineError(
            code=ErrorCode.PARSE_ERROR,
            field="payload",
            message=f"Malformed JSON: {exc.msg}",
            details={"line": exc.lineno, "column": exc.colno},
        ) from exc

    _check_json_depth(parsed)
    return parsed


def parse_iso_date(value: Any, field: str) -> date:
    """Parse strict YYYY-MM-DD date within [1900-01-01, 2200-12-31]."""
    if isinstance(value, date):
        from datetime import datetime

        if isinstance(value, datetime):
            raise BondEngineError(
                code=ErrorCode.INVALID_DATE,
                field=field,
                message="Expected ISO date YYYY-MM-DD, not datetime.",
                details={"value": value.isoformat()},
            )
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        match = _ISO_DATE_RE.match(text)
        if not match:
            raise BondEngineError(
                code=ErrorCode.INVALID_DATE,
                field=field,
                message=f"Date '{value}' must use strict ISO-8601 format YYYY-MM-DD.",
                details={"value": value},
            )
        y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
        try:
            parsed = date(y, m, d)
        except ValueError as exc:
            raise BondEngineError(
                code=ErrorCode.INVALID_DATE,
                field=field,
                message=f"Invalid calendar date '{value}': {exc}",
                details={"value": value},
            ) from exc
    else:
        raise BondEngineError(
            code=ErrorCode.INVALID_DATE,
            field=field,
            message=f"Date must be an ISO-8601 YYYY-MM-DD string, got {type(value).__name__}.",
        )

    if parsed < MIN_DATE or parsed > MAX_DATE:
        raise BondEngineError(
            code=ErrorCode.DATE_OUT_OF_RANGE,
            field=field,
            message=f"Date {parsed.isoformat()} must be between {MIN_DATE.isoformat()} and {MAX_DATE.isoformat()}.",
            details={"value": parsed.isoformat()},
        )
    return parsed


def parse_decimal(value: Any, field: str) -> Decimal:
    """Parse strict Decimal from Decimal, int, or string; reject float, bool, NaN, Inf, commas."""
    if isinstance(value, bool):
        raise BondEngineError(
            code=ErrorCode.INVALID_DECIMAL,
            field=field,
            message="Boolean is not a valid numeric value.",
        )
    if isinstance(value, float):
        raise BondEngineError(
            code=ErrorCode.INVALID_DECIMAL,
            field=field,
            message="Binary float is not allowed; pass string or parse JSON with parse_float=Decimal.",
        )
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise BondEngineError(
                code=ErrorCode.INVALID_DECIMAL,
                field=field,
                message="Numeric string cannot be empty.",
            )
        if "," in text or "_" in text:
            raise BondEngineError(
                code=ErrorCode.INVALID_DECIMAL,
                field=field,
                message=f"Invalid numeric format '{value}'; commas and underscores are rejected.",
                details={"value": value},
            )
        if not _DECIMAL_STR_RE.match(text):
            raise BondEngineError(
                code=ErrorCode.INVALID_DECIMAL,
                field=field,
                message=f"Invalid decimal value '{value}'.",
                details={"value": value},
            )
        try:
            dec = Decimal(text)
        except InvalidOperation as exc:
            raise BondEngineError(
                code=ErrorCode.INVALID_DECIMAL,
                field=field,
                message=f"Invalid decimal value '{value}'.",
                details={"value": value},
            ) from exc
    else:
        raise BondEngineError(
            code=ErrorCode.INVALID_DECIMAL,
            field=field,
            message=f"Expected numeric string or Decimal, got {type(value).__name__}.",
        )

    if not dec.is_finite():
        raise BondEngineError(
            code=ErrorCode.INVALID_DECIMAL,
            field=field,
            message="Non-finite numeric value (NaN/Infinity) is not allowed.",
        )

    if dec != 0:
        adj = dec.adjusted()
        if adj < MIN_SCI_EXPONENT or adj > MAX_SCI_EXPONENT:
            raise BondEngineError(
                code=ErrorCode.INVALID_DECIMAL,
                field=field,
                message=f"Numeric magnitude exponent {adj} outside allowed bounds [{MIN_SCI_EXPONENT}, {MAX_SCI_EXPONENT}].",
                details={"exponent": adj},
            )
    return dec


def parse_bool(value: Any, field: str) -> bool:
    """Parse strict boolean from bool or canonical string."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    raise BondEngineError(
        code=ErrorCode.VALIDATION_ERROR,
        field=field,
        message=f"Expected boolean, got '{value}'.",
    )


def parse_int(value: Any, field: str) -> int:
    """Parse strict integer (rejecting booleans and floats)."""
    if isinstance(value, bool):
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field=field,
            message="Boolean is not a valid integer.",
        )
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if re.match(r"^[+-]?\d+$", text):
            return int(text)
    raise BondEngineError(
        code=ErrorCode.VALIDATION_ERROR,
        field=field,
        message=f"Expected integer, got '{value}'.",
    )
