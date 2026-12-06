"""Canonical JSON serialisation and deterministic SHA-256 hashing (IO-1, IO-2)."""

from __future__ import annotations

import hashlib
import json
import struct
from datetime import date
from decimal import Decimal
from fractions import Fraction
from typing import Any

from bondengine.config import DEFAULT_ROUNDING_POLICY, RoundingPolicy


def _canonicalize(obj: Any, rounding: RoundingPolicy) -> Any:
    """Recursively convert domain values into canonical JSON-safe primitives."""
    if obj is None or isinstance(obj, bool | str | int):
        return obj
    if isinstance(obj, Decimal):
        return format(obj.normalize(), "f") if obj != 0 else "0"
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, float):
        # IEEE-754 big-endian hex bytes for deterministic fast-engine hashing (IO-1)
        return struct.pack(">d", obj).hex()
    if isinstance(obj, dict):
        return {str(k): _canonicalize(v, rounding) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, list | tuple):
        return [_canonicalize(item, rounding) for item in obj]
    if hasattr(obj, "__dict__"):
        return _canonicalize(vars(obj), rounding)
    return str(obj)


def canonical_json_bytes(payload: Any, rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY) -> bytes:
    """Serialize `payload` to canonical compact UTF-8 JSON bytes with sorted keys."""
    canon = _canonicalize(payload, rounding)
    text = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return text.encode("utf-8")


def sha256_canonical(payload: Any, rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY) -> str:
    """Compute SHA-256 hex digest over canonical JSON bytes of `payload`."""
    return hashlib.sha256(canonical_json_bytes(payload, rounding)).hexdigest()
