"""Configurable business-day calendars and registry (CAL-1..4)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from bondengine.calendars.rules import BDC_REGISTRY
from bondengine.domain.parsers import parse_int, parse_iso_date, parse_json_strict
from bondengine.domain.registry import Registry
from bondengine.errors import BondEngineError, ErrorCode

SAT_SUN: frozenset[int] = frozenset({5, 6})
FRI_SAT: frozenset[int] = frozenset({4, 5})
NO_WEEKENDS: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Calendar:
    """Immutable business-day calendar with configurable weekend mask and holiday set."""

    name: str
    weekend_days: frozenset[int] = SAT_SUN
    holidays: frozenset[date] = frozenset()
    description: str = ""

    def __post_init__(self) -> None:
        if len(self.weekend_days) >= 7:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="calendar.weekend_days",
                message="Calendar must have at least one business weekday.",
            )
        for wd in self.weekend_days:
            if wd < 0 or wd > 6:
                raise BondEngineError(
                    code=ErrorCode.VALIDATION_ERROR,
                    field="calendar.weekend_days",
                    message=f"Weekday index must be in 0..6 (Mon..Sun), got {wd}.",
                )

    def is_business_day(self, dt: date) -> bool:
        """Return True if `dt` is neither a configured weekend nor a holiday."""
        if dt.weekday() in self.weekend_days:
            return False
        return dt not in self.holidays

    def adjust(self, dt: date, rule: str) -> date:
        """Adjust `dt` using a registered business-day convention."""
        conv = BDC_REGISTRY.get(rule)
        return conv.adjust(dt, self.is_business_day)

    def add_business_days(self, dt: date, n: int) -> date:
        """Shift `dt` by `n` business days (supports positive, zero, and negative `n`)."""
        if n == 0:
            return dt
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = dt
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return canonical representation suitable for deterministic hashing."""
        return {
            "name": self.name,
            "weekend_days": sorted(self.weekend_days),
            "holidays": sorted(h.isoformat() for h in self.holidays),
        }

    def content_hash(self) -> str:
        """Compute SHA-256 over canonical calendar definition (SCH-6)."""
        raw = json.dumps(self.to_canonical_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Calendar:
        """Build a Calendar from parsed JSON dictionary."""
        name = str(data.get("name", "custom-inline"))
        raw_wk = data.get("weekend_days", [5, 6])
        if not isinstance(raw_wk, list):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="calendar.weekend_days",
                message="weekend_days must be a list of weekday integers 0..6.",
            )
        weekend_days = frozenset(parse_int(x, "calendar.weekend_days") for x in raw_wk)
        raw_hols = data.get("holidays", [])
        if not isinstance(raw_hols, list):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="calendar.holidays",
                message="holidays must be a list of ISO dates YYYY-MM-DD.",
            )
        holidays = frozenset(parse_iso_date(h, "calendar.holidays") for h in raw_hols)
        desc = str(data.get("description", ""))
        return cls(name=name, weekend_days=weekend_days, holidays=holidays, description=desc)


def joint_calendar(name: str, calendars: Sequence[Calendar]) -> Calendar:
    """Create a joint calendar as the union of weekend masks and holidays (CAL-4)."""
    if not calendars:
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="calendar",
            message="Joint calendar requires at least one component calendar.",
        )
    wk: set[int] = set()
    hols: set[date] = set()
    for cal in calendars:
        wk.update(cal.weekend_days)
        hols.update(cal.holidays)
    return Calendar(
        name=name,
        weekend_days=frozenset(wk),
        holidays=frozenset(hols),
        description=f"Joint calendar ({', '.join(c.name for c in calendars)})",
    )


def load_calendar_from_json(raw: str | bytes) -> Calendar:
    """Parse a Calendar object from JSON bytes or text (CAL-2)."""
    parsed = parse_json_strict(raw)
    if not isinstance(parsed, dict):
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="calendar",
            message="Calendar JSON must be an object.",
        )
    return Calendar.from_dict(parsed)


CALENDAR_REGISTRY: Registry[Calendar] = Registry("calendar", "calendar")
CALENDAR_REGISTRY.register(
    "sample-weekends-only",
    Calendar(
        name="sample-weekends-only",
        weekend_days=SAT_SUN,
        holidays=frozenset(),
        description="Saturday/Sunday weekends only (no holidays)",
    ),
    "Saturday/Sunday weekends only (no holidays)",
)
CALENDAR_REGISTRY.register(
    "weekend-fri-sat",
    Calendar(
        name="weekend-fri-sat",
        weekend_days=FRI_SAT,
        holidays=frozenset(),
        description="Friday/Saturday weekends only (no holidays)",
    ),
    "Friday/Saturday weekends only (no holidays)",
)
CALENDAR_REGISTRY.register(
    "no-weekends",
    Calendar(
        name="no-weekends",
        weekend_days=NO_WEEKENDS,
        holidays=frozenset(),
        description="Every calendar day is a business day",
    ),
    "Every calendar day is a business day",
)


def resolve_calendar(spec: str | dict[str, Any] | list[Any]) -> Calendar:
    """Resolve a calendar from registry key, joint key list, or inline JSON dict."""
    if isinstance(spec, str):
        if "+" in spec:
            parts = [p.strip() for p in spec.split("+") if p.strip()]
            return joint_calendar(spec, [resolve_calendar(p) for p in parts])
        return CALENDAR_REGISTRY.get(spec)
    if isinstance(spec, list):
        if not spec:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="calendar",
                message="Joint calendar list cannot be empty.",
            )
        cals = [resolve_calendar(item) for item in spec]
        return joint_calendar("+".join(c.name for c in cals), cals)
    if isinstance(spec, dict):
        return Calendar.from_dict(spec)
    raise BondEngineError(
        code=ErrorCode.VALIDATION_ERROR,
        field="calendar",
        message=f"Invalid calendar specification type: {type(spec).__name__}.",
    )
