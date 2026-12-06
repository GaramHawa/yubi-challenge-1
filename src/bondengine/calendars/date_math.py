"""Exact calendar-month arithmetic and month-end helpers (no floats)."""

from __future__ import annotations

import calendar as py_calendar
from datetime import date


def days_in_month(year: int, month: int) -> int:
    """Return number of calendar days in `(year, month)`."""
    return py_calendar.monthrange(year, month)[1]


def is_last_day_of_month(dt: date) -> bool:
    """Return True if `dt` is the last calendar day of its month."""
    return dt.day == days_in_month(dt.year, dt.month)


def is_last_day_of_feb(dt: date) -> bool:
    """Return True if `dt` is the last calendar day of February."""
    return dt.month == 2 and dt.day == days_in_month(dt.year, 2)


def add_months(dt: date, months: int, end_of_month: bool = False, anchor_is_eom: bool = False) -> date:
    """Add `months` calendar months to `dt`, clamping or snapping to EOM when configured."""
    total_months = (dt.year * 12 + (dt.month - 1)) + months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    max_day = days_in_month(target_year, target_month)
    target_day = max_day if end_of_month and anchor_is_eom else min(dt.day, max_day)
    return date(target_year, target_month, target_day)
