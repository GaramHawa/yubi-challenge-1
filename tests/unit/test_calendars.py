"""Unit tests for calendars, business-day rules, and vectorised date adjustment."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from bondengine.calendars import (
    CALENDAR_REGISTRY,
    FRI_SAT,
    SAT_SUN,
    Calendar,
    adjust_dates_vec,
    joint_calendar,
    load_calendar_from_json,
)
from bondengine.errors import BondEngineError


def test_weekend_masks_and_business_days() -> None:
    cal_std = CALENDAR_REGISTRY.get("sample-weekends-only")
    assert not cal_std.is_business_day(date(2026, 6, 20))  # Saturday
    assert not cal_std.is_business_day(date(2026, 6, 21))  # Sunday
    assert cal_std.is_business_day(date(2026, 6, 19))  # Friday

    cal_me = CALENDAR_REGISTRY.get("weekend-fri-sat")
    assert not cal_me.is_business_day(date(2026, 6, 19))  # Friday
    assert not cal_me.is_business_day(date(2026, 6, 20))  # Saturday
    assert cal_me.is_business_day(date(2026, 6, 21))  # Sunday


def test_modified_following_and_preceding_across_month_end() -> None:
    cal = Calendar(name="test", weekend_days=SAT_SUN)
    # 2026-05-31 is Sunday -> following is 2026-06-01 (next month), so modified_following -> 2026-05-29 (Fri)
    assert cal.adjust(date(2026, 5, 31), "following") == date(2026, 6, 1)
    assert cal.adjust(date(2026, 5, 31), "modified_following") == date(2026, 5, 29)
    # 2026-11-01 is Sunday -> preceding is 2026-10-30 (prev month), so modified_preceding -> 2026-11-02 (Mon)
    assert cal.adjust(date(2026, 11, 1), "preceding") == date(2026, 10, 30)
    assert cal.adjust(date(2026, 11, 1), "modified_preceding") == date(2026, 11, 2)
    assert cal.adjust(date(2026, 11, 1), "unadjusted") == date(2026, 11, 1)


def test_add_business_days_positive_negative_and_holidays() -> None:
    cal = load_calendar_from_json(
        '{"name": "in-hol", "weekend_days": [5, 6], "holidays": ["2026-06-19"]}'
    )
    # Thu 2026-06-18 + 1 bday skips Fri holiday + Sat/Sun -> Mon 2026-06-22
    assert cal.add_business_days(date(2026, 6, 18), 1) == date(2026, 6, 22)
    assert cal.add_business_days(date(2026, 6, 22), -1) == date(2026, 6, 18)
    assert cal.add_business_days(date(2026, 6, 20), 0) == date(2026, 6, 20)


def test_joint_calendar() -> None:
    c1 = Calendar(name="c1", weekend_days=SAT_SUN, holidays=frozenset({date(2026, 1, 26)}))
    c2 = Calendar(name="c2", weekend_days=FRI_SAT, holidays=frozenset({date(2026, 7, 4)}))
    jc = joint_calendar("c1+c2", [c1, c2])
    assert not jc.is_business_day(date(2026, 1, 26))
    assert not jc.is_business_day(date(2026, 7, 4))
    assert not jc.is_business_day(date(2026, 6, 19))  # Friday
    assert not jc.is_business_day(date(2026, 6, 21))  # Sunday


def test_vectorized_adjust_parity() -> None:
    rng = np.random.default_rng(12345)
    base = date(2024, 1, 1)
    offsets = rng.integers(0, 1500, size=500)
    py_dates = [base + timedelta(days=int(x)) for x in offsets]
    np_dates = np.array([d.isoformat() for d in py_dates], dtype="datetime64[D]")

    cal = Calendar(
        name="parity-cal",
        weekend_days=SAT_SUN,
        holidays=frozenset({date(2024, 1, 26), date(2024, 8, 15), date(2025, 1, 1), date(2026, 5, 1)}),
    )
    for rule in ("following", "modified_following", "preceding", "modified_preceding", "unadjusted"):
        vec_out = adjust_dates_vec(np_dates, rule, cal)
        for i, d in enumerate(py_dates):
            assert vec_out[i].astype(object) == cal.adjust(d, rule)


def test_unknown_bdc_raises() -> None:
    cal = CALENDAR_REGISTRY.get("sample-weekends-only")
    with pytest.raises(BondEngineError) as exc:
        cal.adjust(date(2026, 1, 1), "bogus_rule")
    assert exc.value.code.value == "UNKNOWN_CONVENTION"
