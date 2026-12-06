"""Business-day adjustment rule classes and registry (CAL-3, DOM-5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import date, timedelta

from bondengine.domain.registry import Registry


class BusinessDayConvention(ABC):
    """Abstract base class for business-day adjustment conventions."""

    key: str
    description: str

    @abstractmethod
    def adjust(self, dt: date, is_business_day: Callable[[date], bool]) -> date:
        """Adjust `dt` according to the business-day rule."""


class UnadjustedConvention(BusinessDayConvention):
    """Leave date unchanged regardless of weekends or holidays."""

    key = "unadjusted"
    description = "No date adjustment"

    def adjust(self, dt: date, is_business_day: Callable[[date], bool]) -> date:
        return dt


class FollowingConvention(BusinessDayConvention):
    """Move forward to the next business day if non-business day."""

    key = "following"
    description = "Next business day"

    def adjust(self, dt: date, is_business_day: Callable[[date], bool]) -> date:
        cur = dt
        while not is_business_day(cur):
            cur += timedelta(days=1)
        return cur


class ModifiedFollowingConvention(BusinessDayConvention):
    """Following, unless that crosses a month boundary, in which case Preceding."""

    key = "modified_following"
    description = "Next business day unless it crosses month-end, then previous"

    def adjust(self, dt: date, is_business_day: Callable[[date], bool]) -> date:
        cur = dt
        while not is_business_day(cur):
            cur += timedelta(days=1)
        if cur.month != dt.month or cur.year != dt.year:
            cur = dt
            while not is_business_day(cur):
                cur -= timedelta(days=1)
        return cur


class PrecedingConvention(BusinessDayConvention):
    """Move backward to the previous business day if non-business day."""

    key = "preceding"
    description = "Previous business day"

    def adjust(self, dt: date, is_business_day: Callable[[date], bool]) -> date:
        cur = dt
        while not is_business_day(cur):
            cur -= timedelta(days=1)
        return cur


class ModifiedPrecedingConvention(BusinessDayConvention):
    """Preceding, unless that crosses a month boundary, in which case Following."""

    key = "modified_preceding"
    description = "Previous business day unless it crosses month-start, then next"

    def adjust(self, dt: date, is_business_day: Callable[[date], bool]) -> date:
        cur = dt
        while not is_business_day(cur):
            cur -= timedelta(days=1)
        if cur.month != dt.month or cur.year != dt.year:
            cur = dt
            while not is_business_day(cur):
                cur += timedelta(days=1)
        return cur


BDC_REGISTRY: Registry[BusinessDayConvention] = Registry(
    "business-day convention", "business_day_convention"
)
for _conv in (
    FollowingConvention(),
    ModifiedFollowingConvention(),
    PrecedingConvention(),
    ModifiedPrecedingConvention(),
    UnadjustedConvention(),
):
    BDC_REGISTRY.register(_conv.key, _conv, _conv.description)
