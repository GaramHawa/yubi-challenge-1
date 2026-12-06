"""Exact implementations of all supported day-count conventions (Appendix A)."""

from __future__ import annotations

import calendar as py_calendar
from datetime import date
from fractions import Fraction

from bondengine.calendars.date_math import (
    add_months,
    is_last_day_of_feb,
    is_last_day_of_month,
)
from bondengine.daycount.base import DAYCOUNT_REGISTRY, DayCountConvention
from bondengine.errors import BondEngineError, ErrorCode


def _validate_order(d1: date, d2: date) -> None:
    """Validate that d1 <= d2 for day-count calculations."""
    if d2 < d1:
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="day_count",
            message=f"End date {d2.isoformat()} precedes start date {d1.isoformat()}.",
            details={"d1": d1.isoformat(), "d2": d2.isoformat()},
        )


def _thirty_360_days(y1: int, m1: int, d1_day: int, y2: int, m2: int, d2_day: int) -> int:
    """Compute 30/360 numerator days after rule adjustments."""
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2_day - d1_day)


class Act360(DayCountConvention):
    """ACT/360: actual days divided by 360."""

    key = "ACT/360"
    description = "Actual/360"

    def day_count(self, d1: date, d2: date, maturity_date: date | None = None) -> int:
        _validate_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_period: tuple[date, date] | None = None,
        frequency: int | None = None,
        maturity_date: date | None = None,
    ) -> Fraction:
        return Fraction(self.day_count(d1, d2), 360)


class Act365F(DayCountConvention):
    """ACT/365F: actual days divided by 365 (Fixed)."""

    key = "ACT/365F"
    description = "Actual/365 Fixed"

    def day_count(self, d1: date, d2: date, maturity_date: date | None = None) -> int:
        _validate_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_period: tuple[date, date] | None = None,
        frequency: int | None = None,
        maturity_date: date | None = None,
    ) -> Fraction:
        return Fraction(self.day_count(d1, d2), 365)


class ActActISDA(DayCountConvention):
    """ACT/ACT ISDA: split across calendar-year boundaries (365 non-leap, 366 leap)."""

    key = "ACT/ACT ISDA"
    description = "Actual/Actual ISDA"

    def day_count(self, d1: date, d2: date, maturity_date: date | None = None) -> int:
        _validate_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_period: tuple[date, date] | None = None,
        frequency: int | None = None,
        maturity_date: date | None = None,
    ) -> Fraction:
        _validate_order(d1, d2)
        if d1 == d2:
            return Fraction(0)
        total = Fraction(0)
        for yr in range(d1.year, d2.year + 1):
            yr_start = date(yr, 1, 1)
            yr_end = date(yr + 1, 1, 1)
            seg_start = d1 if d1 > yr_start else yr_start
            seg_end = d2 if d2 < yr_end else yr_end
            if seg_end > seg_start:
                denom = 366 if py_calendar.isleap(yr) else 365
                total += Fraction((seg_end - seg_start).days, denom)
        return total


class ActActICMA(DayCountConvention):
    """ACT/ACT ICMA: coupon-period based with quasi-coupon notional periods for stubs."""

    key = "ACT/ACT ICMA"
    description = "Actual/Actual ICMA"

    def day_count(self, d1: date, d2: date, maturity_date: date | None = None) -> int:
        _validate_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_period: tuple[date, date] | None = None,
        frequency: int | None = None,
        maturity_date: date | None = None,
    ) -> Fraction:
        _validate_order(d1, d2)
        if d1 == d2:
            return Fraction(0)
        if frequency is None or frequency <= 0 or 12 % frequency != 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="frequency",
                message="ACT/ACT ICMA requires a periodic coupon frequency (1, 2, 4, or 12).",
                details={"frequency": frequency},
            )
        step_months = 12 // frequency
        if ref_period is None:
            ref_start = add_months(d2, -step_months)
            ref_end = d2
        else:
            ref_start, ref_end = ref_period
            if ref_end <= ref_start:
                raise BondEngineError(
                    code=ErrorCode.VALIDATION_ERROR,
                    field="ref_period",
                    message="ACT/ACT ICMA reference period end must be after start.",
                )

        # Fast exact path: [d1, d2] lies inside the single reference period
        if d1 >= ref_start and d2 <= ref_end:
            if d1 == ref_start and d2 == ref_end:
                return Fraction(1, frequency)
            return Fraction((d2 - d1).days, frequency * (ref_end - ref_start).days)

        # Build quasi-coupon periods covering [d1, d2]
        periods: list[tuple[date, date]] = [(ref_start, ref_end)]
        eom_anchor = is_last_day_of_month(ref_end) and is_last_day_of_month(ref_start)

        cur_start = ref_start
        while d1 < cur_start:
            prev_start = add_months(cur_start, -step_months, end_of_month=eom_anchor, anchor_is_eom=eom_anchor)
            periods.append((prev_start, cur_start))
            cur_start = prev_start

        cur_end = ref_end
        while d2 > cur_end:
            next_end = add_months(cur_end, step_months, end_of_month=eom_anchor, anchor_is_eom=eom_anchor)
            periods.append((cur_end, next_end))
            cur_end = next_end

        total = Fraction(0)
        for p_start, p_end in periods:
            ov_start = d1 if d1 > p_start else p_start
            ov_end = d2 if d2 < p_end else p_end
            if ov_end > ov_start:
                if ov_start == p_start and ov_end == p_end:
                    total += Fraction(1, frequency)
                else:
                    total += Fraction((ov_end - ov_start).days, frequency * (p_end - p_start).days)
        return total


class Thirty360US(DayCountConvention):
    """30/360 US (NASD / Excel basis 0) with end-of-February adjustments."""

    key = "30/360 US"
    description = "30/360 US (NASD)"

    def day_count(self, d1: date, d2: date, maturity_date: date | None = None) -> int:
        _validate_order(d1, d2)
        d1_day = d1.day
        d2_day = d2.day
        if is_last_day_of_feb(d1) and is_last_day_of_feb(d2):
            d2_day = 30
        if is_last_day_of_feb(d1):
            d1_day = 30
        if d2_day == 31 and d1_day >= 30:
            d2_day = 30
        if d1_day == 31:
            d1_day = 30
        return _thirty_360_days(d1.year, d1.month, d1_day, d2.year, d2.month, d2_day)

    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_period: tuple[date, date] | None = None,
        frequency: int | None = None,
        maturity_date: date | None = None,
    ) -> Fraction:
        return Fraction(self.day_count(d1, d2), 360)


class Thirty360BondBasis(DayCountConvention):
    """30/360 Bond Basis: 30/360 US without the end-of-February rules."""

    key = "30/360 Bond Basis"
    description = "30/360 Bond Basis"

    def day_count(self, d1: date, d2: date, maturity_date: date | None = None) -> int:
        _validate_order(d1, d2)
        d1_day = d1.day
        d2_day = d2.day
        if d2_day == 31 and d1_day >= 30:
            d2_day = 30
        if d1_day == 31:
            d1_day = 30
        return _thirty_360_days(d1.year, d1.month, d1_day, d2.year, d2.month, d2_day)

    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_period: tuple[date, date] | None = None,
        frequency: int | None = None,
        maturity_date: date | None = None,
    ) -> Fraction:
        return Fraction(self.day_count(d1, d2), 360)


class ThirtyE360(DayCountConvention):
    """30E/360 (Eurobond / Excel basis 4)."""

    key = "30E/360"
    description = "30E/360 (Eurobond)"

    def day_count(self, d1: date, d2: date, maturity_date: date | None = None) -> int:
        _validate_order(d1, d2)
        d1_day = 30 if d1.day == 31 else d1.day
        d2_day = 30 if d2.day == 31 else d2.day
        return _thirty_360_days(d1.year, d1.month, d1_day, d2.year, d2.month, d2_day)

    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_period: tuple[date, date] | None = None,
        frequency: int | None = None,
        maturity_date: date | None = None,
    ) -> Fraction:
        return Fraction(self.day_count(d1, d2), 360)


class ThirtyE360ISDA(DayCountConvention):
    """30E/360 ISDA: end-of-month becomes 30 except Feb on maturity date."""

    key = "30E/360 ISDA"
    description = "30E/360 ISDA"

    def day_count(self, d1: date, d2: date, maturity_date: date | None = None) -> int:
        _validate_order(d1, d2)
        d1_day = 30 if is_last_day_of_month(d1) else d1.day
        if is_last_day_of_month(d2) and not (
            maturity_date is not None and d2 == maturity_date and d2.month == 2
        ):
            d2_day = 30
        else:
            d2_day = d2.day
        return _thirty_360_days(d1.year, d1.month, d1_day, d2.year, d2.month, d2_day)

    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_period: tuple[date, date] | None = None,
        frequency: int | None = None,
        maturity_date: date | None = None,
    ) -> Fraction:
        return Fraction(self.day_count(d1, d2, maturity_date=maturity_date), 360)


DAYCOUNT_REGISTRY.register("ACT/360", Act360(), "Actual/360")
DAYCOUNT_REGISTRY.register("ACT/365F", Act365F(), "Actual/365 Fixed")
DAYCOUNT_REGISTRY.register("ACT/ACT ISDA", ActActISDA(), "Actual/Actual ISDA")
DAYCOUNT_REGISTRY.register("ACT/ACT ICMA", ActActICMA(), "Actual/Actual ICMA")
DAYCOUNT_REGISTRY.register(
    "30/360 US",
    Thirty360US(),
    "30/360 US (NASD)",
    aliases=("30/360 US (NASD)",),
)
DAYCOUNT_REGISTRY.register("30E/360", ThirtyE360(), "30E/360 (Eurobond)")
DAYCOUNT_REGISTRY.register("30E/360 ISDA", ThirtyE360ISDA(), "30E/360 ISDA")
DAYCOUNT_REGISTRY.register("30/360 Bond Basis", Thirty360BondBasis(), "30/360 Bond Basis")
