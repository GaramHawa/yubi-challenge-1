"""Vectorised NumPy day-count year-fraction computations (DCF-2)."""

from __future__ import annotations

from datetime import date
from typing import cast

import numpy as np
from numpy.typing import NDArray

from bondengine.daycount.base import DAYCOUNT_REGISTRY


def _extract_ymd(
    dates: NDArray[np.datetime64],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Extract integer year, month, day arrays from `datetime64[D]` array."""
    arr = np.asarray(dates, dtype="datetime64[D]")
    years_dt = arr.astype("datetime64[Y]")
    months_dt = arr.astype("datetime64[M]")
    years = years_dt.astype(np.int64) + 1970
    months = (months_dt - years_dt.astype("datetime64[M]")).astype(np.int64) + 1
    days = (arr - months_dt.astype("datetime64[D]")).astype(np.int64) + 1
    return years, months, days


def _is_leap_year(years: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Return boolean mask of leap years."""
    res = ((years % 4 == 0) & (years % 100 != 0)) | (years % 400 == 0)
    return cast(NDArray[np.bool_], np.asarray(res, dtype=np.bool_))


def _is_last_day_of_feb(
    years: NDArray[np.int64], months: NDArray[np.int64], days: NDArray[np.int64]
) -> NDArray[np.bool_]:
    """Return boolean mask of dates falling on the last day of February."""
    feb_len = np.where(_is_leap_year(years), 29, 28)
    return cast(NDArray[np.bool_], np.asarray((months == 2) & (days == feb_len), dtype=np.bool_))


def _is_last_day_of_month(
    years: NDArray[np.int64], months: NDArray[np.int64], days: NDArray[np.int64]
) -> NDArray[np.bool_]:
    """Return boolean mask of dates falling on the last day of their month."""
    month_lens = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int64)
    lens = month_lens[months]
    lens = np.where((months == 2) & _is_leap_year(years), 29, lens)
    return cast(NDArray[np.bool_], np.asarray(days == lens, dtype=np.bool_))


def _to_py_date(arr: NDArray[np.datetime64], idx: tuple[int, ...]) -> date:
    """Convert a single `datetime64[D]` element at `idx` to a Python `date`."""
    return cast(date, arr[idx].item())


def year_fraction_vec(
    d1: NDArray[np.datetime64],
    d2: NDArray[np.datetime64],
    convention: str,
    ref_start: NDArray[np.datetime64] | None = None,
    ref_end: NDArray[np.datetime64] | None = None,
    frequency: NDArray[np.int64] | int | None = None,
    maturity_date: NDArray[np.datetime64] | None = None,
) -> NDArray[np.float64]:
    """Vectorised year fraction returning `float64` arrays matching scalar day counts."""
    canon = DAYCOUNT_REGISTRY.canonical_key(convention)
    a1 = np.asarray(d1, dtype="datetime64[D]")
    a2 = np.asarray(d2, dtype="datetime64[D]")
    actual_days = (a2 - a1).astype(np.int64)

    if canon == "ACT/360":
        return cast(NDArray[np.float64], np.asarray(actual_days / 360.0, dtype=np.float64))
    if canon == "ACT/365F":
        return cast(NDArray[np.float64], np.asarray(actual_days / 365.0, dtype=np.float64))
    if canon == "30/360 US":
        y1, m1, day1 = _extract_ymd(a1)
        y2, m2, day2 = _extract_ymd(a2)
        feb1 = _is_last_day_of_feb(y1, m1, day1)
        feb2 = _is_last_day_of_feb(y2, m2, day2)
        day2 = np.where(feb1 & feb2, 30, day2)
        day1 = np.where(feb1, 30, day1)
        day2 = np.where((day2 == 31) & (day1 >= 30), 30, day2)
        day1 = np.where(day1 == 31, 30, day1)
        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)
        return cast(NDArray[np.float64], np.asarray(days / 360.0, dtype=np.float64))
    if canon == "30/360 Bond Basis":
        y1, m1, day1 = _extract_ymd(a1)
        y2, m2, day2 = _extract_ymd(a2)
        day2 = np.where((day2 == 31) & (day1 >= 30), 30, day2)
        day1 = np.where(day1 == 31, 30, day1)
        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)
        return cast(NDArray[np.float64], np.asarray(days / 360.0, dtype=np.float64))
    if canon == "30E/360":
        y1, m1, day1 = _extract_ymd(a1)
        y2, m2, day2 = _extract_ymd(a2)
        day1 = np.where(day1 == 31, 30, day1)
        day2 = np.where(day2 == 31, 30, day2)
        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)
        return cast(NDArray[np.float64], np.asarray(days / 360.0, dtype=np.float64))
    if canon == "30E/360 ISDA":
        y1, m1, day1 = _extract_ymd(a1)
        y2, m2, day2 = _extract_ymd(a2)
        day1 = np.where(_is_last_day_of_month(y1, m1, day1), 30, day1)
        eom2 = _is_last_day_of_month(y2, m2, day2)
        if maturity_date is not None:
            mat = np.asarray(maturity_date, dtype="datetime64[D]")
            skip = (a2 == mat) & (m2 == 2)
            eom2 = eom2 & ~skip
        day2 = np.where(eom2, 30, day2)
        days = 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)
        return cast(NDArray[np.float64], np.asarray(days / 360.0, dtype=np.float64))
    if canon == "ACT/ACT ISDA":
        y1, _, _ = _extract_ymd(a1)
        y2, _, _ = _extract_ymd(a2)
        same_year = y1 == y2
        denom1 = np.where(_is_leap_year(y1), 366.0, 365.0)
        res = np.zeros(a1.shape, dtype=np.float64)
        if np.any(same_year):
            res = np.where(same_year, actual_days / denom1, res)
        if np.any(~same_year):
            conv = DAYCOUNT_REGISTRY.get(canon)
            for idx in np.ndindex(a1.shape):
                if not same_year[idx]:
                    res[idx] = float(conv.year_fraction(_to_py_date(a1, idx), _to_py_date(a2, idx)))
        return cast(NDArray[np.float64], np.asarray(res, dtype=np.float64))
    if canon == "ACT/ACT ICMA" and ref_start is not None and ref_end is not None and frequency is not None:
        rs = np.asarray(ref_start, dtype="datetime64[D]")
        re_ = np.asarray(ref_end, dtype="datetime64[D]")
        freq_arr = np.asarray(frequency, dtype=np.float64)
        inside = (a1 >= rs) & (a2 <= re_)
        full = (a1 == rs) & (a2 == re_)
        ref_days = (re_ - rs).astype(np.float64)
        res = np.where(full, 1.0 / freq_arr, actual_days / (freq_arr * ref_days))
        if np.any(~inside):
            conv = DAYCOUNT_REGISTRY.get(canon)
            for idx in np.ndindex(a1.shape):
                if not inside[idx]:
                    f_val = int(freq_arr[idx]) if freq_arr.ndim > 0 else int(freq_arr)
                    res[idx] = float(
                        conv.year_fraction(
                            _to_py_date(a1, idx),
                            _to_py_date(a2, idx),
                            ref_period=(_to_py_date(rs, idx), _to_py_date(re_, idx)),
                            frequency=f_val,
                        )
                    )
        return cast(NDArray[np.float64], np.asarray(res, dtype=np.float64))

    conv = DAYCOUNT_REGISTRY.get(canon)
    out = np.empty(a1.shape, dtype=np.float64)
    for idx in np.ndindex(a1.shape):
        out[idx] = float(conv.year_fraction(_to_py_date(a1, idx), _to_py_date(a2, idx)))
    return out
