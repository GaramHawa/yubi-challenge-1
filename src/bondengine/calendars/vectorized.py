"""Vectorised NumPy business-day date adjustment (CAL-5)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from bondengine.calendars.calendar import Calendar
from bondengine.calendars.rules import BDC_REGISTRY


def _build_busdaycal(cal: Calendar) -> np.busdaycalendar:
    """Build a NumPy busdaycalendar matching `Calendar`."""
    weekmask = "".join("0" if i in cal.weekend_days else "1" for i in range(7))
    hols = np.array(sorted(h.isoformat() for h in cal.holidays), dtype="datetime64[D]")
    return np.busdaycalendar(weekmask=weekmask, holidays=hols)


def adjust_dates_vec(
    dates: NDArray[np.datetime64],
    rule: str,
    calendar: Calendar,
) -> NDArray[np.datetime64]:
    """Vectorised business-day adjustment matching scalar `Calendar.adjust`."""
    canon = BDC_REGISTRY.canonical_key(rule)
    arr = np.asarray(dates, dtype="datetime64[D]")
    if canon == "unadjusted" or arr.size == 0:
        return arr.copy()

    bdc = _build_busdaycal(calendar)
    if canon == "following":
        return np.busday_offset(arr, 0, roll="forward", busdaycal=bdc)
    if canon == "preceding":
        return np.busday_offset(arr, 0, roll="backward", busdaycal=bdc)
    if canon == "modified_following":
        fwd = np.busday_offset(arr, 0, roll="forward", busdaycal=bdc)
        crossed = fwd.astype("datetime64[M]") != arr.astype("datetime64[M]")
        if np.any(crossed):
            bwd = np.busday_offset(arr[crossed], 0, roll="backward", busdaycal=bdc)
            fwd[crossed] = bwd
        return fwd
    if canon == "modified_preceding":
        bwd = np.busday_offset(arr, 0, roll="backward", busdaycal=bdc)
        crossed = bwd.astype("datetime64[M]") != arr.astype("datetime64[M]")
        if np.any(crossed):
            fwd = np.busday_offset(arr[crossed], 0, roll="forward", busdaycal=bdc)
            bwd[crossed] = fwd
        return bwd

    # Fallback for custom registered conventions: scalar loop
    out = np.empty_like(arr)
    for idx, val in np.ndenumerate(arr):
        py_date = val.astype(object)
        out[idx] = np.datetime64(calendar.adjust(py_date, canon), "D")
    return out
