"""Thread-safe transparent schedule cache keyed by canonical term-sheet + calendar SHA-256 (SCH-6)."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from bondengine.domain.results import CashflowTable
from bondengine.domain.term_sheet import TermSheet


def canonical_term_sheet_hash(bond: TermSheet) -> str:
    """Compute SHA-256 over canonical TermSheet fields and resolved calendar content."""
    payload: dict[str, Any] = {
        "instrument_id": bond.instrument_id,
        "kind": bond.kind,
        "currency": bond.currency,
        "face_value": str(bond.face_value),
        "issue_date": bond.issue_date.isoformat(),
        "maturity_date": bond.maturity_date.isoformat(),
        "coupon_rate": str(bond.coupon_rate),
        "frequency": bond.frequency,
        "day_count": bond.day_count,
        "business_day_convention": bond.business_day_convention,
        "maturity_business_day_convention": bond.maturity_business_day_convention,
        "calendar": bond.calendar.to_canonical_dict(),
        "end_of_month": bond.end_of_month,
        "accrual_adjustment": bond.accrual_adjustment,
        "redemption_pct": str(bond.redemption_pct),
        "first_coupon_date": bond.first_coupon_date.isoformat() if bond.first_coupon_date else None,
        "penultimate_coupon_date": (
            bond.penultimate_coupon_date.isoformat() if bond.penultimate_coupon_date else None
        ),
        "coupon_schedule": [
            {"from_date": s.from_date.isoformat(), "rate": str(s.rate)}
            for s in bond.coupon_schedule
        ],
        "amortization": [
            {"date": a.pay_date.isoformat(), "pct_of_original_face": str(a.pct_of_original_face)}
            for a in bond.amortization
        ],
        "equal_installments": bond.equal_installments,
        "ex_coupon_days": bond.ex_coupon_days,
        "floating": (
            {
                "index": bond.floating.index,
                "spread_bps": str(bond.floating.spread_bps),
                "floor": str(bond.floating.floor) if bond.floating.floor is not None else None,
                "cap": str(bond.floating.cap) if bond.floating.cap is not None else None,
                "fixing_lag_days": bond.floating.fixing_lag_days,
            }
            if bond.floating is not None
            else None
        ),
        "options": [
            {
                "type": o.option_type,
                "date": o.exercise_date.isoformat(),
                "price": str(o.exercise_price),
            }
            for o in bond.options
        ],
        "settlement_lag_days": bond.settlement_lag_days,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ScheduleCache:
    """Thread-safe LRU-bounded schedule cache with transparent enable/disable flag."""

    def __init__(self, max_entries: int = 16384) -> None:
        self._max_entries = max_entries
        self._lock = threading.RLock()
        self._store: dict[str, CashflowTable] = {}
        self.enabled: bool = True

    def get(self, key: str) -> CashflowTable | None:
        """Retrieve cached CashflowTable if cache is enabled."""
        if not self.enabled:
            return None
        with self._lock:
            return self._store.get(key)

    def put(self, key: str, table: CashflowTable) -> None:
        """Store CashflowTable if cache is enabled."""
        if not self.enabled:
            return
        with self._lock:
            if key in self._store:
                return
            if len(self._store) >= self._max_entries:
                # Evict oldest inserted key deterministically (dict insertion order)
                oldest_key = next(iter(self._store))
                del self._store[oldest_key]
            self._store[key] = table

    def clear(self) -> None:
        """Remove all cached schedules."""
        with self._lock:
            self._store.clear()

    def size(self) -> int:
        """Return number of cached schedules."""
        with self._lock:
            return len(self._store)


DEFAULT_SCHEDULE_CACHE = ScheduleCache()
