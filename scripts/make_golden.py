"""Regenerate independent QuantLib golden test vectors (dev-only oracle, section 9.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import QuantLib as ql


def generate_quantlib_vectors() -> dict[str, Any]:
    """Generate golden day-count and fixed-bond pricing vectors directly from QuantLib."""
    cal = ql.NullCalendar()
    dc_us = ql.Thirty360(ql.Thirty360.USA)
    dc_bb = ql.Thirty360(ql.Thirty360.BondBasis)
    dc_isda = ql.ActualActual(ql.ActualActual.ISDA)

    sched = ql.Schedule(
        ql.Date(15, 2, 2020),
        ql.Date(15, 2, 2030),
        ql.Period(ql.Semiannual),
        cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    bond = ql.FixedRateBond(0, 100.0, sched, [0.0625], dc_us)
    settle = ql.Date(20, 5, 2025)
    clean = bond.cleanPrice(0.071, dc_us, ql.Compounded, ql.Semiannual, settle)
    accrued = bond.accruedAmount(settle)

    return {
        "provenance": f"QuantLib {ql.__version__} independent oracle",
        "day_counts": {
            "30_360_us_2023_02_28_to_2023_03_31": dc_us.yearFraction(
                ql.Date(28, 2, 2023), ql.Date(31, 3, 2023)
            ),
            "30_360_bb_2023_02_28_to_2023_03_31": dc_bb.yearFraction(
                ql.Date(28, 2, 2023), ql.Date(31, 3, 2023)
            ),
            "act_act_isda_2023_07_01_to_2024_07_01": dc_isda.yearFraction(
                ql.Date(1, 7, 2023), ql.Date(1, 7, 2024)
            ),
        },
        "fixed_bond": {
            "issue_date": "2020-02-15",
            "maturity_date": "2030-02-15",
            "settlement_date": "2025-05-20",
            "coupon_rate": "6.25",
            "yield_pct": "7.10",
            "frequency": 2,
            "day_count": "30/360 US",
            "clean_price": f"{clean:.10f}",
            "accrued_interest": f"{accrued:.10f}",
        },
    }


def main() -> int:
    out_path = Path(__file__).resolve().parents[1] / "tests" / "golden" / "quantlib_vectors.json"
    out_path.write_text(json.dumps(generate_quantlib_vectors(), indent=2), encoding="utf-8")
    print(f"Wrote golden vectors to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
