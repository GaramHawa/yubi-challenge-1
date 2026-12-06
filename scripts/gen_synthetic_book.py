"""Seeded N-bond synthetic portfolio generator for benchmarks and stress tests."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np


def generate_synthetic_book(n: int, seed: int = 20260618) -> list[dict[str, Any]]:
    """Generate `n` deterministic valid bond + valuation request items using PCG64(seed)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    kinds = ("fixed", "fixed", "fixed", "zero", "step_up", "amortizing")
    freqs = (1, 2, 4)
    day_counts = ("ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA", "30/360 US", "30E/360")
    bdcs = ("following", "modified_following", "preceding")

    base_issue = date(2021, 1, 15)
    settle_base = date(2026, 6, 18)

    kind_idx = rng.integers(0, len(kinds), size=n)
    freq_idx = rng.integers(0, len(freqs), size=n)
    dc_idx = rng.integers(0, len(day_counts), size=n)
    bdc_idx = rng.integers(0, len(bdcs), size=n)
    issue_offsets = rng.integers(0, 720, size=n)
    tenor_years = rng.integers(2, 16, size=n)
    coupons = rng.integers(400, 1150, size=n)
    yields = rng.integers(350, 1200, size=n)
    mode_choice = rng.integers(0, 10, size=n)  # 80% price_from_yield, 20% yield_from_clean

    items: list[dict[str, Any]] = []
    for i in range(n):
        k = kinds[int(kind_idx[i])]
        f = 0 if k == "zero" else freqs[int(freq_idx[i])]
        dc = day_counts[int(dc_idx[i])]
        bdc = bdcs[int(bdc_idx[i])]
        iss = base_issue + timedelta(days=int(issue_offsets[i]))
        mat = date(iss.year + int(tenor_years[i]), iss.month, min(iss.day, 28))
        if mat <= settle_base + timedelta(days=90):
            mat = date(settle_base.year + 3, iss.month, min(iss.day, 28))
        cpn = f"{int(coupons[i]) / 100:.2f}" if k != "zero" else "0"

        bond: dict[str, Any] = {
            "instrument_id": f"SYN-{i:07d}",
            "kind": k,
            "currency": "INR",
            "face_value": "100",
            "issue_date": iss.isoformat(),
            "maturity_date": mat.isoformat(),
            "coupon_rate": cpn,
            "frequency": f,
            "day_count": dc,
            "business_day_convention": bdc,
            "maturity_business_day_convention": "preceding",
            "calendar": "sample-weekends-only",
            "end_of_month": False,
        }
        if k == "step_up":
            mid = iss + timedelta(days=(mat - iss).days // 2)
            bond["coupon_schedule"] = [
                {"from_date": iss.isoformat(), "rate": cpn},
                {"from_date": mid.isoformat(), "rate": f"{int(coupons[i]) / 100 + 1.0:.2f}"},
            ]
        elif k == "amortizing":
            bond["equal_installments"] = min(4, int(tenor_years[i]) * f)

        if int(mode_choice[i]) < 8:
            val: dict[str, Any] = {
                "settlement_date": settle_base.isoformat(),
                "mode": "price_from_yield",
                "yield_pct": f"{int(yields[i]) / 100:.2f}",
                "compounding": "street",
            }
        else:
            val = {
                "settlement_date": settle_base.isoformat(),
                "mode": "yield_from_clean",
                "clean_price": f"{96.0 + (i % 8):.2f}",
                "compounding": "street",
            }
        items.append({"bond": bond, "valuation": val})

    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate N synthetic bonds JSON.")
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260618)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    items = generate_synthetic_book(args.count, seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(items), encoding="utf-8")
    print(f"Wrote {len(items)} synthetic bonds to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
