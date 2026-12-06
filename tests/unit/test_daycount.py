"""Unit and oracle tests for day-count conventions (Appendix A, Appendix C, DCF-2)."""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pytest

from bondengine.daycount import DAYCOUNT_REGISTRY, year_fraction_vec


def test_appendix_c_daycount_vectors() -> None:
    # ACT/360, 2024-01-01 to 2024-07-01: 182 days, fraction 182/360
    act360 = DAYCOUNT_REGISTRY.get("ACT/360")
    assert act360.day_count(date(2024, 1, 1), date(2024, 7, 1)) == 182
    assert act360.year_fraction(date(2024, 1, 1), date(2024, 7, 1)) == Fraction(182, 360)

    # 30/360 US, 2024-01-31 to 2024-03-31: 60 days
    us360 = DAYCOUNT_REGISTRY.get("30/360 US")
    assert us360.day_count(date(2024, 1, 31), date(2024, 3, 31)) == 60

    # 30/360 US vs 30/360 Bond Basis on 2023-02-28 to 2023-03-31: 30 vs 33 days
    bond360 = DAYCOUNT_REGISTRY.get("30/360 Bond Basis")
    assert us360.day_count(date(2023, 2, 28), date(2023, 3, 31)) == 30
    assert bond360.day_count(date(2023, 2, 28), date(2023, 3, 31)) == 33

    # 30E/360, 2024-01-30 to 2024-03-31: 60 days
    e360 = DAYCOUNT_REGISTRY.get("30E/360")
    assert e360.day_count(date(2024, 1, 30), date(2024, 3, 31)) == 60

    # ACT/ACT ISDA, 2023-07-01 to 2024-07-01: 184/365 + 182/366
    isda = DAYCOUNT_REGISTRY.get("ACT/ACT ISDA")
    assert isda.year_fraction(date(2023, 7, 1), date(2024, 7, 1)) == Fraction(184, 365) + Fraction(
        182, 366
    )

    # ACT/365F, 2024-01-01 to 2025-01-01: 366/365
    act365f = DAYCOUNT_REGISTRY.get("ACT/365F")
    assert act365f.year_fraction(date(2024, 1, 1), date(2025, 1, 1)) == Fraction(366, 365)


def test_act_act_icma_regular_and_stubs() -> None:
    icma = DAYCOUNT_REGISTRY.get("ACT/ACT ICMA")
    # Regular semi-annual period
    assert icma.year_fraction(
        date(2024, 3, 15),
        date(2024, 9, 15),
        ref_period=(date(2024, 3, 15), date(2024, 9, 15)),
        frequency=2,
    ) == Fraction(1, 2)

    # Short stub inside notional period
    short_frac = icma.year_fraction(
        date(2024, 5, 15),
        date(2024, 9, 15),
        ref_period=(date(2024, 3, 15), date(2024, 9, 15)),
        frequency=2,
    )
    assert short_frac == Fraction((date(2024, 9, 15) - date(2024, 5, 15)).days, 2 * 184)

    # Long first stub spanning two quasi-periods: 2024-01-15 to 2024-09-15 with ref (2024-03-15, 2024-09-15)
    long_frac = icma.year_fraction(
        date(2024, 1, 15),
        date(2024, 9, 15),
        ref_period=(date(2024, 3, 15), date(2024, 9, 15)),
        frequency=2,
    )
    # Part 1: 2024-01-15..2024-03-15 inside quasi (2023-09-15, 2024-03-15) of 182 days (leap Feb 2024)
    # Part 2: full period 2024-03-15..2024-09-15 = 1/2
    expected = Fraction((date(2024, 3, 15) - date(2024, 1, 15)).days, 2 * 182) + Fraction(1, 2)
    assert long_frac == expected


def test_quantlib_oracle_parity() -> None:
    ql = pytest.importorskip("QuantLib")
    pairs = [
        (date(2023, 2, 28), date(2023, 3, 31)),
        (date(2024, 1, 31), date(2024, 3, 31)),
        (date(2024, 2, 29), date(2025, 2, 28)),
        (date(2023, 7, 1), date(2024, 7, 1)),
        (date(2024, 1, 1), date(2025, 1, 1)),
    ]
    ql_map = {
        "ACT/360": ql.Actual360(),
        "ACT/365F": ql.Actual365Fixed(),
        "ACT/ACT ISDA": ql.ActualActual(ql.ActualActual.ISDA),
        "30/360 US": ql.Thirty360(ql.Thirty360.USA),
        "30/360 Bond Basis": ql.Thirty360(ql.Thirty360.BondBasis),
        "30E/360": ql.Thirty360(ql.Thirty360.European),
    }
    for key, ql_dc in ql_map.items():
        conv = DAYCOUNT_REGISTRY.get(key)
        for d1, d2 in pairs:
            q1 = ql.Date(d1.day, d1.month, d1.year)
            q2 = ql.Date(d2.day, d2.month, d2.year)
            ours = float(conv.year_fraction(d1, d2))
            theirs = ql_dc.yearFraction(q1, q2)
            assert abs(ours - theirs) < 1e-12, f"{key} mismatch on {d1}..{d2}: {ours} vs {theirs}"


def test_vectorized_daycount_parity() -> None:
    rng = np.random.default_rng(99)
    base = date(2020, 1, 1)
    starts = [base + timedelta(days=int(x)) for x in rng.integers(0, 1000, size=200)]
    ends = [s + timedelta(days=int(x)) for s, x in zip(starts, rng.integers(0, 800, size=200), strict=True)]
    a1 = np.array([d.isoformat() for d in starts], dtype="datetime64[D]")
    a2 = np.array([d.isoformat() for d in ends], dtype="datetime64[D]")

    for key in ("ACT/360", "ACT/365F", "ACT/ACT ISDA", "30/360 US", "30/360 Bond Basis", "30E/360", "30E/360 ISDA"):
        conv = DAYCOUNT_REGISTRY.get(key)
        vec = year_fraction_vec(a1, a2, key)
        for i, (d1, d2) in enumerate(zip(starts, ends, strict=True)):
            assert abs(vec[i] - float(conv.year_fraction(d1, d2))) < 1e-13
