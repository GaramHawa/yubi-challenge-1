"""Golden tests verifying Appendix C pricing vectors and QuantLib oracle parity."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bondengine.daycount import DAYCOUNT_REGISTRY
from bondengine.domain import TermSheet, ValuationRequest
from bondengine.pricing import price_bond_reference


def test_appendix_c_2yr_annual_10pct_par_and_12pct() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "APPX-2Y",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2024-01-01",
            "maturity_date": "2026-01-01",
            "coupon_rate": "10",
            "frequency": 1,
            "day_count": "ACT/ACT ICMA",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    res_par = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2024-01-01", "mode": "price_from_yield", "yield_pct": "10"}, bond
        ),
    )
    assert abs(res_par.clean_price - Decimal("100")) < Decimal("1e-15")

    res_12 = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2024-01-01", "mode": "price_from_yield", "yield_pct": "12"}, bond
        ),
    )
    expected = Decimal("10") / Decimal("1.12") + Decimal("110") / (Decimal("1.12") ** 2)
    assert abs(res_12.clean_price - expected) < Decimal("1e-15")
    assert abs(res_12.clean_price - Decimal("96.619898")) < Decimal("1e-6")


def test_appendix_c_5yr_zero_coupon() -> None:
    bond = TermSheet.from_dict(
        {
            "instrument_id": "APPX-5Y-ZERO",
            "kind": "zero",
            "face_value": "100",
            "issue_date": "2024-01-01",
            "maturity_date": "2029-01-01",
            "day_count": "30/360 US",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    res = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2024-01-01", "mode": "price_from_yield", "yield_pct": "8"}, bond
        ),
    )
    expected = Decimal("100") / (Decimal("1.08") ** 5)
    assert abs(res.clean_price - expected) < Decimal("1e-12")
    assert abs(res.clean_price - Decimal("68.058320")) < Decimal("1e-6")


def test_appendix_c_excel_price_and_yield() -> None:
    # Excel PRICE(2008-02-15, 2017-11-15, 5.75%, 6.50%, 100, 2, basis 0) = 94.63436162
    bond_p = TermSheet.from_dict(
        {
            "instrument_id": "EXCEL-PRICE",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2007-11-15",
            "maturity_date": "2017-11-15",
            "coupon_rate": "5.75",
            "frequency": 2,
            "day_count": "30/360 US",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    res_p = price_bond_reference(
        bond_p,
        ValuationRequest.from_dict(
            {"settlement_date": "2008-02-15", "mode": "price_from_yield", "yield_pct": "6.50"}, bond_p
        ),
    )
    assert abs(res_p.clean_price - Decimal("94.63436162")) < Decimal("1e-8")

    # Excel YIELD(2008-02-15, 2016-11-15, 5.75%, 95.04287, 100, 2, basis 0) = 6.5%
    bond_y = TermSheet.from_dict(
        {
            "instrument_id": "EXCEL-YIELD",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2007-11-15",
            "maturity_date": "2016-11-15",
            "coupon_rate": "5.75",
            "frequency": 2,
            "day_count": "30/360 US",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    res_y = price_bond_reference(
        bond_y,
        ValuationRequest.from_dict(
            {"settlement_date": "2008-02-15", "mode": "yield_from_clean", "clean_price": "95.04287"},
            bond_y,
        ),
    )
    assert res_y.yield_pct is not None
    assert abs(res_y.yield_pct - Decimal("6.50")) < Decimal("1e-4")


def test_appendix_c_excel_duration_and_accrued() -> None:
    # Excel DURATION(2008-01-01, 2016-01-01, 8%, 9%, 2, basis 1) approx 5.993775 and MDURATION 5.73567
    bond_d = TermSheet.from_dict(
        {
            "instrument_id": "EXCEL-DUR",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2008-01-01",
            "maturity_date": "2016-01-01",
            "coupon_rate": "8.0",
            "frequency": 2,
            "day_count": "ACT/ACT ICMA",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    res_d = price_bond_reference(
        bond_d,
        ValuationRequest.from_dict(
            {"settlement_date": "2008-01-01", "mode": "price_from_yield", "yield_pct": "9.0"}, bond_d
        ),
    )
    assert res_d.risk is not None
    assert abs(res_d.risk.macaulay_duration - Decimal("5.993775")) < Decimal("1e-5")
    assert abs(res_d.risk.modified_duration - Decimal("5.73567")) < Decimal("1e-5")

    # Accrued interest, issue 2008-03-01, settlement 2008-05-01, 10% coupon, par 1000, 30/360 US -> 16.666667
    bond_acc = TermSheet.from_dict(
        {
            "instrument_id": "ACC-1000",
            "kind": "fixed",
            "face_value": "1000",
            "issue_date": "2008-03-01",
            "maturity_date": "2010-03-01",
            "coupon_rate": "10",
            "frequency": 2,
            "day_count": "30/360 US",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    res_acc = price_bond_reference(
        bond_acc,
        ValuationRequest.from_dict(
            {"settlement_date": "2008-05-01", "mode": "price_from_yield", "yield_pct": "10"}, bond_acc
        ),
    )
    # Per 100 outstanding is 1.666667; per 1000 face is 16.666667
    accrued_notional = res_acc.accrued_interest * Decimal("10")
    assert abs(accrued_notional - Decimal("16.66666667")) < Decimal("1e-6")


def test_quantlib_pricing_oracle_parity() -> None:
    ql = pytest.importorskip("QuantLib")
    bond = TermSheet.from_dict(
        {
            "instrument_id": "QL-VERIFY",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2020-02-15",
            "maturity_date": "2030-02-15",
            "coupon_rate": "6.25",
            "frequency": 2,
            "day_count": "30/360 US",
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    res = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": "2025-05-20", "mode": "price_from_yield", "yield_pct": "7.10"}, bond
        ),
    )
    ql_cal = ql.NullCalendar()
    ql_sched = ql.Schedule(
        ql.Date(15, 2, 2020),
        ql.Date(15, 2, 2030),
        ql.Period(ql.Semiannual),
        ql_cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [0.0625], ql.Thirty360(ql.Thirty360.USA))
    ql_clean = ql_bond.cleanPrice(0.071, ql.Thirty360(ql.Thirty360.USA), ql.Compounded, ql.Semiannual, ql.Date(20, 5, 2025))
    ql_acc = ql_bond.accruedAmount(ql.Date(20, 5, 2025))
    assert abs(float(res.clean_price) - ql_clean) < 1e-8
    assert abs(float(res.accrued_interest) - ql_acc) < 1e-10


def test_saved_quantlib_golden_vectors_file() -> None:
    vec_path = Path(__file__).resolve().parent / "quantlib_vectors.json"
    data = json.loads(vec_path.read_text(encoding="utf-8"))
    assert "QuantLib" in data["provenance"]

    us_dc = DAYCOUNT_REGISTRY.get("30/360 US")
    assert abs(float(us_dc.year_fraction(date(2023, 2, 28), date(2023, 3, 31))) - data["day_counts"]["30_360_us_2023_02_28_to_2023_03_31"]) < 1e-12

    fb = data["fixed_bond"]
    bond = TermSheet.from_dict(
        {
            "instrument_id": "QL-SAVED",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": fb["issue_date"],
            "maturity_date": fb["maturity_date"],
            "coupon_rate": fb["coupon_rate"],
            "frequency": fb["frequency"],
            "day_count": fb["day_count"],
            "business_day_convention": "unadjusted",
            "maturity_business_day_convention": "unadjusted",
        }
    )
    res = price_bond_reference(
        bond,
        ValuationRequest.from_dict(
            {"settlement_date": fb["settlement_date"], "mode": "price_from_yield", "yield_pct": fb["yield_pct"]},
            bond,
        ),
    )
    assert abs(res.clean_price - Decimal(fb["clean_price"])) < Decimal("1e-8")
    assert abs(res.accrued_interest - Decimal(fb["accrued_interest"])) < Decimal("1e-8")
