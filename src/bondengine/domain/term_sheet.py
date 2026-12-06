"""Immutable TermSheet domain model with strict validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from bondengine.calendars.calendar import Calendar, resolve_calendar
from bondengine.calendars.rules import BDC_REGISTRY
from bondengine.config import DEFAULT_CURRENCY, DEFAULT_SETTLEMENT_LAG_DAYS
from bondengine.daycount.base import DAYCOUNT_REGISTRY
from bondengine.domain.enums import (
    FREQUENCY_REGISTRY,
    INSTRUMENT_KIND_REGISTRY,
    AccrualAdjustment,
)
from bondengine.domain.parsers import parse_bool, parse_decimal, parse_int, parse_iso_date
from bondengine.domain.term_sheet_parts import (
    AmortizationStep,
    CouponStep,
    FloatingSpec,
    OptionExercise,
    parse_amortization,
    parse_coupon_schedule,
    parse_floating,
    parse_options,
)
from bondengine.domain.valuation_request import ValuationRequest
from bondengine.errors import BondEngineError, ErrorCode

__all__ = [
    "AmortizationStep",
    "CouponStep",
    "FloatingSpec",
    "OptionExercise",
    "TermSheet",
    "ValuationRequest",
]


@dataclass(frozen=True)
class TermSheet:
    """Immutable validated bond term sheet (DOM-1, DOM-3, DOM-4)."""

    instrument_id: str
    kind: str
    currency: str
    face_value: Decimal
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: int
    day_count: str
    business_day_convention: str
    maturity_business_day_convention: str
    calendar_spec: str | dict[str, Any] | list[Any]
    calendar: Calendar
    end_of_month: bool = False
    accrual_adjustment: str = AccrualAdjustment.UNADJUSTED.value
    redemption_pct: Decimal = Decimal("100")
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    coupon_schedule: tuple[CouponStep, ...] = ()
    amortization: tuple[AmortizationStep, ...] = ()
    equal_installments: int | None = None
    ex_coupon_days: int = 0
    floating: FloatingSpec | None = None
    options: tuple[OptionExercise, ...] = ()
    settlement_lag_days: int = DEFAULT_SETTLEMENT_LAG_DAYS

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TermSheet:
        """Parse and validate a TermSheet from a JSON-compatible dictionary."""
        if not isinstance(data, dict):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="bond",
                message="Term sheet must be a JSON object.",
            )

        raw_id = data.get("instrument_id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="instrument_id",
                message="instrument_id must be a non-empty string.",
            )
        instrument_id = raw_id.strip()

        raw_kind = data.get("kind", "fixed")
        if not isinstance(raw_kind, str):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="kind",
                message="kind must be a string.",
            )
        kind = INSTRUMENT_KIND_REGISTRY.canonical_key(raw_kind)

        raw_ccy = data.get("currency", DEFAULT_CURRENCY)
        if not isinstance(raw_ccy, str) or len(raw_ccy.strip()) != 3 or not raw_ccy.strip().isalpha():
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="currency",
                message="currency must be a 3-letter ISO 4217 code.",
                details={"value": raw_ccy},
            )
        currency = raw_ccy.strip().upper()

        face_value = parse_decimal(data.get("face_value", "100"), "face_value")
        if face_value <= 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="face_value",
                message="face_value must be strictly greater than 0.",
                details={"value": str(face_value)},
            )

        if "issue_date" not in data or data["issue_date"] in (None, ""):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="issue_date",
                message="issue_date is required.",
            )
        if "maturity_date" not in data or data["maturity_date"] in (None, ""):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="maturity_date",
                message="maturity_date is required.",
            )
        issue_date = parse_iso_date(data["issue_date"], "issue_date")
        maturity_date = parse_iso_date(data["maturity_date"], "maturity_date")
        if issue_date >= maturity_date:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="maturity_date",
                message="maturity_date must be strictly after issue_date.",
                details={"issue_date": issue_date.isoformat(), "maturity_date": maturity_date.isoformat()},
            )

        first_coupon_date: date | None = None
        if data.get("first_coupon_date") not in (None, ""):
            first_coupon_date = parse_iso_date(data["first_coupon_date"], "first_coupon_date")
            if not (issue_date < first_coupon_date < maturity_date):
                raise BondEngineError(
                    code=ErrorCode.VALIDATION_ERROR,
                    field="first_coupon_date",
                    message="first_coupon_date must lie strictly between issue_date and maturity_date.",
                )

        penultimate_coupon_date: date | None = None
        if data.get("penultimate_coupon_date") not in (None, ""):
            penultimate_coupon_date = parse_iso_date(
                data["penultimate_coupon_date"], "penultimate_coupon_date"
            )
            if not (issue_date < penultimate_coupon_date < maturity_date):
                raise BondEngineError(
                    code=ErrorCode.VALIDATION_ERROR,
                    field="penultimate_coupon_date",
                    message="penultimate_coupon_date must lie strictly between issue_date and maturity_date.",
                )

        if (
            first_coupon_date is not None
            and penultimate_coupon_date is not None
            and first_coupon_date > penultimate_coupon_date
        ):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="penultimate_coupon_date",
                message="first_coupon_date must be on or before penultimate_coupon_date.",
            )

        default_freq = 0 if kind == "zero" else 2
        raw_freq = data.get("frequency", default_freq)
        freq_int = parse_int(raw_freq, "frequency")
        frequency = FREQUENCY_REGISTRY.get(str(freq_int))
        if kind != "zero" and frequency == 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="frequency",
                message=f"frequency=0 is only allowed for zero-coupon bonds, not '{kind}'.",
            )

        coupon_rate = parse_decimal(data.get("coupon_rate", "0"), "coupon_rate")
        if coupon_rate < 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="coupon_rate",
                message="coupon_rate must be >= 0.",
                details={"value": str(coupon_rate)},
            )
        if kind == "zero" and coupon_rate != 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="coupon_rate",
                message="Zero-coupon bonds must have coupon_rate = 0.",
            )

        raw_dc = data.get("day_count", "ACT/365F")
        if not isinstance(raw_dc, str):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="day_count",
                message="day_count must be a string.",
            )
        day_count = DAYCOUNT_REGISTRY.canonical_key(raw_dc)

        raw_bdc = data.get("business_day_convention", "following")
        if not isinstance(raw_bdc, str):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="business_day_convention",
                message="business_day_convention must be a string.",
            )
        bdc = BDC_REGISTRY.canonical_key(raw_bdc)

        raw_mat_bdc = data.get("maturity_business_day_convention", bdc)
        if not isinstance(raw_mat_bdc, str):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="maturity_business_day_convention",
                message="maturity_business_day_convention must be a string.",
            )
        mat_bdc = BDC_REGISTRY.canonical_key(raw_mat_bdc)

        cal_spec = data.get("calendar", "sample-weekends-only")
        calendar = resolve_calendar(cal_spec)
        end_of_month = parse_bool(data.get("end_of_month", False), "end_of_month")

        raw_acc_adj = str(data.get("accrual_adjustment", "unadjusted"))
        if raw_acc_adj not in ("unadjusted", "adjusted"):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="accrual_adjustment",
                message="accrual_adjustment must be 'unadjusted' or 'adjusted'.",
            )

        redemption_pct = parse_decimal(data.get("redemption_pct", "100"), "redemption_pct")
        if redemption_pct <= 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="redemption_pct",
                message="redemption_pct must be strictly greater than 0.",
            )

        coupon_schedule = parse_coupon_schedule(data.get("coupon_schedule"), kind)
        amort_steps, equal_inst = parse_amortization(
            data.get("amortization"), data.get("equal_installments"), kind, issue_date, maturity_date
        )

        ex_coupon_days = parse_int(data.get("ex_coupon_days", 0), "ex_coupon_days")
        if ex_coupon_days < 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="ex_coupon_days",
                message="ex_coupon_days must be >= 0.",
            )

        floating = parse_floating(data.get("floating"), kind)
        options = parse_options(data.get("options"), issue_date, maturity_date)

        settlement_lag_days = parse_int(
            data.get("settlement_lag_days", DEFAULT_SETTLEMENT_LAG_DAYS),
            "settlement_lag_days",
        )
        if settlement_lag_days < 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="settlement_lag_days",
                message="settlement_lag_days must be >= 0.",
            )

        return cls(
            instrument_id=instrument_id,
            kind=kind,
            currency=currency,
            face_value=face_value,
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            frequency=frequency,
            day_count=day_count,
            business_day_convention=bdc,
            maturity_business_day_convention=mat_bdc,
            calendar_spec=cal_spec,
            calendar=calendar,
            end_of_month=end_of_month,
            accrual_adjustment=raw_acc_adj,
            redemption_pct=redemption_pct,
            first_coupon_date=first_coupon_date,
            penultimate_coupon_date=penultimate_coupon_date,
            coupon_schedule=coupon_schedule,
            amortization=amort_steps,
            equal_installments=equal_inst,
            ex_coupon_days=ex_coupon_days,
            floating=floating,
            options=options,
            settlement_lag_days=settlement_lag_days,
        )
