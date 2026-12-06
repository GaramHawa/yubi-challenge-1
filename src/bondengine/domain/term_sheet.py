"""Immutable TermSheet and ValuationRequest domain models with strict validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from bondengine.calendars.calendar import Calendar, resolve_calendar
from bondengine.calendars.rules import BDC_REGISTRY
from bondengine.config import (
    DEFAULT_CURRENCY,
    DEFAULT_FINAL_PERIOD_SIMPLE_INTEREST,
    DEFAULT_SETTLEMENT_LAG_DAYS,
)
from bondengine.daycount.base import DAYCOUNT_REGISTRY
from bondengine.domain.enums import (
    COMPOUNDING_REGISTRY,
    FREQUENCY_REGISTRY,
    INSTRUMENT_KIND_REGISTRY,
    AccrualAdjustment,
    PricingMode,
)
from bondengine.domain.parsers import parse_bool, parse_decimal, parse_int, parse_iso_date
from bondengine.errors import BondEngineError, ErrorCode


@dataclass(frozen=True)
class CouponStep:
    """Step-up coupon schedule entry."""

    from_date: date
    rate: Decimal


@dataclass(frozen=True)
class AmortizationStep:
    """Explicit principal amortization schedule entry."""

    pay_date: date
    pct_of_original_face: Decimal


@dataclass(frozen=True)
class OptionExercise:
    """Call or put exercise schedule entry [P1]."""

    option_type: str
    exercise_date: date
    exercise_price: Decimal


@dataclass(frozen=True)
class FloatingSpec:
    """Floating-rate coupon specification [P1]."""

    index: str
    spread_bps: Decimal
    floor: Decimal | None = None
    cap: Decimal | None = None
    fixing_lag_days: int = 2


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

        coupon_schedule = _parse_coupon_schedule(data.get("coupon_schedule"), kind)
        amort_steps, equal_inst = _parse_amortization(
            data.get("amortization"), data.get("equal_installments"), kind, issue_date, maturity_date
        )

        ex_coupon_days = parse_int(data.get("ex_coupon_days", 0), "ex_coupon_days")
        if ex_coupon_days < 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="ex_coupon_days",
                message="ex_coupon_days must be >= 0.",
            )

        floating = _parse_floating(data.get("floating"), kind)
        options = _parse_options(data.get("options"), issue_date, maturity_date)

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


def _parse_coupon_schedule(raw: Any, kind: str) -> tuple[CouponStep, ...]:
    """Parse and validate step-up coupon schedule."""
    if raw is None:
        if kind == "step_up":
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="coupon_schedule",
                message="step_up bonds require a non-empty coupon_schedule.",
            )
        return ()
    if not isinstance(raw, list) or not raw:
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="coupon_schedule",
            message="coupon_schedule must be a non-empty list of {from_date, rate}.",
        )
    steps: list[CouponStep] = []
    prev_dt: date | None = None
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"coupon_schedule[{idx}]",
                message="Each coupon_schedule item must be an object.",
            )
        dt = parse_iso_date(entry.get("from_date"), f"coupon_schedule[{idx}].from_date")
        rate = parse_decimal(entry.get("rate"), f"coupon_schedule[{idx}].rate")
        if rate < 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"coupon_schedule[{idx}].rate",
                message="Step-up coupon rate must be >= 0.",
            )
        if prev_dt is not None and dt <= prev_dt:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"coupon_schedule[{idx}].from_date",
                message="coupon_schedule dates must be strictly increasing.",
            )
        prev_dt = dt
        steps.append(CouponStep(from_date=dt, rate=rate))
    return tuple(steps)


def _parse_amortization(
    raw_amort: Any,
    raw_equal: Any,
    kind: str,
    issue_date: date,
    maturity_date: date,
) -> tuple[tuple[AmortizationStep, ...], int | None]:
    """Parse and validate amortization schedule or equal installments."""
    if raw_amort is None and raw_equal is None:
        if kind == "amortizing":
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="amortization",
                message="amortizing bonds require amortization schedule or equal_installments.",
            )
        return (), None

    if isinstance(raw_amort, dict) and "equal_installments" in raw_amort:
        raw_equal = raw_amort["equal_installments"]
        raw_amort = None

    if raw_equal is not None:
        n_inst = parse_int(raw_equal, "equal_installments")
        if n_inst <= 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="equal_installments",
                message="equal_installments must be >= 1.",
            )
        return (), n_inst

    if not isinstance(raw_amort, list) or not raw_amort:
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="amortization",
            message="amortization must be a non-empty list of {date, pct_of_original_face} or {equal_installments: n}.",
        )
    steps: list[AmortizationStep] = []
    prev_dt: date | None = None
    total_pct = Decimal("0")
    for idx, entry in enumerate(raw_amort):
        if not isinstance(entry, dict):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"amortization[{idx}]",
                message="Each amortization entry must be an object.",
            )
        dt = parse_iso_date(entry.get("date"), f"amortization[{idx}].date")
        if not (issue_date < dt <= maturity_date):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"amortization[{idx}].date",
                message="Amortization date must lie in (issue_date, maturity_date].",
            )
        if prev_dt is not None and dt <= prev_dt:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"amortization[{idx}].date",
                message="Amortization dates must be strictly increasing.",
            )
        pct = parse_decimal(
            entry.get("pct_of_original_face"), f"amortization[{idx}].pct_of_original_face"
        )
        if pct < 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"amortization[{idx}].pct_of_original_face",
                message="Amortization percentage must be >= 0.",
            )
        prev_dt = dt
        total_pct += pct
        steps.append(AmortizationStep(pay_date=dt, pct_of_original_face=pct))

    if total_pct != Decimal("100"):
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="amortization",
            message=f"Amortization percentages must sum to exactly 100, got {total_pct}.",
            details={"sum_pct": str(total_pct)},
        )
    return tuple(steps), None


def _parse_floating(raw: Any, kind: str) -> FloatingSpec | None:
    """Parse floating-rate specification."""
    if raw is None:
        if kind == "floating":
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="floating",
                message="floating bonds require a floating specification object.",
            )
        return None
    if not isinstance(raw, dict):
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="floating",
            message="floating must be an object.",
        )
    index = raw.get("index")
    if not isinstance(index, str) or not index.strip():
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="floating.index",
            message="floating.index must be a non-empty string.",
        )
    spread_bps = parse_decimal(raw.get("spread_bps", "0"), "floating.spread_bps")
    floor = parse_decimal(raw["floor"], "floating.floor") if raw.get("floor") is not None else None
    cap = parse_decimal(raw["cap"], "floating.cap") if raw.get("cap") is not None else None
    if floor is not None and cap is not None and floor > cap:
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="floating.cap",
            message="floating.floor cannot exceed floating.cap.",
        )
    fixing_lag_days = parse_int(raw.get("fixing_lag_days", 2), "floating.fixing_lag_days")
    if fixing_lag_days < 0:
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="floating.fixing_lag_days",
            message="floating.fixing_lag_days must be >= 0.",
        )
    return FloatingSpec(
        index=index.strip(),
        spread_bps=spread_bps,
        floor=floor,
        cap=cap,
        fixing_lag_days=fixing_lag_days,
    )


def _parse_options(raw: Any, issue_date: date, maturity_date: date) -> tuple[OptionExercise, ...]:
    """Parse call/put exercise schedule."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="options",
            message="options must be a list.",
        )
    out: list[OptionExercise] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"options[{idx}]",
                message="Option entry must be an object.",
            )
        opt_type = str(entry.get("type", "")).lower()
        if opt_type not in ("call", "put"):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"options[{idx}].type",
                message="Option type must be 'call' or 'put'.",
            )
        ex_date = parse_iso_date(entry.get("date"), f"options[{idx}].date")
        if not (issue_date < ex_date < maturity_date):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"options[{idx}].date",
                message="Option exercise date must lie strictly inside (issue_date, maturity_date).",
            )
        ex_price = parse_decimal(entry.get("price", "100"), f"options[{idx}].price")
        if ex_price <= 0:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field=f"options[{idx}].price",
                message="Option exercise price must be > 0.",
            )
        out.append(OptionExercise(option_type=opt_type, exercise_date=ex_date, exercise_price=ex_price))
    return tuple(sorted(out, key=lambda o: (o.exercise_date, o.option_type)))


@dataclass(frozen=True)
class ValuationRequest:
    """Immutable validated valuation request for a single bond."""

    settlement_date: date
    mode: str
    trade_date: date | None = None
    yield_pct: Decimal | None = None
    clean_price: Decimal | None = None
    dirty_price: Decimal | None = None
    z_spread_bps: Decimal | None = None
    compounding: str = "street"
    final_period_simple_interest: bool = DEFAULT_FINAL_PERIOD_SIMPLE_INTEREST
    explain: bool = False
    snapshot_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], bond: TermSheet) -> ValuationRequest:
        """Parse and validate a ValuationRequest against a TermSheet (SCH-7, DOM-4)."""
        if not isinstance(data, dict):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="valuation",
                message="valuation must be a JSON object.",
            )

        trade_date: date | None = None
        if data.get("trade_date") not in (None, ""):
            trade_date = parse_iso_date(data["trade_date"], "trade_date")

        if data.get("settlement_date") not in (None, ""):
            settlement_date = parse_iso_date(data["settlement_date"], "settlement_date")
        elif trade_date is not None:
            lag = bond.settlement_lag_days
            if data.get("settlement_lag_days") is not None:
                lag = parse_int(data["settlement_lag_days"], "settlement_lag_days")
            settlement_date = bond.calendar.add_business_days(trade_date, lag)
        else:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="settlement_date",
                message="Either settlement_date or trade_date is required.",
            )

        if settlement_date < bond.issue_date:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="settlement_date",
                message="settlement_date cannot precede bond issue_date.",
                details={
                    "settlement_date": settlement_date.isoformat(),
                    "issue_date": bond.issue_date.isoformat(),
                },
            )
        if settlement_date > bond.maturity_date:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="settlement_date",
                message="settlement_date cannot be after bond maturity_date.",
                details={
                    "settlement_date": settlement_date.isoformat(),
                    "maturity_date": bond.maturity_date.isoformat(),
                },
            )

        raw_mode = str(data.get("mode", PricingMode.PRICE_FROM_YIELD.value))
        valid_modes = [m.value for m in PricingMode]
        if raw_mode not in valid_modes:
            raise BondEngineError(
                code=ErrorCode.UNKNOWN_CONVENTION,
                field="mode",
                message=f"Unknown pricing mode '{raw_mode}'. Valid modes: {', '.join(valid_modes)}",
                details={"value": raw_mode, "valid_values": valid_modes},
            )

        raw_comp = str(data.get("compounding", "street"))
        compounding = COMPOUNDING_REGISTRY.canonical_key(raw_comp)

        yield_pct = (
            parse_decimal(data["yield_pct"], "yield_pct")
            if data.get("yield_pct") not in (None, "")
            else None
        )
        clean_price = (
            parse_decimal(data["clean_price"], "clean_price")
            if data.get("clean_price") not in (None, "")
            else None
        )
        dirty_price = (
            parse_decimal(data["dirty_price"], "dirty_price")
            if data.get("dirty_price") not in (None, "")
            else None
        )
        z_spread_bps = (
            parse_decimal(data["z_spread_bps"], "z_spread_bps")
            if data.get("z_spread_bps") not in (None, "")
            else None
        )

        # Require matching input for mode
        if raw_mode == PricingMode.PRICE_FROM_YIELD.value and yield_pct is None:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="yield_pct",
                message="yield_pct is required for price_from_yield mode.",
            )
        if raw_mode == PricingMode.YIELD_FROM_CLEAN.value and clean_price is None:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="clean_price",
                message="clean_price is required for yield_from_clean mode.",
            )
        if raw_mode == PricingMode.YIELD_FROM_DIRTY.value and dirty_price is None:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="dirty_price",
                message="dirty_price is required for yield_from_dirty mode.",
            )
        if raw_mode == PricingMode.SPREAD_FROM_PRICE.value and (
            clean_price is None and dirty_price is None
        ):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="clean_price",
                message="clean_price or dirty_price is required for spread_from_price mode.",
            )
        if raw_mode in (
            PricingMode.YIELD_TO_CALL.value,
            PricingMode.YIELD_TO_PUT.value,
            PricingMode.YIELD_TO_WORST.value,
            PricingMode.DISCOUNT_MARGIN.value,
        ) and (clean_price is None and dirty_price is None):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="clean_price",
                message=f"clean_price or dirty_price is required for {raw_mode} mode.",
            )

        final_simple = parse_bool(
            data.get("final_period_simple_interest", DEFAULT_FINAL_PERIOD_SIMPLE_INTEREST),
            "final_period_simple_interest",
        )
        explain = parse_bool(data.get("explain", False), "explain")
        snapshot_id = data.get("snapshot_id")
        if snapshot_id is not None and not isinstance(snapshot_id, str):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="snapshot_id",
                message="snapshot_id must be a string.",
            )

        return cls(
            settlement_date=settlement_date,
            trade_date=trade_date,
            mode=raw_mode,
            yield_pct=yield_pct,
            clean_price=clean_price,
            dirty_price=dirty_price,
            z_spread_bps=z_spread_bps,
            compounding=compounding,
            final_period_simple_interest=final_simple,
            explain=explain,
            snapshot_id=snapshot_id,
        )
