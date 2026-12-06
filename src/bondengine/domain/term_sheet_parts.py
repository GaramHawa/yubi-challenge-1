"""Sub-component parsers for TermSheet (coupon steps, amortization, floating, options)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from bondengine.domain.parsers import parse_decimal, parse_int, parse_iso_date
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


def parse_coupon_schedule(raw: Any, kind: str) -> tuple[CouponStep, ...]:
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


def parse_amortization(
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


def parse_floating(raw: Any, kind: str) -> FloatingSpec | None:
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


def parse_options(raw: Any, issue_date: date, maturity_date: date) -> tuple[OptionExercise, ...]:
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
