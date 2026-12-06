"""Deterministic exact cash-flow schedule generation (SCH-1..5)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bondengine.calendars.date_math import add_months, is_last_day_of_month
from bondengine.config import make_decimal_context
from bondengine.daycount.base import DAYCOUNT_REGISTRY
from bondengine.domain.enums import AccrualAdjustment
from bondengine.domain.results import CashflowRow, CashflowTable
from bondengine.domain.term_sheet import TermSheet
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.schedule.cache import (
    DEFAULT_SCHEDULE_CACHE,
    ScheduleCache,
    canonical_term_sheet_hash,
)


@dataclass(frozen=True)
class RemainingScheduleView:
    """Remaining cash flows as of settlement plus accrued-interest context (SCH-5)."""

    remaining_rows: tuple[CashflowRow, ...]
    previous_coupon_date: date
    accrual_period_start: date
    accrual_period_end: date
    current_coupon_rate: Decimal
    current_outstanding: Decimal
    ref_period: tuple[date, date]
    is_ex_coupon: bool


def _generate_unadjusted_dates(bond: TermSheet) -> list[tuple[date, date, date, date]]:
    """Generate unadjusted `(start, end, ref_start, ref_end)` tuples from TermSheet."""
    if bond.kind == "zero" or bond.frequency == 0:
        return [(bond.issue_date, bond.maturity_date, bond.issue_date, bond.maturity_date)]

    step = 12 // bond.frequency
    end_anchor = (
        bond.penultimate_coupon_date
        if bond.penultimate_coupon_date is not None
        else bond.maturity_date
    )
    start_bound = bond.first_coupon_date if bond.first_coupon_date is not None else bond.issue_date
    anchor_is_eom = bond.end_of_month and is_last_day_of_month(end_anchor)

    dates_rev: list[date] = [end_anchor]
    k = 1
    while True:
        cand = add_months(
            end_anchor, -k * step, end_of_month=bond.end_of_month, anchor_is_eom=anchor_is_eom
        )
        if cand <= start_bound:
            break
        dates_rev.append(cand)
        k += 1

    grid = list(reversed(dates_rev))
    if bond.first_coupon_date is not None and grid[0] != bond.first_coupon_date:
        grid.insert(0, bond.first_coupon_date)
    if grid[0] != bond.issue_date:
        grid.insert(0, bond.issue_date)
    if bond.penultimate_coupon_date is not None:
        grid.append(bond.maturity_date)

    # Verify strictly increasing
    for idx in range(1, len(grid)):
        if grid[idx] <= grid[idx - 1]:
            raise BondEngineError(
                code=ErrorCode.INVALID_SCHEDULE,
                field="schedule",
                message="Generated coupon dates are not strictly increasing.",
            )

    periods: list[tuple[date, date, date, date]] = []
    n_periods = len(grid) - 1
    for i in range(n_periods):
        p_start = grid[i]
        p_end = grid[i + 1]
        if i == 0 and bond.issue_date == p_start:
            # First period: quasi-period anchored at p_end
            eom_first = bond.end_of_month and is_last_day_of_month(p_end)
            quasi_start = add_months(p_end, -step, end_of_month=bond.end_of_month, anchor_is_eom=eom_first)
            if p_start == quasi_start:
                ref_start, ref_end = p_start, p_end
            else:
                ref_start, ref_end = quasi_start, p_end
        elif i == n_periods - 1 and bond.penultimate_coupon_date is not None:
            # Final odd period: quasi-period anchored at p_start
            eom_last = bond.end_of_month and is_last_day_of_month(p_start)
            quasi_end = add_months(p_start, step, end_of_month=bond.end_of_month, anchor_is_eom=eom_last)
            ref_start, ref_end = p_start, quasi_end
        else:
            ref_start, ref_end = p_start, p_end
        periods.append((p_start, p_end, ref_start, ref_end))

    return periods


def _coupon_rate_for_period(bond: TermSheet, period_start: date) -> Decimal:
    """Determine effective annual coupon rate (%) for a period starting at `period_start`."""
    if bond.kind == "zero":
        return Decimal("0")
    if bond.kind == "step_up":
        effective = bond.coupon_rate
        for step in bond.coupon_schedule:
            if step.from_date <= period_start:
                effective = step.rate
            else:
                break
        return effective
    return bond.coupon_rate


def generate_schedule(
    bond: TermSheet,
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
) -> CashflowTable:
    """Generate complete cash-flow schedule for `bond` using exact Decimal arithmetic."""
    sched_hash = canonical_term_sheet_hash(bond)
    if cache is not None:
        cached = cache.get(sched_hash)
        if cached is not None:
            return cached

    ctx = make_decimal_context()
    periods = _generate_unadjusted_dates(bond)
    n_periods = len(periods)

    if bond.equal_installments is not None and bond.equal_installments > n_periods:
        raise BondEngineError(
            code=ErrorCode.INVALID_SCHEDULE,
            field="equal_installments",
            message=(
                f"equal_installments ({bond.equal_installments}) exceeds "
                f"number of coupon periods ({n_periods})."
            ),
        )

    dc_conv = DAYCOUNT_REGISTRY.get(bond.day_count)
    hundred = Decimal("100")

    # Pre-allocate principal repayments per period index
    principals: list[Decimal] = [Decimal("0")] * n_periods
    if bond.amortization:
        step_idx = 0
        steps = bond.amortization
        for i, (u_start, u_end, _, _) in enumerate(periods):
            period_pct = Decimal("0")
            while step_idx < len(steps) and steps[step_idx].pay_date <= u_end:
                if steps[step_idx].pay_date > u_start or i == 0:
                    period_pct = ctx.add(period_pct, steps[step_idx].pct_of_original_face)
                step_idx += 1
            if period_pct > 0:
                principals[i] = ctx.divide(ctx.multiply(bond.face_value, period_pct), hundred)
    elif bond.equal_installments is not None:
        m = bond.equal_installments
        start_idx = n_periods - m
        inst = ctx.divide(bond.face_value, Decimal(m))
        paid = Decimal("0")
        for i in range(start_idx, n_periods - 1):
            principals[i] = inst
            paid = ctx.add(paid, inst)
        principals[n_periods - 1] = ctx.subtract(bond.face_value, paid)
    else:
        principals[n_periods - 1] = ctx.divide(
            ctx.multiply(bond.face_value, bond.redemption_pct), hundred
        )

    # Fix exact sum for explicit amortization when redemption_pct == 100
    if bond.amortization:
        total_so_far = Decimal("0")
        last_nonzero = -1
        for i, p_amt in enumerate(principals):
            if p_amt > 0:
                last_nonzero = i
                total_so_far = ctx.add(total_so_far, p_amt)
        if last_nonzero >= 0:
            diff = ctx.subtract(bond.face_value, total_so_far)
            principals[last_nonzero] = ctx.add(principals[last_nonzero], diff)

    rows: list[CashflowRow] = []
    outstanding = bond.face_value
    prev_pay_date = bond.issue_date

    for i, (u_start, u_end, ref_start, ref_end) in enumerate(periods):
        is_last = i == n_periods - 1
        rule = (
            bond.maturity_business_day_convention
            if is_last
            else bond.business_day_convention
        )
        pay_date = bond.calendar.adjust(u_end, rule)

        if bond.accrual_adjustment == AccrualAdjustment.ADJUSTED.value:
            p_start = prev_pay_date
            p_end = pay_date
            r_start = p_start if i > 0 else ref_start
            r_end = p_end if not is_last or bond.penultimate_coupon_date is None else ref_end
        else:
            p_start = u_start
            p_end = u_end
            r_start = ref_start
            r_end = ref_end

        days = dc_conv.day_count(p_start, p_end, maturity_date=bond.maturity_date)
        freq_arg = bond.frequency if bond.frequency > 0 else 1
        dcf = dc_conv.year_fraction(
            p_start,
            p_end,
            ref_period=(r_start, r_end),
            frequency=freq_arg,
            maturity_date=bond.maturity_date,
        )

        c_rate = _coupon_rate_for_period(bond, u_start)
        if bond.kind == "zero" or bond.frequency == 0:
            coupon_amt = Decimal("0")
        else:
            dcf_dec = ctx.divide(Decimal(dcf.numerator), Decimal(dcf.denominator))
            rate_dec = ctx.divide(c_rate, hundred)
            coupon_amt = ctx.multiply(ctx.multiply(outstanding, rate_dec), dcf_dec)

        principal_amt = principals[i]
        total_amt = ctx.add(coupon_amt, principal_amt)

        rows.append(
            CashflowRow(
                period_start=p_start,
                period_end=p_end,
                pay_date=pay_date,
                days=days,
                day_count_fraction=dcf,
                outstanding_principal=outstanding,
                coupon_rate=c_rate,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=total_amt,
                ref_start=r_start,
                ref_end=r_end,
            )
        )

        # Reduce outstanding principal for next period (capped at 0 if redemption_pct != 100)
        if bond.amortization or bond.equal_installments is not None:
            outstanding = ctx.subtract(outstanding, principal_amt)
            if outstanding < 0:
                outstanding = Decimal("0")
        elif is_last:
            outstanding = Decimal("0")

        prev_pay_date = pay_date

    table = CashflowTable(
        instrument_id=bond.instrument_id,
        rows=tuple(rows),
        schedule_hash=sched_hash,
    )
    if cache is not None:
        cache.put(sched_hash, table)
    return table


def remaining_cashflows(
    bond: TermSheet,
    table: CashflowTable,
    settlement_date: date,
) -> RemainingScheduleView:
    """Filter schedule to cash flows with `pay_date > settlement_date` and locate accrued period (SCH-5)."""
    rem = tuple(row for row in table.rows if row.pay_date > settlement_date)

    if not rem:
        last = table.rows[-1]
        return RemainingScheduleView(
            remaining_rows=(),
            previous_coupon_date=last.period_end,
            accrual_period_start=last.period_end,
            accrual_period_end=last.period_end,
            current_coupon_rate=Decimal("0"),
            current_outstanding=Decimal("0"),
            ref_period=(last.ref_start, last.ref_end),
            is_ex_coupon=False,
        )

    first = rem[0]
    is_ex_coupon = False
    if bond.ex_coupon_days > 0:
        ex_date = bond.calendar.add_business_days(first.pay_date, -bond.ex_coupon_days)
        if settlement_date >= ex_date:
            is_ex_coupon = True

    if is_ex_coupon:
        # Buyer loses the upcoming coupon; accrued interest becomes negative over (settlement, period_end)
        dropped_first = CashflowRow(
            period_start=first.period_start,
            period_end=first.period_end,
            pay_date=first.pay_date,
            days=first.days,
            day_count_fraction=first.day_count_fraction,
            outstanding_principal=first.outstanding_principal,
            coupon_rate=first.coupon_rate,
            coupon_amount=Decimal("0"),
            principal_amount=first.principal_amount,
            total_amount=first.principal_amount,
            ref_start=first.ref_start,
            ref_end=first.ref_end,
        )
        rem = (dropped_first, *rem[1:]) if dropped_first.total_amount > 0 else rem[1:]

    return RemainingScheduleView(
        remaining_rows=rem,
        previous_coupon_date=first.period_start,
        accrual_period_start=first.period_start,
        accrual_period_end=first.period_end,
        current_coupon_rate=first.coupon_rate,
        current_outstanding=first.outstanding_principal,
        ref_period=(first.ref_start, first.ref_end),
        is_ex_coupon=is_ex_coupon,
    )
