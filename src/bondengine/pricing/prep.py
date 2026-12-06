"""Yield compounding conversions and exact remaining cash-flow preparation (PRC-4, PRC-5)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bondengine.config import make_decimal_context
from bondengine.daycount.base import DAYCOUNT_REGISTRY
from bondengine.domain.results import CashflowTable
from bondengine.domain.term_sheet import TermSheet
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.schedule.generator import RemainingScheduleView, remaining_cashflows


@dataclass(frozen=True)
class PreparedCashflows:
    """Intermediate exact cash-flow time-to-maturity structure in coupon periods."""

    view: RemainingScheduleView
    t_periods: tuple[Decimal, ...]
    t_years: tuple[Decimal, ...]
    accrued_currency: Decimal
    accrued_per_100: Decimal
    current_outstanding: Decimal
    street_freq: int
    simple_final_period: bool
    accrual_fraction_str: str


def effective_street_freq(bond: TermSheet) -> int:
    """Return coupon frequency for street compounding (1 for zero-coupon)."""
    return bond.frequency if bond.frequency > 0 else 1


def _compounding_to_freq(compounding: str, street_freq: int) -> int | None:
    """Map compounding name to periods/year, or None for continuous."""
    mapping: dict[str, int | None] = {
        "street": street_freq,
        "annual": 1,
        "semi_annual": 2,
        "quarterly": 4,
        "monthly": 12,
        "continuous": None,
    }
    return mapping[compounding]


def quoted_to_street_yield(y_quoted_dec: Decimal, compounding: str, street_freq: int) -> Decimal:
    """Convert quoted yield (as decimal, e.g. 0.079) into street-convention annual nominal yield."""
    with localcontext(make_decimal_context()):
        if compounding == "street":
            return y_quoted_dec
        f_q = _compounding_to_freq(compounding, street_freq)
        f_s_dec = Decimal(street_freq)
        one = Decimal("1")
        if f_q is None:
            per_period = (y_quoted_dec / f_s_dec).exp()
            return (per_period - one) * f_s_dec
        if f_q == street_freq:
            return y_quoted_dec
        f_q_dec = Decimal(f_q)
        base = one + y_quoted_dec / f_q_dec
        if base <= 0:
            raise BondEngineError(
                code=ErrorCode.OUT_OF_RANGE,
                field="yield_pct",
                message="Quoted yield violates compounding domain (1 + y/f <= 0).",
            )
        exponent = f_q_dec / f_s_dec
        per_period = base**exponent
        return (per_period - one) * f_s_dec


def street_to_quoted_yield(y_street_dec: Decimal, compounding: str, street_freq: int) -> Decimal:
    """Convert street-convention annual nominal yield (as decimal) to requested compounding."""
    with localcontext(make_decimal_context()):
        if compounding == "street":
            return y_street_dec
        f_q = _compounding_to_freq(compounding, street_freq)
        f_s_dec = Decimal(street_freq)
        one = Decimal("1")
        per_period = one + y_street_dec / f_s_dec
        if per_period <= 0:
            raise BondEngineError(
                code=ErrorCode.OUT_OF_RANGE,
                field="yield_pct",
                message="Street yield violates compounding domain (1 + y/f <= 0).",
            )
        if f_q is None:
            return f_s_dec * per_period.ln()
        if f_q == street_freq:
            return y_street_dec
        f_q_dec = Decimal(f_q)
        exponent = f_s_dec / f_q_dec
        return (per_period**exponent - one) * f_q_dec


def prepare_cashflows(
    bond: TermSheet,
    table: CashflowTable,
    settlement_date: date,
    final_period_simple_interest: bool = True,
) -> PreparedCashflows:
    """Compute exact remaining cash flows, t_periods, t_years, and accrued interest."""
    with localcontext(make_decimal_context()):
        view = remaining_cashflows(bond, table, settlement_date)
        dc_conv = DAYCOUNT_REGISTRY.get(bond.day_count)
        icma_conv = DAYCOUNT_REGISTRY.get("ACT/ACT ICMA")
        street_freq = effective_street_freq(bond)
        f_dec = Decimal(street_freq)
        hundred = Decimal("100")

        if not view.remaining_rows and not view.is_ex_coupon:
            return PreparedCashflows(
                view=view,
                t_periods=(),
                t_years=(),
                accrued_currency=Decimal("0"),
                accrued_per_100=Decimal("0"),
                current_outstanding=Decimal("0"),
                street_freq=street_freq,
                simple_final_period=False,
                accrual_fraction_str="0",
            )

        outstanding = view.current_outstanding
        rate_dec = view.current_coupon_rate / hundred

        if bond.kind == "zero" or bond.frequency == 0 or outstanding <= 0:
            accrued_curr = Decimal("0")
            acc_frac_str = "0"
        elif view.is_ex_coupon:
            acc_end = min(settlement_date, view.accrual_period_end)
            frac_neg = dc_conv.year_fraction(
                acc_end,
                view.accrual_period_end,
                ref_period=view.ref_period,
                frequency=street_freq,
                maturity_date=bond.maturity_date,
            )
            dcf_dec = Decimal(frac_neg.numerator) / Decimal(frac_neg.denominator)
            accrued_curr = -(outstanding * rate_dec * dcf_dec)
            acc_frac_str = f"-{frac_neg.numerator}/{frac_neg.denominator}"
        else:
            acc_end = min(settlement_date, view.accrual_period_end)
            frac_pos = dc_conv.year_fraction(
                view.accrual_period_start,
                acc_end,
                ref_period=view.ref_period,
                frequency=street_freq,
                maturity_date=bond.maturity_date,
            )
            dcf_dec = Decimal(frac_pos.numerator) / Decimal(frac_pos.denominator)
            accrued_curr = outstanding * rate_dec * dcf_dec
            acc_frac_str = f"{frac_pos.numerator}/{frac_pos.denominator}"

        accrued_per_100 = (accrued_curr * hundred) / outstanding if outstanding > 0 else Decimal("0")

        if not view.remaining_rows:
            return PreparedCashflows(
                view=view,
                t_periods=(),
                t_years=(),
                accrued_currency=accrued_curr,
                accrued_per_100=accrued_per_100,
                current_outstanding=outstanding,
                street_freq=street_freq,
                simple_final_period=False,
                accrual_fraction_str=acc_frac_str,
            )

        first = view.remaining_rows[0]
        t_periods_list: list[Decimal] = []
        t_years_list: list[Decimal] = []

        if bond.kind == "zero" or bond.frequency == 0:
            frac_rem = dc_conv.year_fraction(
                settlement_date,
                first.period_end,
                ref_period=(first.ref_start, first.ref_end),
                frequency=street_freq,
                maturity_date=bond.maturity_date,
            )
            t_y = Decimal(frac_rem.numerator) / Decimal(frac_rem.denominator)
            t_periods_list.append(t_y * f_dec)
            t_years_list.append(t_y)
        else:
            settle_clamped = min(settlement_date, view.accrual_period_end)
            num_rem = dc_conv.year_fraction(
                settle_clamped,
                view.accrual_period_end,
                ref_period=view.ref_period,
                frequency=street_freq,
                maturity_date=bond.maturity_date,
            )
            den_period = dc_conv.year_fraction(
                view.accrual_period_start,
                view.accrual_period_end,
                ref_period=view.ref_period,
                frequency=street_freq,
                maturity_date=bond.maturity_date,
            )
            if den_period == 0:
                w = Decimal("0")
            else:
                ratio = num_rem / den_period
                is_first_stub = (view.accrual_period_start, view.accrual_period_end) != view.ref_period
                if is_first_stub:
                    stub_len_periods = icma_conv.year_fraction(
                        view.accrual_period_start,
                        view.accrual_period_end,
                        ref_period=view.ref_period,
                        frequency=street_freq,
                        maturity_date=bond.maturity_date,
                    )
                    w = (Decimal(ratio.numerator) / Decimal(ratio.denominator)) * (
                        Decimal(stub_len_periods.numerator) / Decimal(stub_len_periods.denominator) * f_dec
                    )
                else:
                    w = Decimal(ratio.numerator) / Decimal(ratio.denominator)

            if view.is_ex_coupon and first.period_end > view.accrual_period_end:
                is_next_stub = (first.period_start, first.period_end) != (first.ref_start, first.ref_end)
                if is_next_stub:
                    part_frac = icma_conv.year_fraction(
                        first.period_start,
                        first.period_end,
                        ref_period=(first.ref_start, first.ref_end),
                        frequency=street_freq,
                        maturity_date=bond.maturity_date,
                    )
                    t_first = w + (Decimal(part_frac.numerator) / Decimal(part_frac.denominator)) * f_dec
                else:
                    t_first = w + Decimal("1")
            else:
                t_first = w

            t_periods_list.append(t_first)
            t_years_list.append(t_first / f_dec)

            prev_t = t_first
            for row in view.remaining_rows[1:]:
                is_stub = (row.period_start, row.period_end) != (row.ref_start, row.ref_end)
                if is_stub:
                    part_frac = icma_conv.year_fraction(
                        row.period_start,
                        row.period_end,
                        ref_period=(row.ref_start, row.ref_end),
                        frequency=street_freq,
                        maturity_date=bond.maturity_date,
                    )
                    delta_t = (Decimal(part_frac.numerator) / Decimal(part_frac.denominator)) * f_dec
                else:
                    delta_t = Decimal("1")
                cur_t = prev_t + delta_t
                t_periods_list.append(cur_t)
                t_years_list.append(cur_t / f_dec)
                prev_t = cur_t

        simple_final = (
            final_period_simple_interest
            and len(view.remaining_rows) == 1
            and bond.kind != "zero"
            and bond.frequency > 0
        )

        return PreparedCashflows(
            view=view,
            t_periods=tuple(t_periods_list),
            t_years=tuple(t_years_list),
            accrued_currency=accrued_curr,
            accrued_per_100=accrued_per_100,
            current_outstanding=outstanding,
            street_freq=street_freq,
            simple_final_period=simple_final,
            accrual_fraction_str=acc_frac_str,
        )
