"""Floating-rate note projection and discount margin solver [P1] (SCH-4b, PRC-3.7, Appendix B)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from typing import Any

from bondengine.config import (
    DEFAULT_ROUNDING_POLICY,
    ENGINE_VERSION,
    RoundingPolicy,
    make_decimal_context,
)
from bondengine.daycount.base import DAYCOUNT_REGISTRY
from bondengine.domain.enums import PricingMode
from bondengine.domain.results import CashflowRow, CashflowTable, MarketSnapshot, PricingResult
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.io.hashing import sha256_canonical
from bondengine.market.curves import curve_discount_factor
from bondengine.pricing.solver import safeguarded_newton_decimal
from bondengine.pricing.spread import _curve_times_and_base_dfs, select_curve
from bondengine.schedule.cache import DEFAULT_SCHEDULE_CACHE, ScheduleCache
from bondengine.schedule.generator import generate_schedule


def _lookup_fixing(
    snapshot: MarketSnapshot,
    index_name: str,
    fixing_date: date,
) -> Decimal | None:
    """Look up historical index fixing on or most recently before `fixing_date`."""
    if not snapshot.fixings or index_name not in snapshot.fixings:
        return None
    series = snapshot.fixings[index_name]
    if fixing_date in series:
        return series[fixing_date]
    eligible = [d for d in series if d <= fixing_date]
    if not eligible:
        return None
    return series[max(eligible)]


def project_floater_schedule(
    bond: TermSheet,
    snapshot: MarketSnapshot,
    curve_id: str | None = None,
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
) -> CashflowTable:
    """Project floating-rate cash flows using fixings (past) or curve forwards (future) (SCH-4b)."""
    if bond.floating is None:
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="floating",
            message="Floating bond requires a floating specification.",
        )

    with localcontext(make_decimal_context()):
        base_table = generate_schedule(bond, cache=cache)
        curve = select_curve(snapshot, curve_id)
        curve_dc = DAYCOUNT_REGISTRY.get(curve.day_count)
        ten_thousand = Decimal("10000")
        hundred = Decimal("100")
        spread_dec = bond.floating.spread_bps / ten_thousand
        floor_dec = bond.floating.floor / hundred if bond.floating.floor is not None else None
        cap_dec = bond.floating.cap / hundred if bond.floating.cap is not None else None

        projected_rows: list[CashflowRow] = []
        for row in base_table.rows:
            fix_dt = bond.calendar.add_business_days(row.period_start, -bond.floating.fixing_lag_days)
            dcf_dec = Decimal(row.day_count_fraction.numerator) / Decimal(
                row.day_count_fraction.denominator
            )
            fixing = _lookup_fixing(snapshot, bond.floating.index, fix_dt) if row.period_start <= snapshot.as_of else None
            if fixing is not None:
                fwd = fixing
            else:
                t_s_dt = max(row.period_start, curve.as_of)
                t_e_dt = max(row.period_end, t_s_dt)
                f_s = curve_dc.year_fraction(curve.as_of, t_s_dt)
                f_e = curve_dc.year_fraction(curve.as_of, t_e_dt)
                df_s = curve_discount_factor(curve, Decimal(f_s.numerator) / Decimal(f_s.denominator))
                df_e = curve_discount_factor(curve, Decimal(f_e.numerator) / Decimal(f_e.denominator))
                fwd = ((df_s / df_e) - Decimal("1")) / dcf_dec if dcf_dec > 0 else Decimal("0")

            eff_rate_dec = fwd + spread_dec
            if floor_dec is not None and eff_rate_dec < floor_dec:
                eff_rate_dec = floor_dec
            if cap_dec is not None and eff_rate_dec > cap_dec:
                eff_rate_dec = cap_dec

            cpn_amt = row.outstanding_principal * eff_rate_dec * dcf_dec
            projected_rows.append(
                CashflowRow(
                    period_start=row.period_start,
                    period_end=row.period_end,
                    pay_date=row.pay_date,
                    days=row.days,
                    day_count_fraction=row.day_count_fraction,
                    outstanding_principal=row.outstanding_principal,
                    coupon_rate=eff_rate_dec * hundred,
                    coupon_amount=cpn_amt,
                    principal_amount=row.principal_amount,
                    total_amount=cpn_amt + row.principal_amount,
                    ref_start=row.ref_start,
                    ref_end=row.ref_end,
                )
            )
        return CashflowTable(
            instrument_id=bond.instrument_id,
            rows=tuple(projected_rows),
            schedule_hash=base_table.schedule_hash,
        )


def price_floater_reference(
    bond: TermSheet,
    request: ValuationRequest,
    snapshot: MarketSnapshot,
    curve_id: str | None = None,
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
    rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY,
) -> PricingResult:
    """Price a floating-rate note from curve or solve discount margin (PRC-3.7)."""
    with localcontext(make_decimal_context()):
        table = project_floater_schedule(bond, snapshot, curve_id=curve_id, cache=cache)
        rem = tuple(r for r in table.rows if r.pay_date > request.settlement_date)
        curve = select_curve(snapshot, curve_id)
        hundred = Decimal("100")
        zero = Decimal("0")
        ten_thousand = Decimal("10000")

        if not rem:
            return PricingResult(
                instrument_id=bond.instrument_id,
                settlement_date=request.settlement_date,
                mode=request.mode,
                clean_price=zero,
                accrued_interest=zero,
                dirty_price=zero,
                yield_pct=None,
                compounding=request.compounding,
                z_spread_bps=zero,
                risk=None,
                cashflows=CashflowTable(instrument_id=bond.instrument_id, rows=()),
                warnings=("NO_REMAINING_CASHFLOWS", *snapshot.warnings),
                input_hash=sha256_canonical({"id": bond.instrument_id}, rounding),
                output_hash=sha256_canonical({"clean": "0"}, rounding),
                engine="reference",
                engine_version=ENGINE_VERSION,
                rounding_policy=rounding.to_dict(),
            )

        first = rem[0]
        dc_conv = DAYCOUNT_REGISTRY.get(bond.day_count)
        frac_acc = dc_conv.year_fraction(
            first.period_start,
            min(request.settlement_date, first.period_end),
            ref_period=(first.ref_start, first.ref_end),
            frequency=bond.frequency,
            maturity_date=bond.maturity_date,
        )
        acc_dcf = Decimal(frac_acc.numerator) / Decimal(frac_acc.denominator)
        accrued_100 = (first.coupon_rate / hundred) * acc_dcf * hundred

        scale = hundred / first.outstanding_principal if first.outstanding_principal > 0 else zero
        t_years, base_dfs = _curve_times_and_base_dfs(
            curve, request.settlement_date, tuple(r.pay_date for r in rem)
        )

        def eval_dm(dm_dec: Decimal) -> tuple[Decimal, Decimal, tuple[Decimal, ...], tuple[Decimal, ...]]:
            pv_sum = zero
            deriv_sum = zero
            dfs_l: list[Decimal] = []
            pvs_l: list[Decimal] = []
            for r, ty, bdf in zip(rem, t_years, base_dfs, strict=True):
                cf_100 = r.total_amount * scale
                df = bdf * (-dm_dec * ty).exp()
                pv = cf_100 * df
                pv_sum += pv
                deriv_sum += -ty * pv
                dfs_l.append(df)
                pvs_l.append(pv)
            return pv_sum, deriv_sum, tuple(dfs_l), tuple(pvs_l)

        if request.mode == PricingMode.DISCOUNT_MARGIN.value:
            if request.clean_price is not None:
                clean_100 = request.clean_price
                dirty_100 = clean_100 + accrued_100
            else:
                assert request.dirty_price is not None
                dirty_100 = request.dirty_price
                clean_100 = dirty_100 - accrued_100
            dm_dec = safeguarded_newton_decimal(
                lambda z: eval_dm(z)[:2],
                target=dirty_100,
                lower_bound_exclusive=Decimal("-50"),
                initial_guess=zero,
                field="clean_price",
            )
            dm_bps = dm_dec * ten_thousand
            _, _, dfs, pvs_100 = eval_dm(dm_dec)
        else:
            dm_bps = request.z_spread_bps if request.z_spread_bps is not None else zero
            dm_dec = dm_bps / ten_thousand
            dirty_100, _, dfs, pvs_100 = eval_dm(dm_dec)
            clean_100 = dirty_100 - accrued_100

        valued_rows = tuple(
            CashflowRow(
                period_start=r.period_start,
                period_end=r.period_end,
                pay_date=r.pay_date,
                days=r.days,
                day_count_fraction=r.day_count_fraction,
                outstanding_principal=r.outstanding_principal,
                coupon_rate=r.coupon_rate,
                coupon_amount=r.coupon_amount,
                principal_amount=r.principal_amount,
                total_amount=r.total_amount,
                ref_start=r.ref_start,
                ref_end=r.ref_end,
                t_periods=None,
                t_years=ty,
                discount_factor=df,
                present_value=pv / scale if scale > 0 else zero,
            )
            for r, ty, df, pv in zip(rem, t_years, dfs, pvs_100, strict=True)
        )
        out_payload: dict[str, Any] = {
            "instrument_id": bond.instrument_id,
            "mode": request.mode,
            "clean_price": rounding.quantize_str(clean_100, rounding.price_dp),
            "discount_margin_bps": rounding.quantize_str(dm_bps, rounding.yield_dp),
        }
        return PricingResult(
            instrument_id=bond.instrument_id,
            settlement_date=request.settlement_date,
            mode=request.mode,
            clean_price=clean_100,
            accrued_interest=accrued_100,
            dirty_price=dirty_100,
            yield_pct=None,
            compounding=request.compounding,
            z_spread_bps=dm_bps,
            risk=None,
            cashflows=CashflowTable(
                instrument_id=bond.instrument_id,
                rows=valued_rows,
                schedule_hash=table.schedule_hash,
            ),
            warnings=snapshot.warnings,
            input_hash=sha256_canonical(
                {"bond": table.schedule_hash, "snapshot": snapshot.snapshot_id, "mode": request.mode},
                rounding,
            ),
            output_hash=sha256_canonical(out_payload, rounding),
            engine="reference",
            engine_version=ENGINE_VERSION,
            rounding_policy=rounding.to_dict(),
        )
