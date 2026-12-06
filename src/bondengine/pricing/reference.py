"""Exact Decimal reference pricing engine (PRC-1, PRC-3..9, Appendix B)."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Any

from bondengine.config import (
    DEFAULT_ROUNDING_POLICY,
    ENGINE_VERSION,
    RoundingPolicy,
    make_decimal_context,
)
from bondengine.domain.enums import PricingMode
from bondengine.domain.results import CashflowRow, CashflowTable, PricingResult
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.io.hashing import sha256_canonical
from bondengine.pricing.analytics import compute_risk_measures
from bondengine.pricing.prep import (
    PreparedCashflows,
    prepare_cashflows,
    quoted_to_street_yield,
    street_to_quoted_yield,
)
from bondengine.pricing.solver import safeguarded_newton_decimal
from bondengine.schedule.cache import DEFAULT_SCHEDULE_CACHE, ScheduleCache
from bondengine.schedule.generator import generate_schedule


def _price_and_deriv_from_street_yield(
    prep: PreparedCashflows,
    y_street_dec: Decimal,
) -> tuple[Decimal, Decimal, tuple[Decimal, ...], tuple[Decimal, ...]]:
    """Evaluate dirty price per 100, derivative dP/dy_street, DFs, and PVs per 100."""
    with localcontext(make_decimal_context()):
        zero = Decimal("0")
        one = Decimal("1")
        hundred = Decimal("100")
        f_dec = Decimal(prep.street_freq)
        scale = hundred / prep.current_outstanding if prep.current_outstanding > 0 else zero

        if not prep.view.remaining_rows:
            return zero, zero, (), ()

        if prep.simple_final_period:
            w = prep.t_periods[0]
            cf_100 = prep.view.remaining_rows[0].total_amount * scale
            denom = one + w * y_street_dec / f_dec
            if denom <= zero:
                raise BondEngineError(
                    code=ErrorCode.OUT_OF_RANGE,
                    field="yield_pct",
                    message="Yield hits simple-interest singularity (1 + w*y/f <= 0).",
                )
            df = one / denom
            pv = cf_100 * df
            deriv = -cf_100 * (w / f_dec) / (denom * denom)
            return pv, deriv, (df,), (pv,)

        one_plus_r = one + y_street_dec / f_dec
        if one_plus_r <= zero:
            raise BondEngineError(
                code=ErrorCode.OUT_OF_RANGE,
                field="yield_pct",
                message="Yield violates domain (1 + y/f <= 0).",
            )

        total_pv = zero
        total_deriv = zero
        dfs: list[Decimal] = []
        pvs: list[Decimal] = []
        inv_one_plus_r = one / one_plus_r
        prev_t: Decimal | None = None
        prev_df: Decimal = one
        for row, t_k in zip(prep.view.remaining_rows, prep.t_periods, strict=True):
            cf_100 = row.total_amount * scale
            if prev_t is not None and (t_k - prev_t) == one:
                df = prev_df * inv_one_plus_r
            else:
                df = one_plus_r ** (-t_k)
            prev_t = t_k
            prev_df = df
            pv = cf_100 * df
            total_pv += pv
            total_deriv += -t_k * pv * inv_one_plus_r / f_dec
            dfs.append(df)
            pvs.append(pv)

        return total_pv, total_deriv, tuple(dfs), tuple(pvs)


def price_bond_reference(
    bond: TermSheet,
    request: ValuationRequest,
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
    rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY,
) -> PricingResult:
    """Price a bond using the exact Decimal reference engine (PRC-1..9)."""
    with localcontext(make_decimal_context()):
        table = generate_schedule(bond, cache=cache)
        prep = prepare_cashflows(
            bond,
            table,
            request.settlement_date,
            final_period_simple_interest=request.final_period_simple_interest,
        )
        hundred = Decimal("100")
        zero = Decimal("0")
        f_dec = Decimal(prep.street_freq)
        scale = hundred / prep.current_outstanding if prep.current_outstanding > 0 else zero

        input_payload: dict[str, Any] = {
            "bond_hash": table.schedule_hash,
            "settlement_date": request.settlement_date.isoformat(),
            "mode": request.mode,
            "yield_pct": request.yield_pct,
            "clean_price": request.clean_price,
            "dirty_price": request.dirty_price,
            "z_spread_bps": request.z_spread_bps,
            "compounding": request.compounding,
            "final_period_simple_interest": request.final_period_simple_interest,
        }
        input_hash = sha256_canonical(input_payload, rounding)

        if not prep.view.remaining_rows:
            empty_table = CashflowTable(
                instrument_id=bond.instrument_id,
                rows=(),
                schedule_hash=table.schedule_hash,
            )
            out_empty: dict[str, Any] = {
                "instrument_id": bond.instrument_id,
                "settlement_date": request.settlement_date.isoformat(),
                "clean_price": rounding.quantize_str(zero, rounding.price_dp),
                "accrued_interest": rounding.quantize_str(zero, rounding.accrued_dp),
                "dirty_price": rounding.quantize_str(zero, rounding.price_dp),
            }
            return PricingResult(
                instrument_id=bond.instrument_id,
                settlement_date=request.settlement_date,
                mode=request.mode,
                clean_price=zero,
                accrued_interest=zero,
                dirty_price=zero,
                yield_pct=request.yield_pct,
                compounding=request.compounding,
                z_spread_bps=None,
                risk=None,
                cashflows=empty_table,
                warnings=("NO_REMAINING_CASHFLOWS",),
                input_hash=input_hash,
                output_hash=sha256_canonical(out_empty, rounding),
                engine="reference",
                engine_version=ENGINE_VERSION,
                rounding_policy=rounding.to_dict(),
                explain_steps=(),
            )

        if request.mode == PricingMode.PRICE_FROM_YIELD.value:
            assert request.yield_pct is not None
            y_quoted_dec = request.yield_pct / hundred
            y_street_dec = quoted_to_street_yield(y_quoted_dec, request.compounding, prep.street_freq)
            dirty_100, _, dfs, pvs_100 = _price_and_deriv_from_street_yield(prep, y_street_dec)
            clean_100 = dirty_100 - prep.accrued_per_100
            yield_out_pct = request.yield_pct
        elif request.mode in (
            PricingMode.YIELD_FROM_CLEAN.value,
            PricingMode.YIELD_FROM_DIRTY.value,
        ):
            if request.mode == PricingMode.YIELD_FROM_CLEAN.value:
                assert request.clean_price is not None
                clean_100 = request.clean_price
                dirty_100 = clean_100 + prep.accrued_per_100
            else:
                assert request.dirty_price is not None
                dirty_100 = request.dirty_price
                clean_100 = dirty_100 - prep.accrued_per_100

            lower_bound = -f_dec
            if prep.simple_final_period and prep.t_periods[0] > 0:
                lower_bound = max(lower_bound, -f_dec / prep.t_periods[0])

            guess = bond.coupon_rate / hundred
            if guess <= lower_bound:
                guess = Decimal("0.05")

            y_street_dec = safeguarded_newton_decimal(
                lambda y: _price_and_deriv_from_street_yield(prep, y)[:2],
                target=dirty_100,
                lower_bound_exclusive=lower_bound,
                initial_guess=guess,
                field="clean_price" if request.mode == PricingMode.YIELD_FROM_CLEAN.value else "dirty_price",
            )
            y_quoted_dec = street_to_quoted_yield(y_street_dec, request.compounding, prep.street_freq)
            yield_out_pct = y_quoted_dec * hundred
            _, _, dfs, pvs_100 = _price_and_deriv_from_street_yield(prep, y_street_dec)
        else:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="mode",
                message=f"Mode '{request.mode}' requires curve or option pricing path.",
            )

        dirty_notional = dirty_100 / scale if scale > 0 else zero
        risk = compute_risk_measures(
            dirty_per_100=dirty_100,
            dirty_notional=dirty_notional,
            accrued_per_100=prep.accrued_per_100,
            street_yield_dec=y_street_dec,
            freq=prep.street_freq,
            t_periods=prep.t_periods,
            pvs_per_100=pvs_100,
            price_fn_from_street_yield=lambda y: _price_and_deriv_from_street_yield(prep, y)[0],
            simple_final_period=prep.simple_final_period,
        )

        valued_rows: list[CashflowRow] = []
        for row, t_p, t_y, df, pv_100 in zip(
            prep.view.remaining_rows,
            prep.t_periods,
            prep.t_years,
            dfs,
            pvs_100,
            strict=True,
        ):
            pv_notional = pv_100 / scale if scale > 0 else zero
            valued_rows.append(
                CashflowRow(
                    period_start=row.period_start,
                    period_end=row.period_end,
                    pay_date=row.pay_date,
                    days=row.days,
                    day_count_fraction=row.day_count_fraction,
                    outstanding_principal=row.outstanding_principal,
                    coupon_rate=row.coupon_rate,
                    coupon_amount=row.coupon_amount,
                    principal_amount=row.principal_amount,
                    total_amount=row.total_amount,
                    ref_start=row.ref_start,
                    ref_end=row.ref_end,
                    t_periods=t_p,
                    t_years=t_y,
                    discount_factor=df,
                    present_value=pv_notional,
                )
            )
        valued_table = CashflowTable(
            instrument_id=bond.instrument_id,
            rows=tuple(valued_rows),
            schedule_hash=table.schedule_hash,
        )

        explain_steps: tuple[dict[str, Any], ...] = ()
        if request.explain:
            explain_steps = _build_explain_trace(
                bond=bond,
                request=request,
                prep=prep,
                y_street_dec=y_street_dec,
                dirty_100=dirty_100,
                clean_100=clean_100,
                valued_rows=valued_rows,
            )

        warnings_list: list[str] = []
        if y_street_dec < 0:
            warnings_list.append("NEGATIVE_YIELD")

        out_payload: dict[str, Any] = {
            "instrument_id": bond.instrument_id,
            "settlement_date": request.settlement_date.isoformat(),
            "mode": request.mode,
            "clean_price": rounding.quantize_str(clean_100, rounding.price_dp),
            "accrued_interest": rounding.quantize_str(prep.accrued_per_100, rounding.accrued_dp),
            "dirty_price": rounding.quantize_str(dirty_100, rounding.price_dp),
            "yield_pct": rounding.quantize_str(yield_out_pct, rounding.yield_dp),
            "compounding": request.compounding,
            "cashflows": [
                {
                    "pay_date": r.pay_date.isoformat(),
                    "total_amount": rounding.quantize_str(r.total_amount, rounding.amount_dp),
                    "discount_factor": rounding.quantize_str(r.discount_factor or zero, rounding.price_dp),
                    "present_value": rounding.quantize_str(r.present_value or zero, rounding.amount_dp),
                }
                for r in valued_rows
            ],
        }

        return PricingResult(
            instrument_id=bond.instrument_id,
            settlement_date=request.settlement_date,
            mode=request.mode,
            clean_price=clean_100,
            accrued_interest=prep.accrued_per_100,
            dirty_price=dirty_100,
            yield_pct=yield_out_pct,
            compounding=request.compounding,
            z_spread_bps=None,
            risk=risk,
            cashflows=valued_table,
            warnings=tuple(warnings_list),
            input_hash=input_hash,
            output_hash=sha256_canonical(out_payload, rounding),
            engine="reference",
            engine_version=ENGINE_VERSION,
            rounding_policy=rounding.to_dict(),
            explain_steps=explain_steps,
        )


def _build_explain_trace(
    bond: TermSheet,
    request: ValuationRequest,
    prep: PreparedCashflows,
    y_street_dec: Decimal,
    dirty_100: Decimal,
    clean_100: Decimal,
    valued_rows: list[CashflowRow],
) -> tuple[dict[str, Any], ...]:
    """Build structured calculation trace steps for auditability (PRC-9)."""
    first = prep.view.remaining_rows[0]
    steps: list[dict[str, Any]] = [
        {
            "step": "settlement",
            "detail": (
                f"Settlement date {request.settlement_date.isoformat()}"
                + (
                    f" (derived from trade_date {request.trade_date.isoformat()} + {bond.settlement_lag_days} bdays)"
                    if request.trade_date
                    else ""
                )
            ),
        },
        {
            "step": "accrual_period",
            "detail": (
                f"Current period {first.period_start.isoformat()} to {first.period_end.isoformat()}, "
                f"day_count={bond.day_count}, accrued_fraction={prep.accrual_fraction_str}, "
                f"accrued_per_100={prep.accrued_per_100:.8f}"
            ),
        },
        {
            "step": "yield_basis",
            "detail": (
                f"Street frequency f={prep.street_freq}, street_yield={y_street_dec * Decimal('100'):.8f}%, "
                f"simple_final_period={prep.simple_final_period}"
            ),
        },
        {
            "step": "discount_formula",
            "detail": (
                f"P_dirty = CF_1 / (1 + w*y/f) = {dirty_100:.8f}; P_clean = {clean_100:.8f}"
                if prep.simple_final_period
                else f"P_dirty = sum_k CF_k * (1 + {y_street_dec:.8f}/{prep.street_freq})^(-t_k) "
                f"= {dirty_100:.8f}; P_clean = {dirty_100:.8f} - {prep.accrued_per_100:.8f} = {clean_100:.8f}"
            ),
        },
        {
            "step": "cashflow_terms",
            "terms": [
                {
                    "pay_date": r.pay_date.isoformat(),
                    "t_periods": f"{r.t_periods:.8f}" if r.t_periods is not None else "0",
                    "df": f"{r.discount_factor:.10f}" if r.discount_factor is not None else "0",
                    "pv": f"{r.present_value:.8f}" if r.present_value is not None else "0",
                }
                for r in valued_rows
            ],
        },
    ]
    return tuple(steps)
