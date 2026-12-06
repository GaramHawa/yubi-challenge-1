"""Exact Decimal curve pricing and Z-spread solver (PRC-3.4, PRC-3.5, Appendix B)."""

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
from bondengine.domain.results import (
    CashflowRow,
    CashflowTable,
    Curve,
    MarketSnapshot,
    PricingResult,
    RiskMeasures,
)
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.io.hashing import sha256_canonical
from bondengine.market.curves import curve_discount_factor
from bondengine.pricing.analytics import compute_risk_measures
from bondengine.pricing.options import bump_snapshot_curve
from bondengine.pricing.prep import (
    PreparedCashflows,
    prepare_cashflows,
    street_to_quoted_yield,
)
from bondengine.pricing.reference import _price_and_deriv_from_street_yield
from bondengine.pricing.solver import safeguarded_newton_decimal
from bondengine.schedule.cache import DEFAULT_SCHEDULE_CACHE, ScheduleCache
from bondengine.schedule.generator import generate_schedule


def select_curve(snapshot: MarketSnapshot, curve_id: str | None = None) -> Curve:
    """Select named curve from snapshot or first deterministic curve."""
    if curve_id is not None:
        if curve_id not in snapshot.curves:
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field="curve_id",
                message=f"Curve '{curve_id}' not found in snapshot {snapshot.snapshot_id}.",
            )
        return snapshot.curves[curve_id]
    first_key = sorted(snapshot.curves.keys())[0]
    return snapshot.curves[first_key]


def _curve_times_and_base_dfs(
    curve: Curve,
    settlement_date: date,
    pay_dates: tuple[date, ...],
) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]]:
    """Compute curve year fractions `t_k` from settlement and base discount factors DF(t_k)."""
    with localcontext(make_decimal_context()):
        dc_conv = DAYCOUNT_REGISTRY.get(curve.day_count)
        if settlement_date < curve.as_of:
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field="settlement_date",
                message=(
                    f"Settlement date {settlement_date.isoformat()} cannot precede "
                    f"market snapshot as_of date {curve.as_of.isoformat()}."
                ),
            )
        settle_frac = dc_conv.year_fraction(curve.as_of, settlement_date)
        t_settle = Decimal(settle_frac.numerator) / Decimal(settle_frac.denominator)
        df_settle = curve_discount_factor(curve, t_settle)

        t_curve_years: list[Decimal] = []
        base_dfs: list[Decimal] = []
        for pd in pay_dates:
            frac_settle_pd = dc_conv.year_fraction(settlement_date, pd)
            t_from_settle = Decimal(frac_settle_pd.numerator) / Decimal(frac_settle_pd.denominator)
            frac_asof_pd = dc_conv.year_fraction(curve.as_of, pd)
            t_from_asof = Decimal(frac_asof_pd.numerator) / Decimal(frac_asof_pd.denominator)
            df_asof_pd = curve_discount_factor(curve, t_from_asof)
            t_curve_years.append(t_from_settle)
            base_dfs.append(df_asof_pd / df_settle)
        return tuple(t_curve_years), tuple(base_dfs)


def _curve_price_and_deriv_z(
    prep: PreparedCashflows,
    t_curve_years: tuple[Decimal, ...],
    base_dfs: tuple[Decimal, ...],
    z_dec: Decimal,
) -> tuple[Decimal, Decimal, tuple[Decimal, ...], tuple[Decimal, ...]]:
    """Evaluate dirty price per 100 and dP/dz for continuous Z-spread `z_dec`."""
    with localcontext(make_decimal_context()):
        zero = Decimal("0")
        hundred = Decimal("100")
        scale = hundred / prep.current_outstanding if prep.current_outstanding > 0 else zero
        total_pv = zero
        total_deriv = zero
        dfs: list[Decimal] = []
        pvs: list[Decimal] = []
        for row, t_y, base_df in zip(prep.view.remaining_rows, t_curve_years, base_dfs, strict=True):
            cf_100 = row.total_amount * scale
            df = base_df * (-z_dec * t_y).exp()
            pv = cf_100 * df
            total_pv += pv
            total_deriv += -t_y * pv
            dfs.append(df)
            pvs.append(pv)
        return total_pv, total_deriv, tuple(dfs), tuple(pvs)


def price_bond_from_curve_reference(
    bond: TermSheet,
    request: ValuationRequest,
    snapshot: MarketSnapshot,
    curve_id: str | None = None,
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
    rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY,
) -> PricingResult:
    """Price from curve + Z-spread or solve Z-spread from price in exact Decimal (PRC-3.4, 3.5)."""
    with localcontext(make_decimal_context()):
        table = generate_schedule(bond, cache=cache)
        prep = prepare_cashflows(
            bond,
            table,
            request.settlement_date,
            final_period_simple_interest=request.final_period_simple_interest,
        )
        curve = select_curve(snapshot, curve_id)
        hundred = Decimal("100")
        zero = Decimal("0")
        ten_thousand = Decimal("10000")
        f_dec = Decimal(prep.street_freq)
        scale = hundred / prep.current_outstanding if prep.current_outstanding > 0 else zero

        input_payload: dict[str, Any] = {
            "bond_hash": table.schedule_hash,
            "snapshot_id": snapshot.snapshot_id,
            "settlement_date": request.settlement_date.isoformat(),
            "mode": request.mode,
            "clean_price": request.clean_price,
            "dirty_price": request.dirty_price,
            "z_spread_bps": request.z_spread_bps,
            "compounding": request.compounding,
        }
        input_hash = sha256_canonical(input_payload, rounding)

        if not prep.view.remaining_rows:
            empty_table = CashflowTable(
                instrument_id=bond.instrument_id, rows=(), schedule_hash=table.schedule_hash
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
                yield_pct=None,
                compounding=request.compounding,
                z_spread_bps=request.z_spread_bps,
                risk=None,
                cashflows=empty_table,
                warnings=("NO_REMAINING_CASHFLOWS", *snapshot.warnings),
                input_hash=input_hash,
                output_hash=sha256_canonical(out_empty, rounding),
                engine="reference",
                engine_version=ENGINE_VERSION,
                rounding_policy=rounding.to_dict(),
                explain_steps=(),
            )

        pay_dates = tuple(r.pay_date for r in prep.view.remaining_rows)
        t_curve_years, base_dfs = _curve_times_and_base_dfs(
            curve, request.settlement_date, pay_dates
        )

        if request.mode == PricingMode.PRICE_FROM_CURVE.value:
            z_bps = request.z_spread_bps if request.z_spread_bps is not None else zero
            z_dec = z_bps / ten_thousand
            dirty_100, _, dfs, pvs_100 = _curve_price_and_deriv_z(
                prep, t_curve_years, base_dfs, z_dec
            )
            clean_100 = dirty_100 - prep.accrued_per_100
        elif request.mode == PricingMode.SPREAD_FROM_PRICE.value:
            if request.clean_price is not None:
                clean_100 = request.clean_price
                dirty_100 = clean_100 + prep.accrued_per_100
            else:
                assert request.dirty_price is not None
                dirty_100 = request.dirty_price
                clean_100 = dirty_100 - prep.accrued_per_100

            z_dec = safeguarded_newton_decimal(
                lambda z: _curve_price_and_deriv_z(prep, t_curve_years, base_dfs, z)[:2],
                target=dirty_100,
                lower_bound_exclusive=Decimal("-50"),
                initial_guess=zero,
                field="z_spread_bps",
            )
            z_bps = z_dec * ten_thousand
            _, _, dfs, pvs_100 = _curve_price_and_deriv_z(prep, t_curve_years, base_dfs, z_dec)
        else:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="mode",
                message=f"Unsupported curve mode '{request.mode}'.",
            )

        # Solve implied yield for risk metrics consistency
        lower_bound = -f_dec
        if prep.simple_final_period and prep.t_periods[0] > 0:
            lower_bound = max(lower_bound, -f_dec / prep.t_periods[0])
        guess_y = bond.coupon_rate / hundred
        if guess_y <= lower_bound:
            guess_y = Decimal("0.05")
        y_street_dec = safeguarded_newton_decimal(
            lambda y: _price_and_deriv_from_street_yield(prep, y)[:2],
            target=dirty_100,
            lower_bound_exclusive=lower_bound,
            initial_guess=guess_y,
            field="dirty_price",
        )
        y_quoted_dec = street_to_quoted_yield(y_street_dec, request.compounding, prep.street_freq)
        yield_out_pct = y_quoted_dec * hundred

        _, _, _, y_pvs_100 = _price_and_deriv_from_street_yield(prep, y_street_dec)

        dirty_notional = dirty_100 / scale if scale > 0 else zero
        base_risk = compute_risk_measures(
            dirty_per_100=dirty_100,
            dirty_notional=dirty_notional,
            accrued_per_100=prep.accrued_per_100,
            street_yield_dec=y_street_dec,
            freq=prep.street_freq,
            t_periods=prep.t_periods,
            pvs_per_100=y_pvs_100,
            price_fn_from_street_yield=lambda y: _price_and_deriv_from_street_yield(prep, y)[0],
            simple_final_period=prep.simple_final_period,
        )
        # Effective duration and convexity via +/-10 bps parallel curve bump (RSK-3)
        bump = Decimal("0.001")
        snap_up = bump_snapshot_curve(snapshot, curve.curve_id, bump)
        snap_dn = bump_snapshot_curve(snapshot, curve.curve_id, -bump)
        _, dfs_up = _curve_times_and_base_dfs(
            select_curve(snap_up, curve.curve_id), request.settlement_date, pay_dates
        )
        _, dfs_dn = _curve_times_and_base_dfs(
            select_curve(snap_dn, curve.curve_id), request.settlement_date, pay_dates
        )
        p_up, _, _, _ = _curve_price_and_deriv_z(prep, t_curve_years, dfs_up, z_dec)
        p_dn, _, _, _ = _curve_price_and_deriv_z(prep, t_curve_years, dfs_dn, z_dec)
        if dirty_100 > zero:
            eff_dur = (p_dn - p_up) / (Decimal("2") * dirty_100 * bump)
            eff_conv = (p_dn + p_up - Decimal("2") * dirty_100) / (dirty_100 * bump * bump)
        else:
            eff_dur = zero
            eff_conv = zero
        risk = RiskMeasures(
            macaulay_duration=base_risk.macaulay_duration,
            modified_duration=base_risk.modified_duration,
            convexity=base_risk.convexity,
            dv01_per_100=base_risk.dv01_per_100,
            dv01_per_notional=base_risk.dv01_per_notional,
            price_yield_elasticity=base_risk.price_yield_elasticity,
            scenarios=base_risk.scenarios,
            effective_duration=eff_dur,
            effective_convexity=eff_conv,
        )

        valued_rows: list[CashflowRow] = []
        for row, t_p, t_y, df, pv_100 in zip(
            prep.view.remaining_rows,
            prep.t_periods,
            t_curve_years,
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
            explain_steps = (
                {
                    "step": "curve_discounting",
                    "detail": (
                        f"Curve '{curve.curve_id}' (as_of={curve.as_of.isoformat()}, "
                        f"interp={curve.interpolation}, dc={curve.day_count}), "
                        f"z_spread={z_bps:.6f} bps; P_dirty={dirty_100:.8f}, P_clean={clean_100:.8f}"
                    ),
                },
            )

        out_payload: dict[str, Any] = {
            "instrument_id": bond.instrument_id,
            "settlement_date": request.settlement_date.isoformat(),
            "mode": request.mode,
            "clean_price": rounding.quantize_str(clean_100, rounding.price_dp),
            "accrued_interest": rounding.quantize_str(prep.accrued_per_100, rounding.accrued_dp),
            "dirty_price": rounding.quantize_str(dirty_100, rounding.price_dp),
            "yield_pct": rounding.quantize_str(yield_out_pct, rounding.yield_dp),
            "z_spread_bps": rounding.quantize_str(z_bps, rounding.yield_dp),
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
            z_spread_bps=z_bps,
            risk=risk,
            cashflows=valued_table,
            warnings=snapshot.warnings,
            input_hash=input_hash,
            output_hash=sha256_canonical(out_payload, rounding),
            engine="reference",
            engine_version=ENGINE_VERSION,
            rounding_policy=rounding.to_dict(),
            explain_steps=explain_steps,
        )
