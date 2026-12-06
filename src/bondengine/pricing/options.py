"""Callable/puttable yield-to-call/put/worst and effective duration/convexity [P1] (PRC-3.6, RSK-3)."""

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
from bondengine.domain.enums import PricingMode
from bondengine.domain.results import (
    CashflowRow,
    CashflowTable,
    Curve,
    CurveNode,
    MarketSnapshot,
    PricingResult,
)
from bondengine.domain.term_sheet import OptionExercise, TermSheet, ValuationRequest
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.io.hashing import sha256_canonical
from bondengine.pricing.analytics import compute_risk_measures
from bondengine.pricing.prep import (
    effective_street_freq,
    prepare_cashflows,
    street_to_quoted_yield,
)
from bondengine.pricing.reference import _price_and_deriv_from_street_yield
from bondengine.pricing.solver import safeguarded_newton_decimal
from bondengine.schedule.cache import DEFAULT_SCHEDULE_CACHE, ScheduleCache
from bondengine.schedule.generator import generate_schedule


def _truncated_schedule_to_exercise(
    bond: TermSheet,
    exercise: OptionExercise,
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
) -> TermSheet:
    """Construct an equivalent TermSheet maturing at `exercise.exercise_date` with `exercise_price`."""
    return TermSheet(
        instrument_id=bond.instrument_id,
        kind=bond.kind if bond.kind != "amortizing" else "fixed",
        currency=bond.currency,
        face_value=bond.face_value,
        issue_date=bond.issue_date,
        maturity_date=exercise.exercise_date,
        coupon_rate=bond.coupon_rate,
        frequency=bond.frequency,
        day_count=bond.day_count,
        business_day_convention=bond.business_day_convention,
        maturity_business_day_convention=bond.maturity_business_day_convention,
        calendar_spec=bond.calendar_spec,
        calendar=bond.calendar,
        end_of_month=bond.end_of_month,
        accrual_adjustment=bond.accrual_adjustment,
        redemption_pct=exercise.exercise_price,
        first_coupon_date=bond.first_coupon_date
        if bond.first_coupon_date and bond.first_coupon_date < exercise.exercise_date
        else None,
        penultimate_coupon_date=None,
        coupon_schedule=tuple(s for s in bond.coupon_schedule if s.from_date < exercise.exercise_date),
        amortization=(),
        equal_installments=None,
        ex_coupon_days=bond.ex_coupon_days,
        floating=bond.floating,
        options=(),
        settlement_lag_days=bond.settlement_lag_days,
    )


def price_yield_to_option(
    bond: TermSheet,
    request: ValuationRequest,
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
    rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY,
) -> PricingResult:
    """Compute yield-to-call, yield-to-put, or yield-to-worst across exercise dates and maturity."""
    with localcontext(make_decimal_context()):
        hundred = Decimal("100")
        zero = Decimal("0")
        full_table = generate_schedule(bond, cache=cache)
        prep_mat = prepare_cashflows(
            bond,
            full_table,
            request.settlement_date,
            final_period_simple_interest=request.final_period_simple_interest,
        )

        if request.clean_price is not None:
            clean_100 = request.clean_price
            dirty_100 = clean_100 + prep_mat.accrued_per_100
        else:
            assert request.dirty_price is not None
            dirty_100 = request.dirty_price
            clean_100 = dirty_100 - prep_mat.accrued_per_100

        candidates: list[tuple[date, str, TermSheet]] = []
        if request.mode in (PricingMode.YIELD_TO_CALL.value, PricingMode.YIELD_TO_WORST.value):
            for opt in bond.options:
                if opt.option_type == "call" and opt.exercise_date > request.settlement_date:
                    candidates.append(
                        (opt.exercise_date, "call", _truncated_schedule_to_exercise(bond, opt, cache))
                    )
        if request.mode in (PricingMode.YIELD_TO_PUT.value, PricingMode.YIELD_TO_WORST.value):
            for opt in bond.options:
                if opt.option_type == "put" and opt.exercise_date > request.settlement_date:
                    candidates.append(
                        (opt.exercise_date, "put", _truncated_schedule_to_exercise(bond, opt, cache))
                    )
        if request.mode == PricingMode.YIELD_TO_WORST.value:
            candidates.append((bond.maturity_date, "maturity", bond))

        if not candidates:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="options",
                message=f"No valid exercise dates after settlement for mode '{request.mode}'.",
            )

        best_yield_quoted: Decimal | None = None
        best_yield_street: Decimal = zero
        best_date: date = bond.maturity_date
        best_type: str = "maturity"
        best_prep = prep_mat
        best_table = full_table

        for ex_date, ex_type, cand_bond in candidates:
            cand_table = generate_schedule(cand_bond, cache=cache)
            cand_prep = prepare_cashflows(
                cand_bond,
                cand_table,
                request.settlement_date,
                final_period_simple_interest=request.final_period_simple_interest,
            )
            if not cand_prep.view.remaining_rows:
                continue
            f_s = Decimal(effective_street_freq(cand_bond))
            lb = -f_s
            if cand_prep.simple_final_period and cand_prep.t_periods[0] > 0:
                lb = max(lb, -f_s / cand_prep.t_periods[0])
            guess = cand_bond.coupon_rate / hundred
            if guess <= lb:
                guess = Decimal("0.05")
            cand_dirty = clean_100 + cand_prep.accrued_per_100

            def _eval_cand(y: Decimal, p: Any = cand_prep) -> tuple[Decimal, Decimal]:
                return _price_and_deriv_from_street_yield(p, y)[:2]

            y_street = safeguarded_newton_decimal(
                _eval_cand,
                target=cand_dirty,
                lower_bound_exclusive=lb,
                initial_guess=guess,
                field="clean_price",
            )
            y_quoted = street_to_quoted_yield(y_street, request.compounding, cand_prep.street_freq)
            if best_yield_quoted is None or y_quoted < best_yield_quoted:
                best_yield_quoted = y_quoted
                best_yield_street = y_street
                best_date = ex_date
                best_type = ex_type
                best_prep = cand_prep
                best_table = cand_table

        assert best_yield_quoted is not None
        yield_out_pct = best_yield_quoted * hundred
        _, _, dfs, pvs_100 = _price_and_deriv_from_street_yield(best_prep, best_yield_street)
        scale = hundred / best_prep.current_outstanding if best_prep.current_outstanding > 0 else zero
        dirty_notional = dirty_100 / scale if scale > 0 else zero
        risk = compute_risk_measures(
            dirty_per_100=dirty_100,
            dirty_notional=dirty_notional,
            accrued_per_100=best_prep.accrued_per_100,
            street_yield_dec=best_yield_street,
            freq=best_prep.street_freq,
            t_periods=best_prep.t_periods,
            pvs_per_100=pvs_100,
            price_fn_from_street_yield=lambda y: _price_and_deriv_from_street_yield(best_prep, y)[0],
            simple_final_period=best_prep.simple_final_period,
        )

        valued_rows = tuple(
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
                present_value=pv_100 / scale if scale > 0 else zero,
            )
            for row, t_p, t_y, df, pv_100 in zip(
                best_prep.view.remaining_rows,
                best_prep.t_periods,
                best_prep.t_years,
                dfs,
                pvs_100,
                strict=True,
            )
        )
        in_hash = sha256_canonical(
            {
                "bond_hash": full_table.schedule_hash,
                "settlement_date": request.settlement_date.isoformat(),
                "mode": request.mode,
                "clean_price": clean_100,
            },
            rounding,
        )
        out_payload: dict[str, Any] = {
            "instrument_id": bond.instrument_id,
            "mode": request.mode,
            "yield_pct": rounding.quantize_str(yield_out_pct, rounding.yield_dp),
            "exercise_date": best_date.isoformat(),
            "exercise_type": best_type,
        }
        return PricingResult(
            instrument_id=bond.instrument_id,
            settlement_date=request.settlement_date,
            mode=request.mode,
            clean_price=clean_100,
            accrued_interest=best_prep.accrued_per_100,
            dirty_price=dirty_100,
            yield_pct=yield_out_pct,
            compounding=request.compounding,
            z_spread_bps=None,
            risk=risk,
            cashflows=CashflowTable(
                instrument_id=bond.instrument_id,
                rows=valued_rows,
                schedule_hash=best_table.schedule_hash,
            ),
            warnings=(),
            input_hash=in_hash,
            output_hash=sha256_canonical(out_payload, rounding),
            engine="reference",
            engine_version=ENGINE_VERSION,
            rounding_policy=rounding.to_dict(),
            exercise_date=best_date,
            exercise_type=best_type,
        )


def bump_curve_parallel(curve: Curve, shift_dec: Decimal) -> Curve:
    """Create a new Curve with continuous zero rates shifted by `shift_dec`."""
    with localcontext(make_decimal_context()):
        shifted_nodes = tuple(
            CurveNode(tenor_years=n.tenor_years, rate=n.rate + shift_dec, node_date=n.node_date)
            for n in curve.nodes
        )
        return Curve(
            curve_id=curve.curve_id,
            as_of=curve.as_of,
            nodes=shifted_nodes,
            compounding=curve.compounding,
            day_count=curve.day_count,
            interpolation=curve.interpolation,
            rate_type=curve.rate_type,
        )


def bump_snapshot_curve(snapshot: MarketSnapshot, curve_id: str, shift_dec: Decimal) -> MarketSnapshot:
    """Return a copy of MarketSnapshot with `curve_id` parallel-shifted by `shift_dec`."""
    new_curves = dict(snapshot.curves)
    new_curves[curve_id] = bump_curve_parallel(snapshot.curves[curve_id], shift_dec)
    return MarketSnapshot(
        snapshot_id=snapshot.snapshot_id,
        as_of=snapshot.as_of,
        curves=new_curves,
        quotes=snapshot.quotes,
        fixings=snapshot.fixings,
        credit_spreads=snapshot.credit_spreads,
        warnings=snapshot.warnings,
        label=snapshot.label,
    )
