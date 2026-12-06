"""Single-bond fast engine entry points and dual-engine parity comparison (PRC-10)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bondengine.config import (
    DEFAULT_ROUNDING_POLICY,
    ENGINE_VERSION,
    FAST_PRICE_TOL,
    SOLVER_MAX_ITER,
    RoundingPolicy,
)
from bondengine.daycount.base import DAYCOUNT_REGISTRY
from bondengine.domain.enums import PricingMode
from bondengine.domain.results import (
    CashflowRow,
    CashflowTable,
    MarketSnapshot,
    PricingResult,
    RiskMeasures,
    ScenarioPoint,
)
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.io.hashing import sha256_canonical
from bondengine.pricing.analytics import SCENARIO_SHIFTS_BPS
from bondengine.pricing.fast import (
    build_fast_table,
    evaluate_curve_vec,
    price_and_deriv_from_yield_vec,
    price_with_risk_vec,
    quoted_to_street_yield_vec,
    solve_yield_vec,
    street_to_quoted_yield_vec,
)
from bondengine.pricing.reference import price_bond_reference
from bondengine.pricing.spread import price_bond_from_curve_reference, select_curve
from bondengine.schedule.cache import DEFAULT_SCHEDULE_CACHE, ScheduleCache


def _solve_zspread_single_fast(
    cf_total: NDArray[np.float64],
    base_df: NDArray[np.float64],
    t_years: NDArray[np.float64],
    target_dirty: float,
) -> float:
    """Safeguarded Newton-Raphson solver for Z-spread in float64."""
    if target_dirty <= 0.0:
        raise BondEngineError(
            code=ErrorCode.OUT_OF_RANGE,
            field="clean_price",
            message="Target price must be strictly positive for Z-spread.",
        )

    def eval_z(z: float) -> tuple[float, float]:
        dfs = base_df * np.exp(-z * t_years)
        pvs = cf_total * dfs
        return float(np.sum(pvs)), float(np.sum(-t_years * pvs))

    lo, hi = -0.1, 0.1
    while eval_z(lo)[0] < target_dirty:
        lo = lo * 2.0 - 0.1
        if lo < -20.0:
            raise BondEngineError(
                code=ErrorCode.OUT_OF_RANGE, field="z_spread_bps", message="Target too high."
            )
    while eval_z(hi)[0] > target_dirty:
        hi = hi * 2.0 + 0.1
        if hi > 20.0:
            raise BondEngineError(
                code=ErrorCode.OUT_OF_RANGE, field="z_spread_bps", message="Target too low."
            )

    z = 0.0 if lo < 0.0 < hi else 0.5 * (lo + hi)
    for _ in range(SOLVER_MAX_ITER):
        fz, dfz = eval_z(z)
        diff = fz - target_dirty
        if diff > 0.0:
            lo = z
        else:
            hi = z
        if abs(diff) <= FAST_PRICE_TOL:
            return z
        if (hi - lo) <= 1e-13:
            return 0.5 * (lo + hi)
        cand = z - diff / dfz if dfz != 0.0 else 0.5 * (lo + hi)
        z = cand if lo < cand < hi else 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def price_bond_fast(
    bond: TermSheet,
    request: ValuationRequest,
    snapshot: MarketSnapshot | None = None,
    curve_id: str | None = None,
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
    rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY,
) -> PricingResult:
    """Price a single bond using the vectorised NumPy fast engine (PRC-2, PRC-10)."""
    table_csr, preps = build_fast_table([bond], [request], cache=cache)
    prep = preps[0]
    zero = Decimal("0")

    input_payload: dict[str, Any] = {
        "bond_hash": prep.view.remaining_rows[0].period_start.isoformat()
        if prep.view.remaining_rows
        else "empty",
        "settlement_date": request.settlement_date.isoformat(),
        "mode": request.mode,
        "yield_pct": request.yield_pct,
        "clean_price": request.clean_price,
        "dirty_price": request.dirty_price,
        "z_spread_bps": request.z_spread_bps,
        "compounding": request.compounding,
        "final_period_simple_interest": request.final_period_simple_interest,
    }
    if snapshot is not None:
        input_payload["snapshot_id"] = snapshot.snapshot_id
    input_hash = sha256_canonical(input_payload, rounding)

    if not prep.view.remaining_rows:
        empty_table = CashflowTable(instrument_id=bond.instrument_id, rows=())
        return PricingResult(
            instrument_id=bond.instrument_id,
            settlement_date=request.settlement_date,
            mode=request.mode,
            clean_price=zero,
            accrued_interest=zero,
            dirty_price=zero,
            yield_pct=request.yield_pct,
            compounding=request.compounding,
            z_spread_bps=request.z_spread_bps,
            risk=None,
            cashflows=empty_table,
            warnings=("NO_REMAINING_CASHFLOWS",),
            input_hash=input_hash,
            output_hash=sha256_canonical({"clean_price": "0"}, rounding),
            engine="fast",
            engine_version=ENGINE_VERSION,
            rounding_policy=rounding.to_dict(),
        )

    z_bps_dec: Decimal | None = None
    accrued_f = float(table_csr.accrued_per_100[0])

    if request.mode == PricingMode.PRICE_FROM_YIELD.value:
        assert request.yield_pct is not None
        y_q = np.array([float(request.yield_pct) / 100.0], dtype=np.float64)
        y_s = quoted_to_street_yield_vec(y_q, request.compounding, table_csr.street_freq)
        dirty_arr, d_mac_a, d_mod_a, conv_a, dv01_a, df_cf, pv_cf = price_with_risk_vec(
            table_csr, y_s
        )
        dirty_f = float(dirty_arr[0])
        clean_f = dirty_f - accrued_f
        yield_out_f = float(request.yield_pct)
    elif request.mode in (PricingMode.YIELD_FROM_CLEAN.value, PricingMode.YIELD_FROM_DIRTY.value):
        if request.mode == PricingMode.YIELD_FROM_CLEAN.value:
            assert request.clean_price is not None
            clean_f = float(request.clean_price)
            dirty_f = clean_f + accrued_f
        else:
            assert request.dirty_price is not None
            dirty_f = float(request.dirty_price)
            clean_f = dirty_f - accrued_f
        y_s, ok_mask = solve_yield_vec(table_csr, np.array([dirty_f], dtype=np.float64))
        if not bool(ok_mask[0]):
            raise BondEngineError(
                code=ErrorCode.OUT_OF_RANGE,
                field="clean_price" if request.mode == PricingMode.YIELD_FROM_CLEAN.value else "dirty_price",
                message="Fast solver failed to converge for target price.",
            )
        y_q = street_to_quoted_yield_vec(y_s, request.compounding, table_csr.street_freq)
        yield_out_f = float(y_q[0]) * 100.0
        _, d_mac_a, d_mod_a, conv_a, dv01_a, df_cf, pv_cf = price_with_risk_vec(table_csr, y_s)
    elif request.mode in (PricingMode.PRICE_FROM_CURVE.value, PricingMode.SPREAD_FROM_PRICE.value):
        if snapshot is None:
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field="snapshot",
                message=f"Mode '{request.mode}' requires a MarketSnapshot.",
            )
        curve = select_curve(snapshot, curve_id)
        if request.settlement_date < curve.as_of:
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field="settlement_date",
                message="Settlement date cannot precede curve as_of date.",
            )
        dc_conv = DAYCOUNT_REGISTRY.get(curve.day_count)
        t_settle = float(dc_conv.year_fraction(curve.as_of, request.settlement_date))
        df_settle = float(evaluate_curve_vec(curve, np.array([t_settle], dtype=np.float64))[0])
        t_from_settle = np.array(
            [
                float(dc_conv.year_fraction(request.settlement_date, r.pay_date))
                for r in prep.view.remaining_rows
            ],
            dtype=np.float64,
        )
        t_from_asof = np.array(
            [float(dc_conv.year_fraction(curve.as_of, r.pay_date)) for r in prep.view.remaining_rows],
            dtype=np.float64,
        )
        base_df = evaluate_curve_vec(curve, t_from_asof) / df_settle
        if request.mode == PricingMode.PRICE_FROM_CURVE.value:
            z_bps_f = float(request.z_spread_bps) if request.z_spread_bps is not None else 0.0
            z_dec_f = z_bps_f / 10000.0
            df_cf = base_df * np.exp(-z_dec_f * t_from_settle)
            pv_cf = table_csr.cf_total * df_cf
            dirty_f = float(np.sum(pv_cf))
            clean_f = dirty_f - accrued_f
        else:
            if request.clean_price is not None:
                clean_f = float(request.clean_price)
                dirty_f = clean_f + accrued_f
            else:
                assert request.dirty_price is not None
                dirty_f = float(request.dirty_price)
                clean_f = dirty_f - accrued_f
            z_dec_f = _solve_zspread_single_fast(
                table_csr.cf_total, base_df, t_from_settle, dirty_f
            )
            z_bps_f = z_dec_f * 10000.0
            df_cf = base_df * np.exp(-z_dec_f * t_from_settle)
            pv_cf = table_csr.cf_total * df_cf
        z_bps_dec = Decimal(repr(z_bps_f))
        y_s, _ = solve_yield_vec(table_csr, np.array([dirty_f], dtype=np.float64))
        y_q = street_to_quoted_yield_vec(y_s, request.compounding, table_csr.street_freq)
        yield_out_f = float(y_q[0]) * 100.0
        _, d_mac_a, d_mod_a, conv_a, dv01_a, _, _ = price_with_risk_vec(table_csr, y_s)
    else:
        raise BondEngineError(
            code=ErrorCode.VALIDATION_ERROR,
            field="mode",
            message=f"Mode '{request.mode}' is not supported in fast engine.",
        )

    clean_dec = Decimal(repr(clean_f))
    accrued_dec = Decimal(repr(accrued_f))
    dirty_dec = Decimal(repr(dirty_f))
    yield_dec = Decimal(repr(yield_out_f))
    scale_f = float(table_csr.scale[0])
    d_mod_f = float(d_mod_a[0])
    conv_f = float(conv_a[0])

    shifts = np.array(SCENARIO_SHIFTS_BPS, dtype=np.float64)
    dys = shifts / 10000.0
    scenarios: list[ScenarioPoint] = []
    for s_bps, dy in zip(SCENARIO_SHIFTS_BPS, dys, strict=True):
        ys_shifted = np.array([float(y_s[0]) + float(dy)], dtype=np.float64)
        if 1.0 + ys_shifted[0] / float(table_csr.street_freq[0]) <= 0.0:
            continue
        p_sh, _ = price_and_deriv_from_yield_vec(table_csr, ys_shifted)
        p_sh_f = float(p_sh[0])
        act = p_sh_f - dirty_f
        app = -d_mod_f * dirty_f * float(dy) + 0.5 * conv_f * dirty_f * float(dy) * float(dy)
        scenarios.append(
            ScenarioPoint(
                shift_bps=s_bps,
                shifted_yield_pct=Decimal(repr(float(ys_shifted[0]) * 100.0)),
                dirty_price=Decimal(repr(p_sh_f)),
                clean_price=Decimal(repr(p_sh_f - accrued_f)),
                actual_change=Decimal(repr(act)),
                approx_change=Decimal(repr(app)),
                approx_error=Decimal(repr(act - app)),
            )
        )

    risk = RiskMeasures(
        macaulay_duration=Decimal(repr(float(d_mac_a[0]))),
        modified_duration=Decimal(repr(d_mod_f)),
        convexity=Decimal(repr(conv_f)),
        dv01_per_100=Decimal(repr(float(dv01_a[0]))),
        dv01_per_notional=Decimal(repr(float(dv01_a[0]) / scale_f if scale_f > 0 else 0.0)),
        price_yield_elasticity=Decimal(repr(-d_mod_f * float(y_s[0]))),
        scenarios=tuple(scenarios),
    )

    valued_rows: list[CashflowRow] = []
    for idx, (row, tp, ty) in enumerate(
        zip(prep.view.remaining_rows, prep.t_periods, prep.t_years, strict=True)
    ):
        pv_not = float(pv_cf[idx]) / scale_f if scale_f > 0 else 0.0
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
                t_periods=tp,
                t_years=ty,
                discount_factor=Decimal(repr(float(df_cf[idx]))),
                present_value=Decimal(repr(pv_not)),
            )
        )

    warnings_list: list[str] = []
    if float(y_s[0]) < 0.0:
        warnings_list.append("NEGATIVE_YIELD")
    if snapshot is not None:
        warnings_list.extend(snapshot.warnings)

    out_payload: dict[str, Any] = {
        "instrument_id": bond.instrument_id,
        "settlement_date": request.settlement_date.isoformat(),
        "mode": request.mode,
        "clean_price": rounding.quantize_str(clean_dec, rounding.price_dp),
        "accrued_interest": rounding.quantize_str(accrued_dec, rounding.accrued_dp),
        "dirty_price": rounding.quantize_str(dirty_dec, rounding.price_dp),
        "yield_pct": rounding.quantize_str(yield_dec, rounding.yield_dp),
        "compounding": request.compounding,
    }
    return PricingResult(
        instrument_id=bond.instrument_id,
        settlement_date=request.settlement_date,
        mode=request.mode,
        clean_price=clean_dec,
        accrued_interest=accrued_dec,
        dirty_price=dirty_dec,
        yield_pct=yield_dec,
        compounding=request.compounding,
        z_spread_bps=z_bps_dec,
        risk=risk,
        cashflows=CashflowTable(instrument_id=bond.instrument_id, rows=tuple(valued_rows)),
        warnings=tuple(warnings_list),
        input_hash=input_hash,
        output_hash=sha256_canonical(out_payload, rounding),
        engine="fast",
        engine_version=ENGINE_VERSION,
        rounding_policy=rounding.to_dict(),
    )


def price_bond_both(
    bond: TermSheet,
    request: ValuationRequest,
    snapshot: MarketSnapshot | None = None,
    curve_id: str | None = None,
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
    rounding: RoundingPolicy = DEFAULT_ROUNDING_POLICY,
) -> tuple[PricingResult, PricingResult, dict[str, Any]]:
    """Run both reference and fast engines and report parity differences (PRC-10, INV-03)."""
    if request.mode in (PricingMode.PRICE_FROM_CURVE.value, PricingMode.SPREAD_FROM_PRICE.value):
        if snapshot is None:
            raise BondEngineError(
                code=ErrorCode.INVALID_MARKET_DATA,
                field="snapshot",
                message=f"Mode '{request.mode}' requires a MarketSnapshot.",
            )
        ref = price_bond_from_curve_reference(
            bond, request, snapshot, curve_id=curve_id, cache=cache, rounding=rounding
        )
    else:
        ref = price_bond_reference(bond, request, cache=cache, rounding=rounding)

    fast = price_bond_fast(
        bond, request, snapshot=snapshot, curve_id=curve_id, cache=cache, rounding=rounding
    )
    clean_diff = abs(ref.clean_price - fast.clean_price)
    dirty_diff = abs(ref.dirty_price - fast.dirty_price)
    accrued_diff = abs(ref.accrued_interest - fast.accrued_interest)
    yield_diff = (
        abs(ref.yield_pct - fast.yield_pct)
        if ref.yield_pct is not None and fast.yield_pct is not None
        else Decimal("0")
    )
    z_diff = (
        abs(ref.z_spread_bps - fast.z_spread_bps)
        if ref.z_spread_bps is not None and fast.z_spread_bps is not None
        else Decimal("0")
    )
    within_inv03 = clean_diff <= Decimal("1e-8") and (yield_diff / Decimal("100")) <= Decimal("1e-10")
    parity = {
        "clean_abs_diff": str(clean_diff),
        "dirty_abs_diff": str(dirty_diff),
        "accrued_abs_diff": str(accrued_diff),
        "yield_pct_abs_diff": str(yield_diff),
        "z_spread_bps_abs_diff": str(z_diff),
        "within_inv03": within_inv03,
    }
    return ref, fast, parity
