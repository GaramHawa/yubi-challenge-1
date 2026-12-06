"""High-throughput vectorised NumPy pricing engine and CSR table layout (PRC-2, PRC-6)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from bondengine.config import FAST_PRICE_TOL, SOLVER_MAX_ITER
from bondengine.domain.results import Curve
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.market.curves import curve_discount_factor
from bondengine.pricing.prep import PreparedCashflows, prepare_cashflows
from bondengine.schedule.cache import DEFAULT_SCHEDULE_CACHE, ScheduleCache
from bondengine.schedule.generator import generate_schedule


@dataclass(frozen=True)
class FlattenedBatchTable:
    """CSR structure-of-arrays layout for vectorised NumPy pricing across a batch (PRC-2)."""

    n_bonds: int
    offsets: NDArray[np.int64]
    bond_idx: NDArray[np.int32]
    t_periods: NDArray[np.float64]
    t_years: NDArray[np.float64]
    cf_total: NDArray[np.float64]
    accrued_per_100: NDArray[np.float64]
    street_freq: NDArray[np.float64]
    simple_final_mask: NDArray[np.bool_]
    scale: NDArray[np.float64]
    has_cf_mask: NDArray[np.bool_]
    coupon_rate_dec: NDArray[np.float64]

    def total_cf_bytes(self) -> int:
        """Total bytes consumed by per-cashflow arrays."""
        return int(
            self.bond_idx.nbytes
            + self.t_periods.nbytes
            + self.t_years.nbytes
            + self.cf_total.nbytes
        )

    def bytes_per_cashflow_row(self) -> float:
        """Average bytes per cash-flow row (PERF-6)."""
        n_cf = int(self.cf_total.size)
        if n_cf == 0:
            return 0.0
        per_bond_bytes = (
            self.offsets.nbytes
            + self.accrued_per_100.nbytes
            + self.street_freq.nbytes
            + self.simple_final_mask.nbytes
            + self.scale.nbytes
            + self.has_cf_mask.nbytes
            + self.coupon_rate_dec.nbytes
        )
        return float((self.total_cf_bytes() + per_bond_bytes) / n_cf)


def build_fast_table(
    bonds: Sequence[TermSheet],
    requests: Sequence[ValuationRequest],
    cache: ScheduleCache | None = DEFAULT_SCHEDULE_CACHE,
) -> tuple[FlattenedBatchTable, list[PreparedCashflows]]:
    """Build a CSR `FlattenedBatchTable` from validated TermSheets and ValuationRequests."""
    n_bonds = len(bonds)
    preps: list[PreparedCashflows] = []
    total_cfs = 0
    for bond, req in zip(bonds, requests, strict=True):
        table = generate_schedule(bond, cache=cache)
        prep = prepare_cashflows(
            bond,
            table,
            req.settlement_date,
            final_period_simple_interest=req.final_period_simple_interest,
        )
        preps.append(prep)
        total_cfs += len(prep.view.remaining_rows)

    offsets = np.zeros(n_bonds + 1, dtype=np.int64)
    bond_idx = np.empty(total_cfs, dtype=np.int32)
    t_periods = np.empty(total_cfs, dtype=np.float64)
    t_years = np.empty(total_cfs, dtype=np.float64)
    cf_total = np.empty(total_cfs, dtype=np.float64)

    accrued_per_100 = np.zeros(n_bonds, dtype=np.float64)
    street_freq = np.ones(n_bonds, dtype=np.float64)
    simple_final_mask = np.zeros(n_bonds, dtype=np.bool_)
    scale = np.zeros(n_bonds, dtype=np.float64)
    has_cf_mask = np.zeros(n_bonds, dtype=np.bool_)
    coupon_rate_dec = np.zeros(n_bonds, dtype=np.float64)

    cursor = 0
    for i, (bond, prep) in enumerate(zip(bonds, preps, strict=True)):
        n_rows = len(prep.view.remaining_rows)
        offsets[i] = cursor
        accrued_per_100[i] = float(prep.accrued_per_100)
        street_freq[i] = float(prep.street_freq)
        simple_final_mask[i] = prep.simple_final_period
        sc = 100.0 / float(prep.current_outstanding) if prep.current_outstanding > 0 else 0.0
        scale[i] = sc
        has_cf_mask[i] = n_rows > 0
        coupon_rate_dec[i] = float(bond.coupon_rate) / 100.0
        if n_rows > 0:
            end = cursor + n_rows
            bond_idx[cursor:end] = i
            for j, (row, tp, ty) in enumerate(
                zip(prep.view.remaining_rows, prep.t_periods, prep.t_years, strict=True)
            ):
                t_periods[cursor + j] = float(tp)
                t_years[cursor + j] = float(ty)
                cf_total[cursor + j] = float(row.total_amount) * sc
            cursor = end
    offsets[n_bonds] = cursor

    return (
        FlattenedBatchTable(
            n_bonds=n_bonds,
            offsets=offsets,
            bond_idx=bond_idx,
            t_periods=t_periods,
            t_years=t_years,
            cf_total=cf_total,
            accrued_per_100=accrued_per_100,
            street_freq=street_freq,
            simple_final_mask=simple_final_mask,
            scale=scale,
            has_cf_mask=has_cf_mask,
            coupon_rate_dec=coupon_rate_dec,
        ),
        preps,
    )


def quoted_to_street_yield_vec(
    y_quoted_dec: NDArray[np.float64],
    compounding: str,
    street_freq: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorised conversion from quoted yield (decimal) to street-convention yield."""
    if compounding == "street":
        return y_quoted_dec
    if compounding == "continuous":
        return (np.exp(y_quoted_dec / street_freq) - 1.0) * street_freq
    freq_map = {"annual": 1.0, "semi_annual": 2.0, "quarterly": 4.0, "monthly": 12.0}
    f_q = freq_map[compounding]
    per_period = np.power(1.0 + y_quoted_dec / f_q, f_q / street_freq)
    return (per_period - 1.0) * street_freq


def street_to_quoted_yield_vec(
    y_street_dec: NDArray[np.float64],
    compounding: str,
    street_freq: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorised conversion from street yield (decimal) to requested compounding."""
    if compounding == "street":
        return y_street_dec
    per_period = 1.0 + y_street_dec / street_freq
    if compounding == "continuous":
        return street_freq * np.log(per_period)
    freq_map = {"annual": 1.0, "semi_annual": 2.0, "quarterly": 4.0, "monthly": 12.0}
    f_q = freq_map[compounding]
    return (np.power(per_period, street_freq / f_q) - 1.0) * f_q


def price_and_deriv_from_yield_vec(
    table: FlattenedBatchTable,
    y_street_dec: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate dirty price per 100 and dP/dy_street across all bonds without Python CF loops."""
    n = table.n_bonds
    if n == 0 or table.cf_total.size == 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    r_per = y_street_dec / table.street_freq
    log_one_plus_r = np.log1p(r_per)
    log_cf = log_one_plus_r[table.bond_idx]
    df_cf = np.exp(-table.t_periods * log_cf)
    pv_cf = table.cf_total * df_cf

    dirty = np.bincount(table.bond_idx, weights=pv_cf, minlength=n)
    one_plus_r_cf = 1.0 + r_per[table.bond_idx]
    f_cf = table.street_freq[table.bond_idx]
    dpv_cf = -table.t_periods * pv_cf / (f_cf * one_plus_r_cf)
    deriv = np.bincount(table.bond_idx, weights=dpv_cf, minlength=n)

    if np.any(table.simple_final_mask):
        mask_b = table.simple_final_mask & table.has_cf_mask
        idx_b = np.nonzero(mask_b)[0]
        cf_idx = table.offsets[idx_b]
        w = table.t_periods[cf_idx]
        cf_val = table.cf_total[cf_idx]
        f_b = table.street_freq[idx_b]
        denom = 1.0 + w * y_street_dec[idx_b] / f_b
        dirty[idx_b] = cf_val / denom
        deriv[idx_b] = -cf_val * (w / f_b) / (denom * denom)

    return dirty, deriv


def price_with_risk_vec(
    table: FlattenedBatchTable,
    y_street_dec: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute dirty_100, d_mac, d_mod, convexity, dv01_100, df_cf, pv_cf vectorised."""
    n = table.n_bonds
    if n == 0 or table.cf_total.size == 0:
        z = np.zeros(n, dtype=np.float64)
        e = np.empty(0, dtype=np.float64)
        return z, z, z, z, z, e, e

    r_per = y_street_dec / table.street_freq
    log_one_plus_r = np.log1p(r_per)
    df_cf = np.exp(-table.t_periods * log_one_plus_r[table.bond_idx])
    pv_cf = table.cf_total * df_cf

    if np.any(table.simple_final_mask):
        mask_b = table.simple_final_mask & table.has_cf_mask
        idx_b = np.nonzero(mask_b)[0]
        cf_idx = table.offsets[idx_b]
        denom = 1.0 + table.t_periods[cf_idx] * y_street_dec[idx_b] / table.street_freq[idx_b]
        df_cf[cf_idx] = 1.0 / denom
        pv_cf[cf_idx] = table.cf_total[cf_idx] * df_cf[cf_idx]

    dirty = np.bincount(table.bond_idx, weights=pv_cf, minlength=n)
    f_cf = table.street_freq[table.bond_idx]
    mac_sum = np.bincount(table.bond_idx, weights=(table.t_periods / f_cf) * pv_cf, minlength=n)
    conv_sum = np.bincount(
        table.bond_idx, weights=pv_cf * table.t_periods * (table.t_periods + 1.0), minlength=n
    )

    safe_dirty = np.where(dirty > 0.0, dirty, 1.0)
    one_plus_r = 1.0 + r_per
    d_mac = np.where(dirty > 0.0, mac_sum / safe_dirty, 0.0)
    d_mod = np.where(dirty > 0.0, d_mac / one_plus_r, 0.0)
    conv = np.where(
        dirty > 0.0,
        conv_sum / (safe_dirty * table.street_freq * table.street_freq * one_plus_r * one_plus_r),
        0.0,
    )

    if np.any(table.simple_final_mask):
        mask_b = table.simple_final_mask & table.has_cf_mask
        idx_b = np.nonzero(mask_b)[0]
        cf_idx = table.offsets[idx_b]
        w = table.t_periods[cf_idx]
        f_b = table.street_freq[idx_b]
        t_yr = w / f_b
        denom_b = 1.0 + w * y_street_dec[idx_b] / f_b
        d_mac[idx_b] = t_yr
        d_mod[idx_b] = t_yr / denom_b
        conv[idx_b] = 2.0 * (t_yr * t_yr) / (denom_b * denom_b)

    dv01_100 = d_mod * dirty * 0.0001
    return dirty, d_mac, d_mod, conv, dv01_100, df_cf, pv_cf


def solve_yield_vec(
    table: FlattenedBatchTable,
    target_dirty: NDArray[np.float64],
    tol_price: float = FAST_PRICE_TOL,
    max_iter: int = SOLVER_MAX_ITER,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Vectorised safeguarded Newton-Raphson solver for yield from dirty price (PRC-6)."""
    n = table.n_bonds
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.bool_)

    f = table.street_freq
    lower_bound = -f
    if np.any(table.simple_final_mask):
        mask_b = table.simple_final_mask & table.has_cf_mask
        idx_b = np.nonzero(mask_b)[0]
        cf_idx = table.offsets[idx_b]
        w = np.maximum(table.t_periods[cf_idx], 1e-12)
        lower_bound[idx_b] = np.maximum(lower_bound[idx_b], -f[idx_b] / w)

    valid_target = table.has_cf_mask & (target_dirty > 0.0) & np.isfinite(target_dirty)
    lo = np.maximum(table.coupon_rate_dec, lower_bound + 0.01)
    lo = np.where(valid_target, lo, 0.0)

    for _ in range(60):
        f_lo, _ = price_and_deriv_from_yield_vec(table, lo)
        need = valid_target & (f_lo < target_dirty)
        if not np.any(need):
            break
        lo = np.where(need, lower_bound + 0.5 * (lo - lower_bound), lo)

    hi = np.maximum(lo + 0.05, 0.10)
    for _ in range(60):
        f_hi, _ = price_and_deriv_from_yield_vec(table, hi)
        need = valid_target & (f_hi > target_dirty)
        if not np.any(need):
            break
        hi = np.where(need, hi * 2.0 + 0.25, hi)

    y = np.where(
        valid_target & (table.coupon_rate_dec > lo) & (table.coupon_rate_dec < hi),
        table.coupon_rate_dec,
        0.5 * (lo + hi),
    )
    converged = ~valid_target
    active = valid_target.copy()

    for _ in range(max_iter):
        if not np.any(active):
            break
        fx, dfx = price_and_deriv_from_yield_vec(table, y)
        diff = fx - target_dirty
        lo = np.where(active & (diff > 0.0), y, lo)
        hi = np.where(active & (diff <= 0.0), y, hi)

        done_now = active & ((np.abs(diff) <= tol_price) | ((hi - lo) <= 1e-13))
        converged = converged | done_now
        active = active & ~done_now
        if not np.any(active):
            break

        with np.errstate(divide="ignore", invalid="ignore"):
            cand = y - diff / dfx
        inside = np.isfinite(cand) & (cand > lo) & (cand < hi)
        y_next = np.where(inside, cand, 0.5 * (lo + hi))
        y = np.where(active, y_next, y)

    final_fx, _ = price_and_deriv_from_yield_vec(table, y)
    converged = converged | (valid_target & (np.abs(final_fx - target_dirty) <= tol_price * 100.0))
    ok_mask = converged & valid_target
    return y, ok_mask


def evaluate_curve_vec(
    curve: Curve,
    t_years: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorised discount factor evaluation on a Curve matching `curve_discount_factor`."""
    tenors = np.array([float(n.tenor_years) for n in curve.nodes], dtype=np.float64)
    rates = np.array([float(n.rate) for n in curve.nodes], dtype=np.float64)
    t_pos = np.maximum(t_years, 0.0)

    if curve.interpolation == "linear_zero":
        r = np.interp(t_pos, tenors, rates)
        return np.where(t_pos <= 0.0, 1.0, np.exp(-r * t_pos))

    if curve.interpolation == "loglinear_df":
        ln_dfs = -rates * tenors
        ln_df_interp = np.interp(t_pos, tenors, ln_dfs)
        below = (t_pos > 0.0) & (t_pos <= tenors[0])
        above = t_pos >= tenors[-1]
        df = np.exp(ln_df_interp)
        df = np.where(below, np.exp(-rates[0] * t_pos), df)
        df = np.where(above, np.exp(-rates[-1] * t_pos), df)
        return np.where(t_pos <= 0.0, 1.0, df)

    out = np.empty(t_pos.shape, dtype=np.float64)
    for idx in np.ndindex(t_pos.shape):
        out[idx] = float(curve_discount_factor(curve, Decimal(repr(float(t_pos[idx])))))
    return out
