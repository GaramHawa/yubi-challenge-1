"""Demand curve, price-elasticity OLS & bootstrap, clearing, and allotment (DEM-1..6)."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bondengine.config import DEFAULT_BOOTSTRAP_RESAMPLES, DEFAULT_BOOTSTRAP_SEED
from bondengine.domain.results import DemandAnalysis, DemandBid
from bondengine.domain.term_sheet import TermSheet, ValuationRequest
from bondengine.io.hashing import sha256_canonical
from bondengine.pricing.reference import price_bond_reference


def _classify_elasticity(e: float) -> str:
    """Classify elasticity as elastic, unit, or inelastic."""
    ae = abs(e)
    if abs(ae - 1.0) <= 1e-6:
        return "unit"
    return "elastic" if ae > 1.0 else "inelastic"


def _ols_simple(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float, float]:
    """Return (intercept, slope, r_squared) for 1D OLS y = a + b*x."""
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-18:
        return y_mean, 0.0, 0.0
    slope = float(np.dot(dx, dy) / sxx)
    intercept = y_mean - slope * x_mean
    y_hat = intercept + slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum(dy * dy))
    r2 = 1.0 if ss_tot <= 1e-18 else max(0.0, 1.0 - ss_res / ss_tot)
    return intercept, slope, r2


def _bootstrap_slope_ci(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """Vectorised percentile bootstrap 95% CI using PCG64(seed) (no SciPy)."""
    n = int(x.size)
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n, size=(n_resamples, n))
    xb = x[idx]
    yb = y[idx]
    x_mean = np.mean(xb, axis=1, keepdims=True)
    y_mean = np.mean(yb, axis=1, keepdims=True)
    dx = xb - x_mean
    dy = yb - y_mean
    sxx = np.sum(dx * dx, axis=1)
    sxy = np.sum(dx * dy, axis=1)
    valid = sxx > 1e-18
    if not np.any(valid):
        _, slope, _ = _ols_simple(x, y)
        return slope, slope
    slopes = sxy[valid] / sxx[valid]
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return float(lo), float(hi)


def _compute_allotments(
    bids: list[DemandBid],
    clearing_price: float,
    issue_size: float,
    lot_size: float,
) -> list[dict[str, Any]]:
    """Compute pro-rata whole-lot allotment with largest-remainder rounding and deterministic ties (DEM-4)."""
    above = [b for b in bids if float(b.price) > clearing_price and float(b.quantity_face) > 0]
    at_clear = [b for b in bids if float(b.price) == clearing_price and float(b.quantity_face) > 0]

    allotments: dict[int, float] = {}
    bid_to_idx = {id(b): i for i, b in enumerate(bids)}

    filled_above = 0.0
    for b in above:
        q_f = float(b.quantity_face)
        # Round to whole lots if needed (cap at bid)
        allot_lots = math.floor(q_f / lot_size + 1e-12)
        allot_qty = allot_lots * lot_size
        allotments[bid_to_idx[id(b)]] = allot_qty
        filled_above += allot_qty

    remainder_target = max(0.0, issue_size - filled_above)
    target_lots = math.floor(remainder_target / lot_size + 1e-12)
    sum_at = sum(float(b.quantity_face) for b in at_clear)

    marginal_records: list[tuple[int, DemandBid, int, int, float]] = []
    used_lots = 0
    for b in at_clear:
        q_f = float(b.quantity_face)
        max_lots = math.floor(q_f / lot_size + 1e-12)
        exact_lots = (remainder_target * (q_f / sum_at)) / lot_size if sum_at > 0 else 0.0
        base_lots = min(max_lots, math.floor(exact_lots + 1e-12))
        rem_frac = exact_lots - base_lots if base_lots < max_lots else -1.0
        used_lots += base_lots
        marginal_records.append((bid_to_idx[id(b)], b, base_lots, max_lots, rem_frac))

    leftover = max(0, target_lots - used_lots)
    # Largest-remainder tie-break: higher rem_frac, earlier timestamp, lower bidder_id
    ranked = sorted(
        marginal_records,
        key=lambda rec: (-rec[4], rec[1].timestamp, rec[1].bidder_id),
    )
    extra_lots: dict[int, int] = {rec[0]: 0 for rec in marginal_records}
    for rec in ranked:
        if leftover <= 0:
            break
        b_idx, _, base_lots, max_lots, _ = rec
        if base_lots + extra_lots[b_idx] < max_lots:
            extra_lots[b_idx] += 1
            leftover -= 1

    for b_idx, _, base_lots, _, _ in marginal_records:
        allotments[b_idx] = (base_lots + extra_lots[b_idx]) * lot_size

    out: list[dict[str, Any]] = []
    for i, b in enumerate(bids):
        allot_q = allotments.get(i, 0.0)
        q_f = float(b.quantity_face)
        out.append(
            {
                "bidder_id": b.bidder_id,
                "timestamp": b.timestamp,
                "price": round(float(b.price), 6),
                "bid_quantity": round(q_f, 6),
                "allotted_quantity": round(allot_q, 6),
                "fill_pct": round((allot_q / q_f * 100.0) if q_f > 0 else 0.0, 2),
            }
        )
    return out


def analyze_demand(
    bids: list[DemandBid],
    source_kind: str = "bid_book",
    bond: TermSheet | None = None,
    settlement_date: date | None = None,
    compounding: str = "street",
    issue_size: float | None = None,
    lot_size: float = 1.0,
    what_if_price: float | None = None,
    what_if_yield_pct: float | None = None,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> DemandAnalysis:
    """Run full demand-curve, elasticity, clearing, allotment, and what-if analysis (DEM-1..6)."""
    warnings: list[str] = []

    # Build demand curve points (DEM-1)
    by_price: dict[float, float] = {}
    for b in bids:
        p = float(b.price)
        q = float(b.quantity_face)
        if source_kind == "bid_book":
            by_price[p] = by_price.get(p, 0.0) + q
        else:
            # For historical observations, keep sum or mean? Usually distinct points; aggregate mean if duplicate p
            by_price.setdefault(p, 0.0)
            by_price[p] += q

    if source_kind == "history":
        counts: dict[float, int] = {}
        for b in bids:
            p = float(b.price)
            counts[p] = counts.get(p, 0) + 1
        for p in list(by_price.keys()):
            by_price[p] = by_price[p] / counts[p]

    sorted_prices = sorted(by_price.keys())
    demand_curve: list[dict[str, Any]] = []

    if source_kind == "bid_book":
        running_q = 0.0
        cum_by_price: dict[float, float] = {}
        for p in reversed(sorted_prices):
            running_q += by_price[p]
            cum_by_price[p] = running_q
        for p in sorted_prices:
            q_cum = cum_by_price[p]
            rev = (p / 100.0) * (min(q_cum, issue_size) if issue_size is not None else q_cum)
            demand_curve.append(
                {
                    "price": round(p, 6),
                    "incremental_quantity": round(by_price[p], 6),
                    "cumulative_demand": round(q_cum, 6),
                    "proceeds": round(rev, 6),
                }
            )
    else:
        for p in sorted_prices:
            q_val = by_price[p]
            rev = (p / 100.0) * (min(q_val, issue_size) if issue_size is not None else q_val)
            demand_curve.append(
                {
                    "price": round(p, 6),
                    "incremental_quantity": round(q_val, 6),
                    "cumulative_demand": round(q_val, 6),
                    "proceeds": round(rev, 6),
                }
            )

    # Filter positive-quantity points for elasticity estimation
    pos_points = [pt for pt in demand_curve if float(pt["cumulative_demand"]) > 0.0]

    # Arc (midpoint) elasticities (DEM-2)
    arc_elasticities: list[dict[str, Any]] = []
    for i in range(len(pos_points) - 1):
        p1 = float(pos_points[i]["price"])
        q1 = float(pos_points[i]["cumulative_demand"])
        p2 = float(pos_points[i + 1]["price"])
        q2 = float(pos_points[i + 1]["cumulative_demand"])
        q_mid = 0.5 * (q1 + q2)
        p_mid = 0.5 * (p1 + p2)
        pct_q = (q2 - q1) / q_mid if q_mid > 0 else 0.0
        pct_p = (p2 - p1) / p_mid if p_mid > 0 else 0.0
        e_arc = pct_q / pct_p if abs(pct_p) > 1e-15 else 0.0
        arc_elasticities.append(
            {
                "price_low": p1,
                "price_high": p2,
                "demand_at_low": q1,
                "demand_at_high": q2,
                "arc_elasticity": round(e_arc, 6),
                "classification": _classify_elasticity(e_arc),
            }
        )

    # Constant-elasticity & linear-demand OLS (DEM-2)
    if len(pos_points) < 3:
        reason = (
            f"Elasticity regression requires at least 3 distinct positive-quantity price levels; "
            f"found {len(pos_points)}."
        )
        warnings.append("FEWER_THAN_3_PRICE_LEVELS")
        const_fit: dict[str, Any] = {"available": False, "reason": reason}
        lin_fit: dict[str, Any] = {"available": False, "reason": reason}
    else:
        p_arr = np.array([float(pt["price"]) for pt in pos_points], dtype=np.float64)
        q_arr = np.array([float(pt["cumulative_demand"]) for pt in pos_points], dtype=np.float64)
        ln_p = np.log(p_arr)
        ln_q = np.log(q_arr)

        a_const, e_const, r2_const = _ols_simple(ln_p, ln_q)
        ci_lo, ci_hi = _bootstrap_slope_ci(ln_p, ln_q, bootstrap_resamples, bootstrap_seed)
        const_fit = {
            "available": True,
            "intercept_a": round(a_const, 8),
            "elasticity": round(e_const, 6),
            "r_squared": round(r2_const, 6),
            "ci_95_low": round(ci_lo, 6),
            "ci_95_high": round(ci_hi, 6),
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "classification": _classify_elasticity(e_const),
        }

        a_lin, b_lin, r2_lin = _ols_simple(p_arr, q_arr)
        point_el = []
        for p_v, q_v in zip(p_arr, q_arr, strict=True):
            q_hat = a_lin + b_lin * float(p_v)
            pe = (b_lin * float(p_v) / float(q_v)) if q_v > 0 else 0.0
            point_el.append(
                {
                    "price": round(float(p_v), 6),
                    "observed_demand": round(float(q_v), 6),
                    "fitted_demand": round(q_hat, 6),
                    "point_elasticity": round(pe, 6),
                    "classification": _classify_elasticity(pe),
                }
            )
        lin_rev_max_p = -a_lin / (2.0 * b_lin) if b_lin < -1e-15 else None
        lin_fit = {
            "available": True,
            "intercept_a": round(a_lin, 6),
            "slope_b": round(b_lin, 6),
            "r_squared": round(r2_lin, 6),
            "point_elasticities": point_el,
            "model_revenue_max_price": round(lin_rev_max_p, 6) if lin_rev_max_p is not None else None,
        }

    # Clearing & revenue (DEM-3)
    clearing: dict[str, Any] = {
        "issue_size": issue_size,
        "clearing_price": None,
        "cut_off_yield_pct": None,
        "oversubscription_ratio": None,
        "undersubscribed": False,
        "revenue_maximising_price": None,
        "max_proceeds": None,
    }
    allotments: list[dict[str, Any]] = []

    if demand_curve:
        rev_max_pt = max(demand_curve, key=lambda pt: (float(pt["proceeds"]), float(pt["price"])))
        clearing["revenue_maximising_price"] = rev_max_pt["price"]
        clearing["max_proceeds"] = rev_max_pt["proceeds"]

    if issue_size is not None and issue_size > 0 and demand_curve:
        eligible = [pt for pt in demand_curve if float(pt["cumulative_demand"]) >= issue_size]
        if not eligible:
            clearing["undersubscribed"] = True
            max_dem = max(float(pt["cumulative_demand"]) for pt in demand_curve)
            clearing["oversubscription_ratio"] = round(max_dem / issue_size, 6)
            warnings.append("UNDERSUBSCRIBED")
        else:
            best = max(eligible, key=lambda pt: float(pt["price"]))
            p_star = float(best["price"])
            q_star = float(best["cumulative_demand"])
            clearing["clearing_price"] = p_star
            clearing["oversubscription_ratio"] = round(q_star / issue_size, 6)
            if bond is not None and settlement_date is not None:
                try:
                    req_y = ValuationRequest(
                        settlement_date=settlement_date,
                        mode="yield_from_clean",
                        clean_price=Decimal(repr(p_star)),
                        compounding=compounding,
                    )
                    res_y = price_bond_reference(bond, req_y)
                    if res_y.yield_pct is not None:
                        clearing["cut_off_yield_pct"] = round(float(res_y.yield_pct), 6)
                except Exception:
                    clearing["cut_off_yield_pct"] = None
            if source_kind == "bid_book":
                allotments = _compute_allotments(bids, p_star, issue_size, lot_size)

    # What-if prediction (DEM-5)
    what_if: dict[str, Any] | None = None
    target_p = what_if_price
    if target_p is None and what_if_yield_pct is not None and bond is not None and settlement_date is not None:
        req_wi = ValuationRequest(
            settlement_date=settlement_date,
            mode="price_from_yield",
            yield_pct=Decimal(repr(what_if_yield_pct)),
            compounding=compounding,
        )
        target_p = float(price_bond_reference(bond, req_wi).clean_price)
    if target_p is not None and target_p > 0:
        wi: dict[str, Any] = {"proposed_price": round(target_p, 6)}
        if const_fit.get("available"):
            a_c = float(const_fit["intercept_a"])
            e_c = float(const_fit["elasticity"])
            ci_l = float(const_fit["ci_95_low"])
            ci_h = float(const_fit["ci_95_high"])
            pred_c = math.exp(a_c + e_c * math.log(target_p))
            # Use OLS mean log_p anchor so interval brackets around fitted line
            p_arr = np.array([float(pt["price"]) for pt in pos_points], dtype=np.float64)
            q_arr = np.array([float(pt["cumulative_demand"]) for pt in pos_points], dtype=np.float64)
            p_anchor = float(np.exp(np.mean(np.log(p_arr))))
            q_anchor = float(np.exp(np.mean(np.log(q_arr))))
            q_lo = q_anchor * ((target_p / p_anchor) ** ci_l)
            q_hi = q_anchor * ((target_p / p_anchor) ** ci_h)
            wi["constant_elasticity_demand"] = round(pred_c, 6)
            wi["constant_elasticity_ci_95"] = [round(min(q_lo, q_hi), 6), round(max(q_lo, q_hi), 6)]
        if lin_fit.get("available"):
            pred_l = float(lin_fit["intercept_a"]) + float(lin_fit["slope_b"]) * target_p
            wi["linear_demand"] = round(max(0.0, pred_l), 6)
        what_if = wi

    # Plain-English summary (DEM-6)
    summary = _build_plain_english_summary(arc_elasticities, const_fit, clearing)

    in_hash = sha256_canonical(
        {
            "source_kind": source_kind,
            "bids": [
                {
                    "bidder_id": b.bidder_id,
                    "timestamp": b.timestamp,
                    "price": b.price,
                    "quantity_face": b.quantity_face,
                }
                for b in bids
            ],
            "issue_size": str(issue_size) if issue_size is not None else None,
            "lot_size": str(lot_size),
        }
    )
    out_hash = sha256_canonical(
        {
            "demand_curve": demand_curve,
            "const_fit": const_fit,
            "clearing": clearing,
            "allotments": allotments,
        }
    )

    return DemandAnalysis(
        summary=summary,
        demand_curve=tuple(demand_curve),
        arc_elasticities=tuple(arc_elasticities),
        constant_elasticity=const_fit,
        linear_demand=lin_fit,
        clearing=clearing,
        allotments=tuple(allotments),
        what_if=what_if,
        warnings=tuple(warnings),
        input_hash=in_hash,
        output_hash=out_hash,
    )


def _build_plain_english_summary(
    arc: list[dict[str, Any]],
    const_fit: dict[str, Any],
    clearing: dict[str, Any],
) -> str:
    """Produce a clear one-sentence plain-English demand elasticity summary (DEM-6)."""
    if const_fit.get("available"):
        e_val = float(const_fit["elasticity"])
        cls = str(const_fit["classification"])
        if arc:
            p_lo = arc[0]["price_low"]
            p_hi = arc[-1]["price_high"]
            direction = "less" if e_val < 0 else "more"
            base = (
                f"Between {p_lo:.2f} and {p_hi:.2f}, a 1% rise in price is associated with "
                f"about {abs(e_val):.2f}% {direction} demand ({cls})."
            )
        else:
            base = f"Estimated constant price elasticity of demand is {e_val:.2f} ({cls})."
    elif arc:
        a0 = arc[0]
        e_val = float(a0["arc_elasticity"])
        direction = "less" if e_val < 0 else "more"
        base = (
            f"Between {a0['price_low']:.2f} and {a0['price_high']:.2f}, a 1% rise in price "
            f"corresponds to {abs(e_val):.2f}% {direction} demand ({a0['classification']})."
        )
    else:
        base = "Insufficient distinct price levels to estimate demand elasticity."

    if clearing.get("undersubscribed"):
        return f"{base} Issue is UNDERSUBSCRIBED at target size {clearing['issue_size']}."
    if clearing.get("clearing_price") is not None:
        return (
            f"{base} Clearing price is {clearing['clearing_price']:.2f} "
            f"(oversubscription {clearing['oversubscription_ratio']:.2f}x)."
        )
    return base
