"""Par-yield-curve iterative bootstrap into a continuous zero curve [P1] (MKT-3)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

from bondengine.config import make_decimal_context
from bondengine.domain.results import Curve, CurveNode
from bondengine.errors import BondEngineError, ErrorCode


def bootstrap_par_curve(
    curve_id: str,
    par_nodes: list[tuple[Decimal, Decimal]],
    as_of: date,
    frequency: int = 2,
    day_count: str = "ACT/365F",
    interpolation: str = "loglinear_df",
) -> Curve:
    """Bootstrap a zero curve from `(tenor_years, par_rate_dec)` pairs at regular coupon grid steps."""
    if not par_nodes:
        raise BondEngineError(
            code=ErrorCode.INVALID_MARKET_DATA,
            field="par_nodes",
            message="Par curve bootstrap requires at least one node.",
        )

    with localcontext(make_decimal_context()):
        one = Decimal("1")
        f_dec = Decimal(frequency)
        sorted_nodes = sorted(par_nodes, key=lambda pair: pair[0])
        df_map: dict[Decimal, Decimal] = {}
        zero_nodes: list[CurveNode] = []
        dt_step = one / f_dec

        for tenor, par_rate in sorted_nodes:
            if tenor <= 0:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field="par_nodes",
                    message=f"Tenor must be > 0, got {tenor}.",
                )
            # Sum discounted coupons over prior coupon dates t_k = k / frequency < tenor
            cpn_per_period = par_rate / f_dec
            prior_df_sum = Decimal("0")
            k = 1
            while True:
                t_k = Decimal(k) * dt_step
                if t_k >= tenor:
                    break
                if t_k in df_map:
                    df_k = df_map[t_k]
                elif zero_nodes:
                    # Log-linear DF interpolation on already-bootstrapped nodes
                    t_prev = zero_nodes[-1].tenor_years
                    r_prev = zero_nodes[-1].rate
                    df_k = (-r_prev * t_k).exp() if t_k >= t_prev else (-zero_nodes[0].rate * t_k).exp()
                    for idx in range(len(zero_nodes) - 1):
                        t0, t1 = zero_nodes[idx].tenor_years, zero_nodes[idx + 1].tenor_years
                        if t0 <= t_k <= t1:
                            ln0 = -zero_nodes[idx].rate * t0
                            ln1 = -zero_nodes[idx + 1].rate * t1
                            w = (t_k - t0) / (t1 - t0)
                            df_k = (ln0 + (ln1 - ln0) * w).exp()
                            break
                else:
                    df_k = (-par_rate * t_k).exp()
                prior_df_sum += df_k
                k += 1

            denom = one + cpn_per_period
            df_n = (one - cpn_per_period * prior_df_sum) / denom
            if df_n <= 0:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field="par_nodes",
                    message=f"Bootstrapped discount factor non-positive at tenor {tenor}.",
                )
            df_map[tenor] = df_n
            cont_r = -(df_n.ln()) / tenor
            zero_nodes.append(CurveNode(tenor_years=tenor, rate=cont_r))

        return Curve(
            curve_id=curve_id,
            as_of=as_of,
            nodes=tuple(zero_nodes),
            compounding="continuous",
            day_count=day_count,
            interpolation=interpolation,
            rate_type="zero",
        )
