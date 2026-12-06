"""Yield curve validation, compounding conversion, and exact evaluation (MKT-2, MKT-6)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from typing import Any

from bondengine.config import make_decimal_context
from bondengine.daycount.base import DAYCOUNT_REGISTRY
from bondengine.domain.parsers import parse_decimal, parse_iso_date
from bondengine.domain.results import Curve, CurveNode
from bondengine.errors import BondEngineError, ErrorCode
from bondengine.market.interpolators import INTERPOLATOR_REGISTRY

DEFAULT_MIN_CURVE_RATE = Decimal("-0.50")
DEFAULT_MAX_CURVE_RATE = Decimal("1.00")


def to_continuous_zero_rate(rate: Decimal, compounding: str) -> Decimal:
    """Convert a zero rate from `compounding` (`continuous`, `annual`, `semi_annual`) to continuous."""
    with localcontext(make_decimal_context()):
        one = Decimal("1")
        if compounding == "continuous":
            return rate
        if compounding == "annual":
            if one + rate <= 0:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field="rate",
                    message=f"Annual curve rate {rate} violates 1 + r > 0.",
                )
            return (one + rate).ln()
        if compounding == "semi_annual":
            half = Decimal("0.5")
            two = Decimal("2")
            if one + rate * half <= 0:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field="rate",
                    message=f"Semi-annual curve rate {rate} violates 1 + r/2 > 0.",
                )
            return two * (one + rate * half).ln()
        raise BondEngineError(
            code=ErrorCode.UNKNOWN_CONVENTION,
            field="compounding",
            message=f"Unsupported curve compounding '{compounding}'. Valid: continuous, annual, semi_annual.",
        )


def parse_and_validate_curve(
    curve_id: str,
    data: dict[str, Any],
    as_of: date,
    min_rate: Decimal = DEFAULT_MIN_CURVE_RATE,
    max_rate: Decimal = DEFAULT_MAX_CURVE_RATE,
) -> tuple[Curve, tuple[str, ...]]:
    """Parse and validate a Curve dict, returning (Curve, warnings)."""
    if not isinstance(data, dict):
        raise BondEngineError(
            code=ErrorCode.INVALID_MARKET_DATA,
            field=f"curves.{curve_id}",
            message="Curve definition must be an object.",
        )

    raw_dc = str(data.get("day_count", "ACT/365F"))
    day_count = DAYCOUNT_REGISTRY.canonical_key(raw_dc)
    dc_conv = DAYCOUNT_REGISTRY.get(day_count)

    compounding = str(data.get("compounding", "continuous"))
    if compounding not in ("continuous", "annual", "semi_annual"):
        raise BondEngineError(
            code=ErrorCode.UNKNOWN_CONVENTION,
            field=f"curves.{curve_id}.compounding",
            message=f"Unsupported curve compounding '{compounding}'.",
        )

    raw_interp = str(data.get("interpolation", "loglinear_df"))
    interpolation = INTERPOLATOR_REGISTRY.canonical_key(raw_interp)

    raw_nodes = data.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise BondEngineError(
            code=ErrorCode.INVALID_MARKET_DATA,
            field=f"curves.{curve_id}.nodes",
            message=f"Curve '{curve_id}' must have a non-empty list of nodes.",
        )

    nodes: list[CurveNode] = []
    prev_tenor: Decimal | None = None
    warnings: list[str] = []

    with localcontext(make_decimal_context()):
        for idx, raw_node in enumerate(raw_nodes):
            node_field = f"curves.{curve_id}.nodes[{idx}]"
            if not isinstance(raw_node, dict):
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field=node_field,
                    message=f"Curve '{curve_id}' node {idx} must be an object.",
                )

            node_date: date | None = None
            if raw_node.get("tenor_years") is not None:
                tenor = parse_decimal(raw_node["tenor_years"], f"{node_field}.tenor_years")
            elif raw_node.get("date") is not None:
                node_date = parse_iso_date(raw_node["date"], f"{node_field}.date")
                if node_date <= as_of:
                    raise BondEngineError(
                        code=ErrorCode.INVALID_MARKET_DATA,
                        field=f"{node_field}.date",
                        message=f"Curve '{curve_id}' node {idx} date must be after as_of {as_of.isoformat()}.",
                    )
                frac = dc_conv.year_fraction(as_of, node_date)
                tenor = Decimal(frac.numerator) / Decimal(frac.denominator)
            else:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field=node_field,
                    message=f"Curve '{curve_id}' node {idx} requires tenor_years or date.",
                )

            if tenor <= 0:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field=f"{node_field}.tenor_years",
                    message=f"Curve '{curve_id}' node {idx} tenor_years must be > 0, got {tenor}.",
                )
            if prev_tenor is not None and tenor <= prev_tenor:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field=f"{node_field}.tenor_years",
                    message=f"Curve '{curve_id}' node {idx} tenor_years must be strictly increasing (got {tenor} after {prev_tenor}).",
                )
            prev_tenor = tenor

            if raw_node.get("rate") is not None:
                rate_dec = parse_decimal(raw_node["rate"], f"{node_field}.rate")
            elif raw_node.get("rate_pct") is not None:
                rate_dec = parse_decimal(raw_node["rate_pct"], f"{node_field}.rate_pct") / Decimal("100")
            else:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field=node_field,
                    message=f"Curve '{curve_id}' node {idx} requires rate or rate_pct.",
                )

            if rate_dec < min_rate or rate_dec > max_rate:
                raise BondEngineError(
                    code=ErrorCode.INVALID_MARKET_DATA,
                    field=f"{node_field}.rate",
                    message=f"Curve '{curve_id}' node {idx} rate {rate_dec} outside bounds [{min_rate}, {max_rate}].",
                )

            cont_rate = to_continuous_zero_rate(rate_dec, compounding)
            if cont_rate < 0 and "NEGATIVE_RATE" not in warnings:
                warnings.append("NEGATIVE_RATE")
            nodes.append(CurveNode(tenor_years=tenor, rate=cont_rate, node_date=node_date))

        # Check implied forward rates between nodes for negative forwards (INV-11)
        for i in range(len(nodes) - 1):
            t0, r0 = nodes[i].tenor_years, nodes[i].rate
            t1, r1 = nodes[i + 1].tenor_years, nodes[i + 1].rate
            fwd = (r1 * t1 - r0 * t0) / (t1 - t0)
            if fwd < 0 and "NEGATIVE_FORWARD_RATE" not in warnings:
                warnings.append("NEGATIVE_FORWARD_RATE")

    return (
        Curve(
            curve_id=curve_id,
            as_of=as_of,
            nodes=tuple(nodes),
            compounding="continuous",
            day_count=day_count,
            interpolation=interpolation,
            rate_type="zero",
        ),
        tuple(warnings),
    )


def curve_zero_rate(curve: Curve, t: Decimal) -> Decimal:
    """Evaluate continuous zero rate on `curve` at maturity `t` years."""
    interp = INTERPOLATOR_REGISTRY.get(curve.interpolation)
    tenors = tuple(n.tenor_years for n in curve.nodes)
    rates = tuple(n.rate for n in curve.nodes)
    return interp.zero_rate(t, tenors, rates)


def curve_discount_factor(curve: Curve, t: Decimal) -> Decimal:
    """Evaluate discount factor DF(t) on `curve` at maturity `t` years."""
    interp = INTERPOLATOR_REGISTRY.get(curve.interpolation)
    tenors = tuple(n.tenor_years for n in curve.nodes)
    rates = tuple(n.rate for n in curve.nodes)
    return interp.discount_factor(t, tenors, rates)
