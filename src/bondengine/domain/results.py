"""Immutable cash-flow, market-data, pricing-result, and demand-analysis models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from typing import Any


@dataclass(frozen=True)
class CashflowRow:
    """Single cash-flow row matching SCH-3 fields plus reference period metadata."""

    period_start: date
    period_end: date
    pay_date: date
    days: int
    day_count_fraction: Fraction
    outstanding_principal: Decimal
    coupon_rate: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    ref_start: date
    ref_end: date
    t_periods: Decimal | None = None
    t_years: Decimal | None = None
    discount_factor: Decimal | None = None
    present_value: Decimal | None = None


@dataclass(frozen=True)
class CashflowTable:
    """Immutable schedule of cash flows for a bond."""

    instrument_id: str
    rows: tuple[CashflowRow, ...]
    schedule_hash: str = ""


@dataclass(frozen=True)
class CurveNode:
    """Single yield curve node (MKT-2)."""

    tenor_years: Decimal
    rate: Decimal
    node_date: date | None = None


@dataclass(frozen=True)
class Curve:
    """Immutable zero or par curve (DOM-1, MKT-2)."""

    curve_id: str
    as_of: date
    nodes: tuple[CurveNode, ...]
    compounding: str = "continuous"
    day_count: str = "ACT/365F"
    interpolation: str = "loglinear_df"
    rate_type: str = "zero"


@dataclass(frozen=True)
class Quote:
    """Immutable market quote with metadata for policy checks (MKT-4)."""

    instrument_id: str
    bid: Decimal | None = None
    ask: Decimal | None = None
    last: Decimal | None = None
    quote_type: str = "clean_price"
    timestamp: date | None = None
    source: str = "synthetic"


@dataclass(frozen=True)
class MarketSnapshot:
    """Immutable content-addressed market snapshot (MKT-1)."""

    snapshot_id: str
    as_of: date
    curves: dict[str, Curve]
    quotes: tuple[Quote, ...] = ()
    fixings: dict[str, dict[date, Decimal]] | None = None
    credit_spreads: dict[str, Decimal] | None = None
    warnings: tuple[str, ...] = ()
    label: str = "synthetic, illustrative"


@dataclass(frozen=True)
class ScenarioPoint:
    """Single parallel-shift scenario repricing result (RSK-2)."""

    shift_bps: int
    shifted_yield_pct: Decimal
    dirty_price: Decimal
    clean_price: Decimal
    actual_change: Decimal
    approx_change: Decimal
    approx_error: Decimal


@dataclass(frozen=True)
class RiskMeasures:
    """Analytic and scenario risk measures (RSK-1, RSK-2)."""

    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01_per_100: Decimal
    dv01_per_notional: Decimal
    price_yield_elasticity: Decimal
    scenarios: tuple[ScenarioPoint, ...] = ()
    effective_duration: Decimal | None = None
    effective_convexity: Decimal | None = None


@dataclass(frozen=True)
class PricingResult:
    """Immutable result of a single bond valuation (PRC-8)."""

    instrument_id: str
    settlement_date: date
    mode: str
    clean_price: Decimal
    accrued_interest: Decimal
    dirty_price: Decimal
    yield_pct: Decimal | None
    compounding: str
    z_spread_bps: Decimal | None
    risk: RiskMeasures | None
    cashflows: CashflowTable
    warnings: tuple[str, ...]
    input_hash: str
    output_hash: str
    engine: str
    engine_version: str
    rounding_policy: dict[str, int | str]
    explain_steps: tuple[dict[str, Any], ...] = ()
    exercise_date: date | None = None
    exercise_type: str | None = None


@dataclass(frozen=True)
class DemandBid:
    """Single order-book bid or historical demand observation."""

    bidder_id: str
    timestamp: str
    price: Decimal
    quantity_face: Decimal
    yield_pct: Decimal | None = None


@dataclass(frozen=True)
class DemandAnalysis:
    """Immutable demand-curve and elasticity analysis result (DEM-1..6)."""

    summary: str
    demand_curve: tuple[dict[str, Any], ...]
    arc_elasticities: tuple[dict[str, Any], ...]
    constant_elasticity: dict[str, Any]
    linear_demand: dict[str, Any]
    clearing: dict[str, Any]
    allotments: tuple[dict[str, Any], ...]
    what_if: dict[str, Any] | None
    warnings: tuple[str, ...]
    input_hash: str
    output_hash: str
