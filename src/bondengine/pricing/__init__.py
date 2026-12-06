"""Pricing engines, solvers, and analytics."""

from bondengine.pricing.analytics import SCENARIO_SHIFTS_BPS, compute_risk_measures
from bondengine.pricing.fast import (
    FlattenedBatchTable,
    build_fast_table,
    evaluate_curve_vec,
    price_and_deriv_from_yield_vec,
    price_with_risk_vec,
    quoted_to_street_yield_vec,
    solve_yield_vec,
    street_to_quoted_yield_vec,
)
from bondengine.pricing.fast_single import price_bond_both, price_bond_fast
from bondengine.pricing.floaters import price_floater_reference, project_floater_schedule
from bondengine.pricing.options import (
    bump_curve_parallel,
    bump_snapshot_curve,
    price_yield_to_option,
)
from bondengine.pricing.prep import (
    PreparedCashflows,
    prepare_cashflows,
    quoted_to_street_yield,
    street_to_quoted_yield,
)
from bondengine.pricing.reference import price_bond_reference
from bondengine.pricing.solver import safeguarded_newton_decimal
from bondengine.pricing.spread import price_bond_from_curve_reference

__all__ = [
    "SCENARIO_SHIFTS_BPS",
    "FlattenedBatchTable",
    "PreparedCashflows",
    "build_fast_table",
    "bump_curve_parallel",
    "bump_snapshot_curve",
    "compute_risk_measures",
    "evaluate_curve_vec",
    "prepare_cashflows",
    "price_and_deriv_from_yield_vec",
    "price_bond_both",
    "price_bond_fast",
    "price_bond_from_curve_reference",
    "price_bond_reference",
    "price_floater_reference",
    "price_with_risk_vec",
    "price_yield_to_option",
    "project_floater_schedule",
    "quoted_to_street_yield",
    "quoted_to_street_yield_vec",
    "safeguarded_newton_decimal",
    "solve_yield_vec",
    "street_to_quoted_yield",
    "street_to_quoted_yield_vec",
]
