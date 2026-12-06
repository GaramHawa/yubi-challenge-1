"""Safeguarded Newton-Raphson root finder in exact Decimal arithmetic (PRC-6)."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal, localcontext

from bondengine.config import REF_YIELD_TOL, SOLVER_MAX_ITER, make_decimal_context
from bondengine.errors import BondEngineError, ErrorCode


def safeguarded_newton_decimal(
    fn_and_deriv: Callable[[Decimal], tuple[Decimal, Decimal]],
    target: Decimal,
    lower_bound_exclusive: Decimal,
    initial_guess: Decimal,
    tol_x: Decimal = REF_YIELD_TOL,
    max_iter: int = SOLVER_MAX_ITER,
    field: str = "yield_pct",
) -> Decimal:
    """Solve `f(x) == target` for strictly decreasing convex `f` using safeguarded Newton-Raphson."""
    with localcontext(make_decimal_context()):
        if target <= 0:
            raise BondEngineError(
                code=ErrorCode.OUT_OF_RANGE,
                field=field,
                message=f"Target price must be strictly positive, got {target}.",
                details={"target": str(target)},
            )

        two = Decimal("2")
        half = Decimal("0.5")
        zero = Decimal("0")

        # Establish lower bracket `lo` where f(lo) >= target
        lo = initial_guess if initial_guess > lower_bound_exclusive else lower_bound_exclusive + Decimal("0.01")
        if lo <= lower_bound_exclusive:
            lo = lower_bound_exclusive + Decimal("0.001")

        f_lo, _ = fn_and_deriv(lo)
        expansions = 0
        while f_lo < target:
            expansions += 1
            if expansions > 80:
                raise BondEngineError(
                    code=ErrorCode.OUT_OF_RANGE,
                    field=field,
                    message="Target price exceeds maximum representable yield lower bound.",
                    details={"target": str(target)},
                )
            step_to_bound = lo - lower_bound_exclusive
            if step_to_bound <= Decimal("1e-18"):
                raise BondEngineError(
                    code=ErrorCode.OUT_OF_RANGE,
                    field=field,
                    message="Target price requires yield at or below singularity domain boundary.",
                    details={"target": str(target)},
                )
            lo = lower_bound_exclusive + step_to_bound * half
            f_lo, _ = fn_and_deriv(lo)

        # Establish upper bracket `hi` where f(hi) <= target
        hi = max(lo + Decimal("0.05"), initial_guess + Decimal("0.05"), Decimal("0.10"))
        f_hi, _ = fn_and_deriv(hi)
        expansions = 0
        while f_hi > target:
            expansions += 1
            if expansions > 80:
                raise BondEngineError(
                    code=ErrorCode.OUT_OF_RANGE,
                    field=field,
                    message="Target price is too low to bracket within solver upper yield limit.",
                    details={"target": str(target)},
                )
            hi = hi * two + Decimal("0.25")
            f_hi, _ = fn_and_deriv(hi)

        if f_lo == target:
            return lo
        if f_hi == target:
            return hi

        x = (lo + hi) * half
        if lo < initial_guess < hi:
            x = initial_guess

        for _ in range(max_iter):
            fx, dfx = fn_and_deriv(x)
            diff = fx - target
            if diff == zero:
                return x
            if diff > zero:
                lo = x
            else:
                hi = x

            if (hi - lo) <= tol_x:
                return (lo + hi) * half

            # Safeguarded Newton step: stay strictly inside (lo, hi)
            use_bisection = dfx == zero
            if not use_bisection:
                cand = x - diff / dfx
                if cand <= lo or cand >= hi:
                    use_bisection = True
                else:
                    if abs(cand - x) <= tol_x:
                        return cand
                    x = cand
            if use_bisection:
                x = (lo + hi) * half

        # Final convergence check if bracket is already tight
        if (hi - lo) <= tol_x * Decimal("100"):
            return (lo + hi) * half

        raise BondEngineError(
            code=ErrorCode.CONVERGENCE_ERROR,
            field=field,
            message=f"Yield solver did not converge within {max_iter} iterations.",
            details={"bracket_width": str(hi - lo)},
        )
