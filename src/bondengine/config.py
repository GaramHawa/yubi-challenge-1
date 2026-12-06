"""Single source of truth for precision, rounding policy, bounds, and defaults."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Context, Decimal, DivisionByZero, InvalidOperation, Overflow

ENGINE_VERSION: str = "0.1.0"

# Exact Decimal context settings (PRC-1, DET-5)
DECIMAL_PRECISION: int = 40
DECIMAL_TRAPS = (InvalidOperation, DivisionByZero, Overflow)


def make_decimal_context() -> Context:
    """Create a fresh Decimal context with precision 40 and numerical traps enabled."""
    return Context(prec=DECIMAL_PRECISION, traps=list(DECIMAL_TRAPS))


@dataclass(frozen=True)
class RoundingPolicy:
    """Output rounding policy; never applied to intermediate calculations (PRC-7)."""

    price_dp: int = 8
    yield_dp: int = 8
    accrued_dp: int = 8
    amount_dp: int = 6
    rounding: str = "ROUND_HALF_EVEN"

    def quantize_str(self, value: Decimal, dp: int) -> str:
        """Round a Decimal to `dp` decimal places using configured rounding mode."""
        ctx = make_decimal_context()
        ctx.rounding = ROUND_HALF_EVEN if self.rounding == "ROUND_HALF_EVEN" else self.rounding
        quantum = Decimal(10) ** -dp
        rounded = ctx.quantize(value, quantum)
        # Normalize -0.000000 to 0.000000
        if rounded == 0:
            rounded = Decimal(0).quantize(quantum)
        return format(rounded, f".{dp}f")

    def to_dict(self) -> dict[str, int | str]:
        """Serialize rounding policy to a JSON-compatible dictionary."""
        return {
            "price_dp": self.price_dp,
            "yield_dp": self.yield_dp,
            "accrued_dp": self.accrued_dp,
            "amount_dp": self.amount_dp,
            "rounding": self.rounding,
        }


DEFAULT_ROUNDING_POLICY = RoundingPolicy()

# Date bounds (section 2.5)
MIN_DATE: date = date(1900, 1, 1)
MAX_DATE: date = date(2200, 12, 31)

# Numeric bounds for Decimal parsing (DOM-2)
MIN_SCI_EXPONENT: int = -30
MAX_SCI_EXPONENT: int = 30

# Batch & security limits (BAT-3, BAT-5, IO-3, section 8.5)
MAX_BODY_BYTES: int = 50 * 1024 * 1024
MAX_BATCH_ROWS: int = 1_000_000
DEFAULT_CHUNK_SIZE: int = 2048
DEFAULT_AUDIT_PCT: float = 1.0
MAX_JSON_DEPTH: int = 32
ALLOWED_UPLOAD_EXTENSIONS: tuple[str, ...] = (".json", ".csv")

# Market data policy defaults (MKT-4)
DEFAULT_MAX_QUOTE_AGE_DAYS: int = 1
DEFAULT_MIN_YIELD_PCT: Decimal = Decimal("-5")
DEFAULT_MAX_YIELD_PCT: Decimal = Decimal("100")

# Solver configuration (PRC-6)
SOLVER_MAX_ITER: int = 100
REF_YIELD_TOL: Decimal = Decimal("1e-18")
FAST_PRICE_TOL: float = 1e-12

# Default market conventions (section 2.5)
DEFAULT_CURRENCY: str = "INR"
DEFAULT_SETTLEMENT_LAG_DAYS: int = 1
DEFAULT_FINAL_PERIOD_SIMPLE_INTEREST: bool = True

# Elasticity bootstrap defaults (DEM-2)
DEFAULT_BOOTSTRAP_RESAMPLES: int = 2000
DEFAULT_BOOTSTRAP_SEED: int = 42
