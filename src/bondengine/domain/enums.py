"""Domain enumerations and core option registries."""

from __future__ import annotations

from enum import StrEnum

from bondengine.domain.registry import Registry


class InstrumentKind(StrEnum):
    """Supported bond instrument kinds (DOM-3)."""

    FIXED = "fixed"
    ZERO = "zero"
    STEP_UP = "step_up"
    AMORTIZING = "amortizing"
    FLOATING = "floating"


class BusinessDayRule(StrEnum):
    """Supported business-day adjustment conventions (CAL-3)."""

    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"
    MODIFIED_PRECEDING = "modified_preceding"
    UNADJUSTED = "unadjusted"


class AccrualAdjustment(StrEnum):
    """Accrual date adjustment rule (SCH-2)."""

    UNADJUSTED = "unadjusted"
    ADJUSTED = "adjusted"


class Compounding(StrEnum):
    """Yield / rate compounding bases."""

    STREET = "street"
    ANNUAL = "annual"
    SEMI_ANNUAL = "semi_annual"
    QUARTERLY = "quarterly"
    MONTHLY = "monthly"
    CONTINUOUS = "continuous"


class PricingMode(StrEnum):
    """Supported pricing and solver modes (PRC-3)."""

    PRICE_FROM_YIELD = "price_from_yield"
    YIELD_FROM_CLEAN = "yield_from_clean"
    YIELD_FROM_DIRTY = "yield_from_dirty"
    PRICE_FROM_CURVE = "price_from_curve"
    SPREAD_FROM_PRICE = "spread_from_price"
    YIELD_TO_CALL = "yield_to_call"
    YIELD_TO_PUT = "yield_to_put"
    YIELD_TO_WORST = "yield_to_worst"
    DISCOUNT_MARGIN = "discount_margin"


class EngineChoice(StrEnum):
    """Numerical engine selection."""

    REFERENCE = "reference"
    FAST = "fast"
    BOTH = "both"


INSTRUMENT_KIND_REGISTRY: Registry[str] = Registry("instrument kind", "kind")
INSTRUMENT_KIND_REGISTRY.register("fixed", "fixed", "Fixed-rate bullet bond")
INSTRUMENT_KIND_REGISTRY.register("zero", "zero", "Zero-coupon bond")
INSTRUMENT_KIND_REGISTRY.register("step_up", "step_up", "Step-up coupon bond")
INSTRUMENT_KIND_REGISTRY.register("amortizing", "amortizing", "Amortizing principal bond")
INSTRUMENT_KIND_REGISTRY.register("floating", "floating", "Floating-rate note [P1]")

FREQUENCY_REGISTRY: Registry[int] = Registry("coupon frequency", "frequency")
FREQUENCY_REGISTRY.register("0", 0, "Zero coupon / at maturity")
FREQUENCY_REGISTRY.register("1", 1, "Annual (1 per year)")
FREQUENCY_REGISTRY.register("2", 2, "Semi-annual (2 per year)")
FREQUENCY_REGISTRY.register("4", 4, "Quarterly (4 per year)")
FREQUENCY_REGISTRY.register("12", 12, "Monthly (12 per year)")

COMPOUNDING_REGISTRY: Registry[str] = Registry("compounding", "compounding")
COMPOUNDING_REGISTRY.register("street", "street", "Nominal annual at coupon frequency")
COMPOUNDING_REGISTRY.register("annual", "annual", "Annual effective")
COMPOUNDING_REGISTRY.register("semi_annual", "semi_annual", "Semi-annual nominal")
COMPOUNDING_REGISTRY.register("quarterly", "quarterly", "Quarterly nominal")
COMPOUNDING_REGISTRY.register("monthly", "monthly", "Monthly nominal")
COMPOUNDING_REGISTRY.register("continuous", "continuous", "Continuously compounded")
