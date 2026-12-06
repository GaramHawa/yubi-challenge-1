"""Immutable ValuationRequest domain model with strict validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from bondengine.config import DEFAULT_FINAL_PERIOD_SIMPLE_INTEREST
from bondengine.domain.enums import COMPOUNDING_REGISTRY, PricingMode
from bondengine.domain.parsers import parse_bool, parse_decimal, parse_int, parse_iso_date
from bondengine.errors import BondEngineError, ErrorCode

if TYPE_CHECKING:
    from bondengine.domain.term_sheet import TermSheet


@dataclass(frozen=True)
class ValuationRequest:
    """Immutable validated valuation request for a single bond."""

    settlement_date: date
    mode: str
    trade_date: date | None = None
    yield_pct: Decimal | None = None
    clean_price: Decimal | None = None
    dirty_price: Decimal | None = None
    z_spread_bps: Decimal | None = None
    compounding: str = "street"
    final_period_simple_interest: bool = DEFAULT_FINAL_PERIOD_SIMPLE_INTEREST
    explain: bool = False
    snapshot_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], bond: TermSheet) -> ValuationRequest:
        """Parse and validate a ValuationRequest against a TermSheet (SCH-7, DOM-4)."""
        if not isinstance(data, dict):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="valuation",
                message="valuation must be a JSON object.",
            )

        trade_date: date | None = None
        if data.get("trade_date") not in (None, ""):
            trade_date = parse_iso_date(data["trade_date"], "trade_date")

        if data.get("settlement_date") not in (None, ""):
            settlement_date = parse_iso_date(data["settlement_date"], "settlement_date")
        elif trade_date is not None:
            lag = bond.settlement_lag_days
            if data.get("settlement_lag_days") is not None:
                lag = parse_int(data["settlement_lag_days"], "settlement_lag_days")
            settlement_date = bond.calendar.add_business_days(trade_date, lag)
        else:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="settlement_date",
                message="Either settlement_date or trade_date is required.",
            )

        if settlement_date < bond.issue_date:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="settlement_date",
                message="settlement_date cannot precede bond issue_date.",
                details={
                    "settlement_date": settlement_date.isoformat(),
                    "issue_date": bond.issue_date.isoformat(),
                },
            )
        if settlement_date > bond.maturity_date:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="settlement_date",
                message="settlement_date cannot be after bond maturity_date.",
                details={
                    "settlement_date": settlement_date.isoformat(),
                    "maturity_date": bond.maturity_date.isoformat(),
                },
            )

        raw_mode = str(data.get("mode", PricingMode.PRICE_FROM_YIELD.value))
        valid_modes = [m.value for m in PricingMode]
        if raw_mode not in valid_modes:
            raise BondEngineError(
                code=ErrorCode.UNKNOWN_CONVENTION,
                field="mode",
                message=f"Unknown pricing mode '{raw_mode}'. Valid modes: {', '.join(valid_modes)}",
                details={"value": raw_mode, "valid_values": valid_modes},
            )

        raw_comp = str(data.get("compounding", "street"))
        compounding = COMPOUNDING_REGISTRY.canonical_key(raw_comp)

        yield_pct = (
            parse_decimal(data["yield_pct"], "yield_pct")
            if data.get("yield_pct") not in (None, "")
            else None
        )
        clean_price = (
            parse_decimal(data["clean_price"], "clean_price")
            if data.get("clean_price") not in (None, "")
            else None
        )
        dirty_price = (
            parse_decimal(data["dirty_price"], "dirty_price")
            if data.get("dirty_price") not in (None, "")
            else None
        )
        z_spread_bps = (
            parse_decimal(data["z_spread_bps"], "z_spread_bps")
            if data.get("z_spread_bps") not in (None, "")
            else None
        )

        if raw_mode == PricingMode.PRICE_FROM_YIELD.value and yield_pct is None:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="yield_pct",
                message="yield_pct is required for price_from_yield mode.",
            )
        if raw_mode == PricingMode.YIELD_FROM_CLEAN.value and clean_price is None:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="clean_price",
                message="clean_price is required for yield_from_clean mode.",
            )
        if raw_mode == PricingMode.YIELD_FROM_DIRTY.value and dirty_price is None:
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="dirty_price",
                message="dirty_price is required for yield_from_dirty mode.",
            )
        if raw_mode == PricingMode.SPREAD_FROM_PRICE.value and (
            clean_price is None and dirty_price is None
        ):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="clean_price",
                message="clean_price or dirty_price is required for spread_from_price mode.",
            )
        if raw_mode in (
            PricingMode.YIELD_TO_CALL.value,
            PricingMode.YIELD_TO_PUT.value,
            PricingMode.YIELD_TO_WORST.value,
            PricingMode.DISCOUNT_MARGIN.value,
        ) and (clean_price is None and dirty_price is None):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="clean_price",
                message=f"clean_price or dirty_price is required for {raw_mode} mode.",
            )

        final_simple = parse_bool(
            data.get("final_period_simple_interest", DEFAULT_FINAL_PERIOD_SIMPLE_INTEREST),
            "final_period_simple_interest",
        )
        explain = parse_bool(data.get("explain", False), "explain")
        snapshot_id = data.get("snapshot_id")
        if snapshot_id is not None and not isinstance(snapshot_id, str):
            raise BondEngineError(
                code=ErrorCode.VALIDATION_ERROR,
                field="snapshot_id",
                message="snapshot_id must be a string.",
            )

        return cls(
            settlement_date=settlement_date,
            trade_date=trade_date,
            mode=raw_mode,
            yield_pct=yield_pct,
            clean_price=clean_price,
            dirty_price=dirty_price,
            z_spread_bps=z_spread_bps,
            compounding=compounding,
            final_period_simple_interest=final_simple,
            explain=explain,
            snapshot_id=snapshot_id,
        )
