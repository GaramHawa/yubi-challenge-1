"""Structured domain and validation error definitions (DOM-4)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    """Explicit machine-readable error codes."""

    PARSE_ERROR = "PARSE_ERROR"
    INVALID_DATE = "INVALID_DATE"
    DATE_OUT_OF_RANGE = "DATE_OUT_OF_RANGE"
    INVALID_DECIMAL = "INVALID_DECIMAL"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    UNKNOWN_CONVENTION = "UNKNOWN_CONVENTION"
    DUPLICATE_ID = "DUPLICATE_ID"
    INVALID_SCHEDULE = "INVALID_SCHEDULE"
    INVALID_MARKET_DATA = "INVALID_MARKET_DATA"
    CONVERGENCE_ERROR = "CONVERGENCE_ERROR"
    OUT_OF_RANGE = "OUT_OF_RANGE"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    INVALID_FILE_TYPE = "INVALID_FILE_TYPE"
    PATH_TRAVERSAL = "PATH_TRAVERSAL"
    BATCH_LIMIT_EXCEEDED = "BATCH_LIMIT_EXCEEDED"
    WORKER_CRASHED = "WORKER_CRASHED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class BondEngineError(Exception):
    """Base structured exception for all Bond Pricing Engine errors."""

    def __init__(
        self,
        code: ErrorCode,
        field: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.field = field
        self.message = message
        self.details: dict[str, Any] = details if details is not None else {}
        super().__init__(f"[{code.value}] {field}: {message}")

    def to_dict(self) -> dict[str, Any]:
        """Convert error to structured JSON-serializable payload."""
        return {
            "code": self.code.value,
            "field": self.field,
            "message": self.message,
            "details": self.details,
        }
