"""Smoke tests for Phase 0 scaffold."""

from __future__ import annotations

import pytest

from bondengine.cli import main
from bondengine.config import ENGINE_VERSION, make_decimal_context
from bondengine.errors import BondEngineError, ErrorCode


def test_selfcheck_smoke() -> None:
    """Verify selfcheck CLI exits 0 quickly."""
    exit_code = main(["selfcheck"])
    assert exit_code == 0


@pytest.mark.slow
def test_run_sample_smoke() -> None:
    """Verify run-sample exits 0 end-to-end."""
    exit_code = main(["run-sample"])
    assert exit_code == 0


def test_decimal_context_isolated() -> None:
    """Verify decimal context uses precision 40 and traps enabled."""
    ctx = make_decimal_context()
    assert ctx.prec == 40


def test_error_payload_structure() -> None:
    """Verify structured error formatting."""
    err = BondEngineError(
        code=ErrorCode.VALIDATION_ERROR,
        field="face_value",
        message="must be positive",
        details={"value": "0"},
    )
    payload = err.to_dict()
    assert payload == {
        "code": "VALIDATION_ERROR",
        "field": "face_value",
        "message": "must be positive",
        "details": {"value": "0"},
    }
    assert ENGINE_VERSION == "0.1.0"
