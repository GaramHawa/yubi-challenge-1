"""Fuzz and adversarial input tests (section 9.2 I/O and robustness)."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.batch import validate_batch_items
from bondengine.domain import TermSheet, parse_decimal, parse_json_strict
from bondengine.errors import BondEngineError
from bondengine.io import read_safe_utf8_bytes, validate_input_path


def test_adversarial_json_and_decimal_inputs() -> None:
    for bad in (b"{not json", b'{"x": NaN}', b'{"x": Infinity}', b'{"x": -Infinity}'):
        with pytest.raises(BondEngineError):
            parse_json_strict(bad)

    deep = "[" * 40 + "1" + "]" * 40
    with pytest.raises(BondEngineError) as exc:
        parse_json_strict(deep)
    assert exc.value.code.value == "PARSE_ERROR"

    for bad_num in ("1,234.56", "1e100", "1e-100", "", "nan"):
        with pytest.raises(BondEngineError):
            parse_decimal(bad_num, "test")


def test_path_traversal_and_unicode_id(tmp_path: Path) -> None:
    with pytest.raises(BondEngineError) as exc:
        validate_input_path("../../etc/passwd", base_dir=tmp_path)
    assert exc.value.code.value == "PATH_TRAVERSAL"

    with pytest.raises(BondEngineError) as exc2:
        validate_input_path("bad\x00.json")
    assert exc2.value.code.value == "PATH_TRAVERSAL"

    with pytest.raises(BondEngineError) as exc3:
        validate_input_path("payload.tar.gz")
    assert exc3.value.code.value == "INVALID_FILE_TYPE"

    # Oversized file check
    big_file = tmp_path / "big.json"
    big_file.write_text("{}", encoding="utf-8")
    with pytest.raises(BondEngineError) as exc4:
        read_safe_utf8_bytes(big_file, base_dir=tmp_path, max_bytes=1)
    assert exc4.value.code.value == "FILE_TOO_LARGE"

    # Unicode instrument ID works cleanly
    bond = TermSheet.from_dict(
        {
            "instrument_id": "BOND-₹-2030-日本",
            "kind": "fixed",
            "issue_date": "2025-01-01",
            "maturity_date": "2030-01-01",
            "coupon_rate": "7.5",
            "frequency": 2,
            "day_count": "ACT/365F",
        }
    )
    assert bond.instrument_id == "BOND-₹-2030-日本"


def test_batch_max_rows_limit() -> None:
    with pytest.raises(BondEngineError) as exc:
        validate_batch_items([{} for _ in range(5)], max_rows=3)
    assert exc.value.code.value == "BATCH_LIMIT_EXCEEDED"


@settings(derandomize=True, max_examples=50)
@given(raw=st.text(max_size=60))
def test_fuzz_term_sheet_no_unhandled_exceptions(raw: str) -> None:
    """INV-14 fuzz: Arbitrary strings into JSON/TermSheet either succeed or raise BondEngineError."""
    try:
        parsed = parse_json_strict(raw)
        if isinstance(parsed, dict):
            TermSheet.from_dict(parsed)
    except BondEngineError:
        pass
