"""Unit tests for CSR table footprint, CSV/JSON batch parsing, worker crash handling, and writers."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from typing import Any
from unittest.mock import patch

from bondengine.batch import parse_batch_csv_bytes, parse_batch_json_bytes, run_batch
from bondengine.domain import TermSheet, ValuationRequest
from bondengine.io import write_batch_outputs
from bondengine.pricing import build_fast_table


def test_csr_memory_per_row_under_200_bytes(example_bond_payload: dict[str, Any]) -> None:
    bond = TermSheet.from_dict(example_bond_payload["bond"])
    req = ValuationRequest.from_dict(example_bond_payload["valuation"], bond)
    table, _ = build_fast_table([bond] * 100, [req] * 100)
    assert table.bytes_per_cashflow_row() <= 200.0
    assert table.bytes_per_cashflow_row() < 50.0


def test_csv_and_json_batch_parsing_with_bom_and_outputs(tmp_path: Path) -> None:
    csv_text = (
        "\ufeffinstrument_id,kind,currency,face_value,issue_date,maturity_date,coupon_rate,frequency,"
        "day_count,business_day_convention,maturity_business_day_convention,calendar,end_of_month,"
        "redemption_pct,settlement_date,mode,value,compounding\n"
        "CSV-1,fixed,INR,100,2024-03-15,2031-03-15,8.25,2,30/360 US,following,preceding,"
        "sample-weekends-only,false,100,2026-06-18,price_from_yield,7.90,semi_annual\n"
        "CSV-2,fixed,INR,100,2024-03-15,2030-03-15,7.50,2,ACT/365F,following,following,"
        "sample-weekends-only,false,100,2026-06-18,yield_from_clean,99.25,semi_annual\n"
    ).encode("utf-8")
    parsed_csv = parse_batch_csv_bytes(csv_text)
    assert len(parsed_csv) == 2

    out = run_batch(parsed_csv, workers=1, audit_pct=100.0)
    assert out.summary["valid_count"] == 2
    assert out.summary["error_count"] == 0
    assert out.summary["parity"]["parity_failures"] == 0

    write_batch_outputs(tmp_path, out.results, out.errors, out.summary, out.manifest)
    for fname in ("prices.csv", "prices.json", "errors.json", "summary.json", "manifest.json"):
        assert (tmp_path / fname).is_file()

    # Empty batch
    empty_out = run_batch([])
    assert empty_out.summary["count"] == 0
    assert empty_out.summary["valid_count"] == 0

    # JSON array format
    json_items = parse_batch_json_bytes(b'[{"bond": {"instrument_id": "J1"}, "valuation": {}}]')
    assert len(json_items) == 1


def test_worker_crash_records_chunk_errors_without_aborting() -> None:
    """Edge case: worker killed mid-batch marks its chunk failed without silent loss."""
    items = [
        {
            "bond": {
                "instrument_id": f"W-{i}",
                "kind": "fixed",
                "issue_date": "2024-01-01",
                "maturity_date": "2027-01-01",
                "coupon_rate": "7.0",
                "frequency": 2,
                "day_count": "ACT/365F",
            },
            "valuation": {"settlement_date": "2025-01-01", "mode": "price_from_yield", "yield_pct": "7.0"},
        }
        for i in range(4)
    ]

    class _CrashingPool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _CrashingPool:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def submit(self, fn: Any, payload: Any) -> Future[Any]:
            fut: Future[Any] = Future()
            if payload[0][0][0] == 2:
                fut.set_exception(RuntimeError("simulated worker SIGKILL"))
            else:
                fut.set_result(fn(payload))
            return fut

    with patch("bondengine.batch.runner.ProcessPoolExecutor", _CrashingPool):
        out = run_batch(items, workers=2, chunk_size=2)

    assert len(out.results) + len(out.errors) == 4
    assert len(out.results) == 2
    assert len(out.errors) == 2
    assert all(e["code"] == "WORKER_CRASHED" for e in out.errors)
