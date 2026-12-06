"""Concurrency stress test INV-18: 64 concurrent API requests match sequential results."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, getcontext
from typing import Any

from fastapi.testclient import TestClient

from bondengine.api import create_app


def test_inv_18_64_concurrent_api_requests_match_sequential(
    example_bond_payload: dict[str, Any],
) -> None:
    """INV-18: 64 concurrent requests equal sequential runs even with altered global Decimal context."""
    client = TestClient(create_app())
    payloads = []
    for i in range(64):
        p = {
            "bond": {
                **example_bond_payload["bond"],
                "instrument_id": f"CONC-{i:02d}",
                "coupon_rate": f"{6.0 + (i % 8) * 0.5:.2f}",
            },
            "valuation": {
                **example_bond_payload["valuation"],
                "yield_pct": f"{7.0 + (i % 10) * 0.25:.2f}",
            },
            "explain": False,
        }
        payloads.append(p)

    seq_hashes = [client.post("/api/v1/price", json=p).json()["output_hash"] for p in payloads]

    def _call(idx_and_payload: tuple[int, dict[str, Any]]) -> str:
        idx, payload = idx_and_payload
        # Intentionally corrupt thread-local Decimal precision to verify Trap T1 immunity
        getcontext().prec = 6 if idx % 2 == 0 else 12
        resp = client.post("/api/v1/price", json=payload)
        assert resp.status_code == 200
        return str(resp.json()["output_hash"])

    with ThreadPoolExecutor(max_workers=16) as pool:
        conc_hashes = list(pool.map(_call, enumerate(payloads)))

    assert conc_hashes == seq_hashes
    # Restore default prec if main thread ran
    assert Decimal("1") + Decimal("1") == Decimal("2")
