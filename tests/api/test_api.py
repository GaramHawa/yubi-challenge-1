"""HTTP API endpoint, schema/domain error, Decimal JSON float, and security tests (section 6.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from bondengine.api import create_app


def test_api_health_version_conventions() -> None:
    client = TestClient(create_app())
    assert client.get("/api/v1/health").json()["status"] == "ok"
    ver = client.get("/api/v1/version").json()
    assert "engine_version" in ver and "numpy_version" in ver
    conv = client.get("/api/v1/conventions").json()
    dc_keys = [d["key"] for d in conv["day_counts"]]
    assert "30/360 US" in dc_keys
    assert "ACT/ACT ICMA" in dc_keys


def test_api_price_schedule_and_json_float_decimal_parsing(
    example_bond_payload: dict[str, Any],
) -> None:
    client = TestClient(create_app())

    r_sched = client.post("/api/v1/schedule", json={"bond": example_bond_payload["bond"]})
    assert r_sched.status_code == 200
    assert len(r_sched.json()["cashflows"]) == 14

    r_price = client.post("/api/v1/price", json=example_bond_payload)
    assert r_price.status_code == 200
    data = r_price.json()
    assert data["instrument_id"] == "EXAMPLE-NCD-2031"
    assert len(data["explain"]) == 5

    r_both = client.post("/api/v1/price", json={**example_bond_payload, "engine": "both"})
    assert r_both.status_code == 200
    assert r_both.json()["parity"]["within_inv03"] is True

    # JSON float 0.1 parsed via parse_float=Decimal without binary float noise
    float_payload = {
        "bond": {**example_bond_payload["bond"], "coupon_rate": 0.1},
        "valuation": {**example_bond_payload["valuation"], "yield_pct": 0.1},
    }
    r_flt = client.post("/api/v1/price", json=float_payload)
    assert r_flt.status_code == 200
    assert r_flt.json()["yield_pct"] == "0.10000000"


def test_api_market_batch_and_demand() -> None:
    client = TestClient(create_app())
    sample_dir = Path(__file__).resolve().parents[2] / "data" / "sample"

    # Market store round trip
    market_raw = (sample_dir / "market_sample.json").read_bytes()
    r_mkt = client.post("/api/v1/market-data", content=market_raw)
    assert r_mkt.status_code == 200
    sid = r_mkt.json()["snapshot_id"]
    r_get = client.get(f"/api/v1/market-data/{sid}")
    assert r_get.status_code == 200
    assert r_get.json()["snapshot_id"] == sid

    # Multipart CSV batch upload
    csv_bytes = (sample_dir / "bonds_sample.csv").read_bytes()
    r_batch = client.post(
        "/api/v1/batch",
        files={"file": ("bonds_sample.csv", csv_bytes, "text/csv")},
        data={"workers": "1", "audit_pct": "100"},
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["summary"]["valid_count"] == 5

    # Reject disallowed extension (.zip)
    r_zip = client.post(
        "/api/v1/batch",
        files={"file": ("archive.zip", b"PK\x03\x04", "application/zip")},
    )
    assert r_zip.status_code == 400
    assert r_zip.json()["code"] == "INVALID_FILE_TYPE"

    # Demand analyze
    r_dem = client.post(
        "/api/v1/demand/analyze",
        json={
            "bids": [
                {"bidder_id": "A", "timestamp": "t1", "price": "99.0", "quantity_face": "100"},
                {"bidder_id": "B", "timestamp": "t2", "price": "100.0", "quantity_face": "100"},
                {"bidder_id": "C", "timestamp": "t3", "price": "101.0", "quantity_face": "100"},
            ],
            "issue_size": "200",
        },
    )
    assert r_dem.status_code == 200
    assert r_dem.json()["clearing"]["clearing_price"] == 100.0


def test_api_domain_400_and_malformed_json() -> None:
    client = TestClient(create_app())
    r_bad = client.post("/api/v1/price", content=b"{bad json")
    assert r_bad.status_code == 400
    assert r_bad.json()["code"] == "PARSE_ERROR"

    r_nan = client.post("/api/v1/price", content=b'{"bond": {"face_value": NaN}}')
    assert r_nan.status_code == 400
    assert r_nan.json()["code"] == "INVALID_DECIMAL"
