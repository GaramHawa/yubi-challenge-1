"""End-to-end UI tests for all 5 pages and JS-disabled POST round trips (section 7.6)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from bondengine.api import create_app


def test_all_ui_pages_return_200_and_offline() -> None:
    client = TestClient(create_app())
    for route in ("/", "/batch", "/batch?demo=1", "/market", "/demand", "/demand?sample=1", "/verify"):
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} returned {resp.status_code}"
        assert "Bond Pricing Engine" in resp.text
        assert "http://" not in resp.text
        assert "https://" not in resp.text


def test_ui_price_post_roundtrip_without_js() -> None:
    client = TestClient(create_app())
    # Submit built-in example via standard HTML POST
    resp = client.post(
        "/",
        data={
            "instrument_id": "EXAMPLE-NCD-2031",
            "kind": "fixed",
            "currency": "INR",
            "face_value": "100",
            "issue_date": "2024-03-15",
            "maturity_date": "2031-03-15",
            "coupon_rate": "8.25",
            "frequency": "2",
            "day_count": "30/360 US",
            "business_day_convention": "following",
            "maturity_business_day_convention": "preceding",
            "calendar": "sample-weekends-only",
            "redemption_pct": "100",
            "settlement_date": "2026-06-18",
            "settlement_lag_days": "1",
            "mode": "price_from_yield",
            "yield_pct": "7.90",
            "compounding": "semi_annual",
            "engine": "reference",
            "final_period_simple_interest": "true",
        },
    )
    assert resp.status_code == 200
    assert "Clean price (without accrued interest)" in resp.text
    assert "Show calculation" in resp.text
    assert "input_hash" in resp.text


def test_ui_invalid_input_shows_summary_and_field_error() -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/",
        data={
            "instrument_id": "BAD-UI",
            "kind": "fixed",
            "currency": "INR",
            "face_value": "100",
            "issue_date": "15/03/2024",  # invalid non-ISO date
            "maturity_date": "2031-03-15",
            "coupon_rate": "8.25",
            "frequency": "2",
            "day_count": "30/360 US",
            "business_day_convention": "following",
            "maturity_business_day_convention": "preceding",
            "calendar": "sample-weekends-only",
            "redemption_pct": "100",
            "settlement_date": "2026-06-18",
            "mode": "price_from_yield",
            "yield_pct": "7.90",
            "compounding": "semi_annual",
        },
    )
    assert resp.status_code == 200
    assert "Please fix the following errors:" in resp.text
    assert 'class="field-error"' in resp.text
    assert "#field_issue_date" in resp.text


def test_ui_verify_post_runs_selfcheck() -> None:
    client = TestClient(create_app())
    resp = client.post("/verify")
    assert resp.status_code == 200
    assert "ALL CHECKS PASSED" in resp.text
