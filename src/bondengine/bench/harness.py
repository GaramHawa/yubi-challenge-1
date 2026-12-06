"""Benchmark, statistical validation, and cProfile harness (section 10)."""

from __future__ import annotations

import cProfile
import io
import json
import os
import platform
import pstats
import time
import tracemalloc
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from bondengine.api import create_app
from bondengine.batch import run_batch
from bondengine.demand import analyze_demand
from bondengine.domain import DemandBid, TermSheet, ValuationRequest
from bondengine.pricing import (
    build_fast_table,
    price_and_deriv_from_yield_vec,
    price_bond_fast,
    price_bond_reference,
    solve_yield_vec,
)


def _generate_book(n: int, seed: int = 20260618) -> list[dict[str, Any]]:
    """Deterministic seeded N-bond portfolio generator (mirrors scripts/gen_synthetic_book.py)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    kinds = ("fixed", "fixed", "fixed", "zero", "step_up", "amortizing")
    freqs = (1, 2, 4)
    day_counts = ("ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA", "30/360 US", "30E/360")
    bdcs = ("following", "modified_following", "preceding")
    base_issue = date(2021, 1, 15)
    settle_base = date(2026, 6, 18)

    kind_idx = rng.integers(0, len(kinds), size=n)
    freq_idx = rng.integers(0, len(freqs), size=n)
    dc_idx = rng.integers(0, len(day_counts), size=n)
    bdc_idx = rng.integers(0, len(bdcs), size=n)
    issue_offsets = rng.integers(0, 720, size=n)
    tenor_years = rng.integers(2, 16, size=n)
    coupons = rng.integers(400, 1150, size=n)
    yields = rng.integers(350, 1200, size=n)

    items: list[dict[str, Any]] = []
    for i in range(n):
        k = kinds[int(kind_idx[i])]
        f = 0 if k == "zero" else freqs[int(freq_idx[i])]
        dc = day_counts[int(dc_idx[i])]
        bdc = bdcs[int(bdc_idx[i])]
        iss = base_issue + timedelta(days=int(issue_offsets[i]))
        mat = date(iss.year + int(tenor_years[i]), iss.month, min(iss.day, 28))
        if mat <= settle_base + timedelta(days=90):
            mat = date(settle_base.year + 3, iss.month, min(iss.day, 28))
        cpn = f"{int(coupons[i]) / 100:.2f}" if k != "zero" else "0"
        bond: dict[str, Any] = {
            "instrument_id": f"SYN-{i:07d}",
            "kind": k,
            "currency": "INR",
            "face_value": "100",
            "issue_date": iss.isoformat(),
            "maturity_date": mat.isoformat(),
            "coupon_rate": cpn,
            "frequency": f,
            "day_count": dc,
            "business_day_convention": bdc,
            "maturity_business_day_convention": "preceding",
            "calendar": "sample-weekends-only",
            "end_of_month": False,
        }
        if k == "step_up":
            mid = iss + timedelta(days=(mat - iss).days // 2)
            bond["coupon_schedule"] = [
                {"from_date": iss.isoformat(), "rate": cpn},
                {"from_date": mid.isoformat(), "rate": f"{int(coupons[i]) / 100 + 1.0:.2f}"},
            ]
        elif k == "amortizing":
            bond["equal_installments"] = min(4, int(tenor_years[i]) * f)
        items.append(
            {
                "bond": bond,
                "valuation": {
                    "settlement_date": settle_base.isoformat(),
                    "mode": "price_from_yield",
                    "yield_pct": f"{int(yields[i]) / 100:.2f}",
                    "compounding": "street",
                },
            }
        )
    return items


def _trial_stats(samples: list[float], seed: int = 42) -> dict[str, Any]:
    """Compute median, PCG64 bootstrap 95% CI, and CV over independent trials."""
    arr = np.array(samples, dtype=np.float64)
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    cv = (std / mean) if mean > 0 else 0.0
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, arr.size, size=(2000, arr.size))
    boots = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "median": round(med, 3),
        "ci_95": [round(float(lo), 3), round(float(hi), 3)],
        "cv": round(cv, 4),
        "trials": len(samples),
    }


def _latency_percentiles_ms(ns_samples: list[int]) -> dict[str, float]:
    arr = np.array(ns_samples, dtype=np.float64) / 1_000_000.0
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def run_benchmark_suite(out_dir: Path, quick: bool = True) -> dict[str, Any]:
    """Run reproducible statistical benchmarks and save results to `out_dir/bench_summary.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_lat = 300 if quick else 10000
    batch_sizes = (1000, 5000) if quick else (1000, 10000, 100000)
    scale_n = 4000 if quick else 50000
    worker_counts = (1, 2, 4)
    trials = 3 if quick else 5

    # 1. Single-bond latency (20-year semi-annual = 40 cashflows, PERF-1)
    bond_40cf = TermSheet.from_dict(
        {
            "instrument_id": "BENCH-40CF",
            "kind": "fixed",
            "face_value": "100",
            "issue_date": "2024-03-15",
            "maturity_date": "2044-03-15",
            "coupon_rate": "8.25",
            "frequency": 2,
            "day_count": "30/360 US",
        }
    )
    req_40cf = ValuationRequest.from_dict(
        {"settlement_date": "2026-06-18", "mode": "price_from_yield", "yield_pct": "7.90"},
        bond_40cf,
    )
    # Warm-up
    for _ in range(50):
        price_bond_reference(bond_40cf, req_40cf)
        price_bond_fast(bond_40cf, req_40cf)

    ref_ns: list[int] = []
    fast_ns: list[int] = []
    for _ in range(n_lat):
        t0 = time.perf_counter_ns()
        price_bond_reference(bond_40cf, req_40cf)
        ref_ns.append(time.perf_counter_ns() - t0)
        t1 = time.perf_counter_ns()
        price_bond_fast(bond_40cf, req_40cf)
        fast_ns.append(time.perf_counter_ns() - t1)

    ref_lat = _latency_percentiles_ms(ref_ns)
    fast_lat = _latency_percentiles_ms(fast_ns)

    # 2. Prebuilt CSR throughput & memory (PERF-2, PERF-3, PERF-5, PERF-6)
    prebuilt_n = 20000
    book_20k = _generate_book(prebuilt_n, seed=101)
    bonds_20k = [TermSheet.from_dict(it["bond"]) for it in book_20k]
    reqs_20k = [ValuationRequest.from_dict(it["valuation"], b) for b, it in zip(bonds_20k, book_20k, strict=True)]
    csr_table, _ = build_fast_table(bonds_20k, reqs_20k)
    y_vec = np.array([float(r.yield_pct or 7) / 100.0 for r in reqs_20k], dtype=np.float64)

    # Warm-up
    p_target, _ = price_and_deriv_from_yield_vec(csr_table, y_vec)
    solve_yield_vec(csr_table, p_target)

    pfy_rates: list[float] = []
    yfp_rates: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        p_out, _ = price_and_deriv_from_yield_vec(csr_table, y_vec)
        pfy_rates.append(prebuilt_n / max(time.perf_counter() - t0, 1e-9))

        t1 = time.perf_counter()
        solve_yield_vec(csr_table, p_out)
        yfp_rates.append(prebuilt_n / max(time.perf_counter() - t1, 1e-9))

    # Reference throughput on 500 bonds for PERF-5 speed-up
    t0 = time.perf_counter()
    for b, r in zip(bonds_20k[:500], reqs_20k[:500], strict=True):
        price_bond_reference(b, r)
    ref_bps = 500.0 / max(time.perf_counter() - t0, 1e-9)
    prebuilt_pfy_stats = _trial_stats(pfy_rates)
    speedup_vs_ref = round(prebuilt_pfy_stats["median"] / max(ref_bps, 1e-9), 1)

    # 3. End-to-end throughput at batch_sizes (PERF-4)
    e2e_results: dict[str, Any] = {}
    for sz in batch_sizes:
        sub_book = _generate_book(sz, seed=202 + sz)
        e2e_rates: list[float] = []
        last_out = None
        for _ in range(trials):
            last_out = run_batch(sub_book, workers=1, audit_pct=0.0, cache_enabled=False)
            e2e_rates.append(float(last_out.summary["bonds_per_second"]))
        e2e_results[str(sz)] = _trial_stats(e2e_rates)

    # 4. Worker scaling (PERF-8) & determinism check
    scale_book = _generate_book(scale_n, seed=303)
    scaling: dict[str, Any] = {}
    scale_hashes: list[str] = []
    base_time = None
    for w in worker_counts:
        t0 = time.perf_counter()
        out_w = run_batch(scale_book, workers=w, audit_pct=0.0)
        dt = max(time.perf_counter() - t0, 1e-9)
        if base_time is None:
            base_time = dt
        spd = base_time / dt
        eff = spd / w
        scaling[str(w)] = {
            "wall_time_s": round(dt, 4),
            "bonds_per_second": round(scale_n / dt, 2),
            "speedup": round(spd, 3),
            "efficiency": round(eff, 3),
        }
        scale_hashes.append(str(out_w.summary["output_hash"]))

    # 5. Parity statistics on 2k (quick) or 100k (full)
    audit_book = _generate_book(2000 if quick else 100000, seed=404)
    tracemalloc.start()
    audit_out = run_batch(audit_book, workers=1, audit_pct=1.0 if not quick else 5.0)
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 6. Web UI single-bond latency (PERF-7)
    client = TestClient(create_app())
    ui_ns: list[int] = []
    ui_form = {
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
        "mode": "price_from_yield",
        "yield_pct": "7.90",
        "compounding": "semi_annual",
    }
    for _ in range(5):
        client.post("/", data=ui_form)
    for _ in range(30):
        tu = time.perf_counter_ns()
        client.post("/", data=ui_form)
        ui_ns.append(time.perf_counter_ns() - tu)
    ui_lat = _latency_percentiles_ms(ui_ns)

    # 7. Elasticity recovery check (DEM-7)
    dem_bids = [
        DemandBid(f"H{i}", "2026", Decimal(str(p)), Decimal(f"{1e8 * (p ** -2.2):.10f}"))
        for i, p in enumerate((95.0, 97.0, 99.0, 101.0, 103.0))
    ]
    da = analyze_demand(dem_bids, source_kind="history")
    elasticity_err = abs(float(da.constant_elasticity["elasticity"]) - (-2.2))

    # 8. cProfile top 10 cumulative functions on end-to-end batch
    prof = cProfile.Profile()
    prof_book = _generate_book(2000 if quick else 50000, seed=505)
    prof.enable()
    run_batch(prof_book, workers=1, audit_pct=0.0, cache_enabled=False)
    prof.disable()
    sio = io.StringIO()
    ps = pstats.Stats(prof, stream=sio).sort_stats("cumtime")
    ps.print_stats(10)

    summary = {
        "mode": "quick" if quick else "full",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "os": platform.platform(),
            "processor": platform.processor(),
            "logical_cores": os.cpu_count(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        },
        "single_bond_latency": {
            "n_reps": n_lat,
            "reference_40cf": ref_lat,
            "fast_40cf": fast_lat,
        },
        "throughput": {
            "prebuilt_price_from_yield_bps": prebuilt_pfy_stats,
            "prebuilt_yield_from_price_bps": _trial_stats(yfp_rates),
            "reference_price_from_yield_bps": round(ref_bps, 2),
            "fast_vs_ref_speedup": speedup_vs_ref,
            "end_to_end_bps": e2e_results,
        },
        "memory": {
            "bytes_per_cashflow_row": round(csr_table.bytes_per_cashflow_row(), 2),
            "tracemalloc_peak_mb": round(peak_mem / (1024 * 1024), 2),
        },
        "worker_scaling": scaling,
        "determinism_equal_across_workers": len(set(scale_hashes)) == 1,
        "parity": audit_out.summary["parity"],
        "web_ui_latency": ui_lat,
        "elasticity_recovery_abs_error": round(elasticity_err, 12),
        "cprofile_top10": sio.getvalue(),
    }

    (out_dir / "bench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
