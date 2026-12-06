"""Command-line interface for bondengine (section 6.1, 8.6)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn

from bondengine.batch import parse_batch_csv_bytes, parse_batch_json_bytes, run_batch
from bondengine.bench import run_benchmark_suite
from bondengine.config import ENGINE_VERSION
from bondengine.demand import (
    analyze_demand,
    parse_demand_csv_bytes,
    parse_demand_json_bytes,
    parse_demand_rows,
)
from bondengine.domain import (
    PricingMode,
    TermSheet,
    ValuationRequest,
    parse_iso_date,
    parse_json_strict,
)
from bondengine.errors import BondEngineError
from bondengine.io import pricing_result_to_dict, read_safe_utf8_bytes, write_batch_outputs
from bondengine.market import parse_market_snapshot
from bondengine.pricing import price_bond_both, price_bond_fast, price_bond_reference
from bondengine.pricing.spread import price_bond_from_curve_reference
from bondengine.web.selfcheck import run_selfcheck


def _print_environment_fingerprint() -> None:
    """Print deterministic runtime versions and environment fingerprint."""
    print(f"bondengine={ENGINE_VERSION}")
    print(f"python={platform.python_version()}")
    print(f"numpy={np.__version__}")
    print(f"platform={platform.platform()}")
    print(f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', 'unset')}")
    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}")


def _cmd_price(args: argparse.Namespace) -> int:
    """Price a single bond from JSON term sheet."""
    raw_bond = parse_json_strict(read_safe_utf8_bytes(args.bond))
    bond_dict = raw_bond["bond"] if isinstance(raw_bond, dict) and "bond" in raw_bond else raw_bond
    bond = TermSheet.from_dict(bond_dict)

    val_dict: dict[str, Any] = {"mode": args.mode, "explain": args.explain}
    if args.settle:
        val_dict["settlement_date"] = args.settle
    if args.value is not None:
        if args.mode == PricingMode.PRICE_FROM_YIELD.value:
            val_dict["yield_pct"] = args.value
        elif args.mode in (PricingMode.YIELD_FROM_CLEAN.value, PricingMode.SPREAD_FROM_PRICE.value):
            val_dict["clean_price"] = args.value
        elif args.mode == PricingMode.YIELD_FROM_DIRTY.value:
            val_dict["dirty_price"] = args.value
        elif args.mode == PricingMode.PRICE_FROM_CURVE.value:
            val_dict["z_spread_bps"] = args.value
    req = ValuationRequest.from_dict(val_dict, bond)

    snapshot = (
        parse_market_snapshot(parse_json_strict(read_safe_utf8_bytes(args.market)))
        if args.market
        else None
    )

    if args.engine == "reference":
        if req.mode in (PricingMode.PRICE_FROM_CURVE.value, PricingMode.SPREAD_FROM_PRICE.value):
            if snapshot is None:
                print("Error: curve mode requires --market", file=sys.stderr)
                return 1
            res = price_bond_from_curve_reference(bond, req, snapshot)
        else:
            res = price_bond_reference(bond, req)
        print(json.dumps(pricing_result_to_dict(res), indent=2))
        return 0
    if args.engine == "fast":
        res = price_bond_fast(bond, req, snapshot=snapshot)
        print(json.dumps(pricing_result_to_dict(res), indent=2))
        return 0

    ref, fast, parity = price_bond_both(bond, req, snapshot=snapshot)
    print(
        json.dumps(
            {
                "reference": pricing_result_to_dict(ref),
                "fast": pricing_result_to_dict(fast),
                "parity": parity,
            },
            indent=2,
        )
    )
    return 0 if parity["within_inv03"] else 1


def _cmd_batch(args: argparse.Namespace) -> int:
    """Run batch pricing and write outputs under --out DIR."""
    bond_bytes = read_safe_utf8_bytes(args.bonds)
    raw_items = (
        parse_batch_csv_bytes(bond_bytes)
        if Path(args.bonds).suffix.lower() == ".csv"
        else parse_batch_json_bytes(bond_bytes)
    )
    snapshot = None
    snapshot_raw = None
    if args.market:
        snapshot_raw = parse_json_strict(read_safe_utf8_bytes(args.market))
        snapshot = parse_market_snapshot(snapshot_raw)

    out = run_batch(
        raw_items,
        snapshot=snapshot,
        snapshot_raw=snapshot_raw,
        workers=max(1, args.workers),
        audit_pct=args.audit_pct,
    )
    write_batch_outputs(Path(args.out), out.results, out.errors, out.summary, out.manifest)
    print(json.dumps(out.summary, indent=2))
    return 0


def _cmd_demand(args: argparse.Namespace) -> int:
    """Run demand elasticity analysis and write JSON summary under --out DIR."""
    raw_bytes = read_safe_utf8_bytes(args.book)
    raw_rows = (
        parse_demand_json_bytes(raw_bytes)
        if Path(args.book).suffix.lower() == ".json"
        else parse_demand_csv_bytes(raw_bytes)
    )
    bond = None
    if args.bond:
        raw_b = parse_json_strict(read_safe_utf8_bytes(args.bond))
        b_dict = raw_b["bond"] if isinstance(raw_b, dict) and "bond" in raw_b else raw_b
        bond = TermSheet.from_dict(b_dict)
    settle = parse_iso_date(args.settle, "settle") if args.settle else None
    bids, kind = parse_demand_rows(raw_rows, bond=bond, settlement_date=settle, compounding="semi_annual")
    analysis = analyze_demand(
        bids,
        source_kind=kind,
        bond=bond,
        settlement_date=settle,
        compounding="semi_annual",
        issue_size=args.issue_size,
        lot_size=args.lot_size,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": analysis.summary,
        "demand_curve": list(analysis.demand_curve),
        "arc_elasticities": list(analysis.arc_elasticities),
        "constant_elasticity": analysis.constant_elasticity,
        "linear_demand": analysis.linear_demand,
        "clearing": analysis.clearing,
        "allotments": list(analysis.allotments),
        "what_if": analysis.what_if,
        "warnings": list(analysis.warnings),
        "input_hash": analysis.input_hash,
        "output_hash": analysis.output_hash,
    }
    (out_dir / "demand_analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(analysis.summary)
    return 0


def _cmd_selfcheck(args: argparse.Namespace) -> int:
    """Run fast invariant smoke suite."""
    report = run_selfcheck()
    for chk in report["checks"]:
        status = "PASS" if chk["ok"] else "FAIL"
        print(f"[{status}] {chk['name']}: {chk['detail']}")
    print(f"Completed in {report['duration_s']}s")
    return 0 if report["passed"] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    """Run benchmark suite (--quick or --full) and write summaries under --out."""
    quick = not args.full
    summary = run_benchmark_suite(Path(args.out), quick=quick)
    print(
        f"bench ({summary['mode']}): "
        f"ref_p99={summary['single_bond_latency']['reference_40cf']['p99_ms']}ms, "
        f"prebuilt_pfy={summary['throughput']['prebuilt_price_from_yield_bps']['median']} b/s, "
        f"prebuilt_yfp={summary['throughput']['prebuilt_yield_from_price_bps']['median']} b/s, "
        f"speedup={summary['throughput']['fast_vs_ref_speedup']}x, "
        f"bytes/cf={summary['memory']['bytes_per_cashflow_row']}"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Start Uvicorn web UI and API server."""
    uvicorn.run("bondengine.api.app:app", host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_run_sample(args: argparse.Namespace) -> int:
    """Run end-to-end sample evaluation pipeline (section 8.6)."""
    _print_environment_fingerprint()
    failing: list[str] = []

    sc = run_selfcheck()
    if not sc["passed"]:
        failing.append("selfcheck")

    sample_dir = Path(__file__).resolve().parents[2] / "data" / "sample"
    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Price sample bonds in both engines + batch + determinism check
    bonds_file = sample_dir / "bonds_sample.json"
    market_file = sample_dir / "market_sample.json"
    if bonds_file.is_file() and market_file.is_file():
        raw_items = parse_batch_json_bytes(bonds_file.read_bytes())
        snap_raw = parse_json_strict(market_file.read_bytes())
        snap = parse_market_snapshot(snap_raw)
        b1 = run_batch(raw_items, snapshot=snap, snapshot_raw=snap_raw, workers=1, audit_pct=100.0)
        b2 = run_batch(raw_items, snapshot=snap, snapshot_raw=snap_raw, workers=2, audit_pct=100.0)
        if b1.summary["output_hash"] != b2.summary["output_hash"]:
            failing.append("determinism")
        if b1.summary["parity"]["parity_failures"] > 0:
            failing.append("parity")
        write_batch_outputs(out_dir, b1.results, b1.errors, b1.summary, b1.manifest)
        print(
            f"sample_bonds: count={b1.summary['count']} valid={b1.summary['valid_count']} "
            f"errors={b1.summary['error_count']} parity_max_diff={b1.summary['parity']['max_abs_clean_diff']}"
        )

    demand_file = sample_dir / "demand_sample.csv"
    if demand_file.is_file() and bonds_file.is_file():
        first_bond = TermSheet.from_dict(parse_batch_json_bytes(bonds_file.read_bytes())[0]["bond"])
        raw_d = parse_demand_csv_bytes(demand_file.read_bytes())
        bids, kind = parse_demand_rows(
            raw_d,
            bond=first_bond,
            settlement_date=parse_iso_date("2026-06-18", "settle"),
            compounding="semi_annual",
        )
        da = analyze_demand(
            bids,
            source_kind=kind,
            bond=first_bond,
            settlement_date=parse_iso_date("2026-06-18", "settle"),
            compounding="semi_annual",
            issue_size=1500.0,
            lot_size=10.0,
        )
        (out_dir / "demand_summary.json").write_text(
            json.dumps({"summary": da.summary, "clearing": da.clearing}, indent=2),
            encoding="utf-8",
        )
        print(f"demand: {da.summary}")

    # Step 4: 20,000-bond synthetic book with 1% reference audit
    from bondengine.bench.harness import _generate_book

    synth_items = _generate_book(20000, seed=20260618)
    synth_out = run_batch(synth_items, workers=1, audit_pct=1.0)
    if synth_out.summary["parity"]["parity_failures"] > 0 or synth_out.summary["error_count"] > 0:
        failing.append("synthetic_20k")
    print(
        f"synthetic_20k: count={synth_out.summary['valid_count']} "
        f"bps={synth_out.summary['bonds_per_second']} "
        f"audited={synth_out.summary['parity']['audited_count']} "
        f"max_diff={synth_out.summary['parity']['max_abs_clean_diff']}"
    )

    # Step 6: Quick benchmark
    bench_summary = run_benchmark_suite(out_dir / "bench", quick=True)
    print(
        f"quick_bench: pfy={bench_summary['throughput']['prebuilt_price_from_yield_bps']['median']} b/s, "
        f"yfp={bench_summary['throughput']['prebuilt_yield_from_price_bps']['median']} b/s, "
        f"bytes_per_cf={bench_summary['memory']['bytes_per_cashflow_row']}"
    )

    if failing:
        print(f"FAILED CHECKS: {', '.join(failing)}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="bondengine",
        description="High-Precision Bond Pricing Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run-sample", help="Run one-command end-to-end sample evaluation")
    p_run.set_defaults(func=_cmd_run_sample)

    p_price = sub.add_parser("price", help="Price a single bond from JSON")
    p_price.add_argument("--bond", required=True, help="Path to bond term sheet JSON")
    p_price.add_argument("--mode", required=True, help="Pricing mode")
    p_price.add_argument("--value", required=False, help="Input value (yield, price, or spread)")
    p_price.add_argument("--settle", required=False, help="Settlement date YYYY-MM-DD")
    p_price.add_argument(
        "--engine",
        choices=("reference", "fast", "both"),
        default="reference",
        help="Pricing engine to use",
    )
    p_price.add_argument("--market", required=False, help="Optional market snapshot JSON")
    p_price.add_argument("--explain", action="store_true", help="Include explain trace")
    p_price.set_defaults(func=_cmd_price)

    p_batch = sub.add_parser("batch", help="Run batch pricing over CSV or JSON")
    p_batch.add_argument("--bonds", required=True, help="Path to bonds JSON or CSV")
    p_batch.add_argument("--market", required=False, help="Path to market snapshot JSON")
    p_batch.add_argument("--out", required=True, help="Output directory")
    p_batch.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    p_batch.add_argument("--audit-pct", type=float, default=1.0, help="Reference audit sample %")
    p_batch.set_defaults(func=_cmd_batch)

    p_demand = sub.add_parser("demand", help="Run demand and price-elasticity analysis")
    p_demand.add_argument("--book", required=True, help="Path to bid book / history CSV")
    p_demand.add_argument("--bond", required=False, help="Optional bond JSON for yield bids")
    p_demand.add_argument("--settle", required=False, help="Settlement date for yield bids")
    p_demand.add_argument("--issue-size", type=float, required=False, help="Target issue size")
    p_demand.add_argument("--lot-size", type=float, default=1.0, help="Lot size for allotment")
    p_demand.add_argument("--out", required=True, help="Output directory")
    p_demand.set_defaults(func=_cmd_demand)

    p_bench = sub.add_parser("bench", help="Run benchmark suite")
    bench_group = p_bench.add_mutually_exclusive_group()
    bench_group.add_argument("--quick", action="store_true", help="Run reduced-size benchmark")
    bench_group.add_argument("--full", action="store_true", help="Run full benchmark suite")
    p_bench.add_argument("--out", required=True, help="Benchmark output directory")
    p_bench.set_defaults(func=_cmd_bench)

    p_sc = sub.add_parser("selfcheck", help="Run fast invariant smoke suite")
    p_sc.set_defaults(func=_cmd_selfcheck)

    p_serve = sub.add_parser("serve", help="Start HTTP API and web UI server")
    p_serve.add_argument("--port", type=int, default=8000, help="Port to bind")
    p_serve.add_argument("--host", default="127.0.0.1", help="Host to bind")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    func = getattr(args, "func", None)
    if func is None:
        print(f"Subcommand '{args.command}' is not yet implemented.", file=sys.stderr)
        return 2
    try:
        return int(func(args))
    except BondEngineError as exc:
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        return 1
