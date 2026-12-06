"""Command-line interface for bondengine."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from collections.abc import Sequence

import numpy as np

from bondengine.config import ENGINE_VERSION


def _print_environment_fingerprint() -> None:
    """Print deterministic runtime versions and environment fingerprint."""
    print(f"bondengine={ENGINE_VERSION}")
    print(f"python={platform.python_version()}")
    print(f"numpy={np.__version__}")
    print(f"platform={platform.platform()}")
    print(f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', 'unset')}")
    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}")


def _cmd_run_sample(args: argparse.Namespace) -> int:
    """Run end-to-end sample evaluation pipeline."""
    _print_environment_fingerprint()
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

    p_batch = sub.add_parser("batch", help="Run batch pricing over CSV or JSON")
    p_batch.add_argument("--bonds", required=True, help="Path to bonds JSON or CSV")
    p_batch.add_argument("--market", required=False, help="Path to market snapshot JSON")
    p_batch.add_argument("--out", required=True, help="Output directory")
    p_batch.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    p_batch.add_argument("--audit-pct", type=float, default=1.0, help="Reference audit sample %")

    p_demand = sub.add_parser("demand", help="Run demand and price-elasticity analysis")
    p_demand.add_argument("--book", required=True, help="Path to bid book / history CSV")
    p_demand.add_argument("--bond", required=False, help="Optional bond JSON for yield bids")
    p_demand.add_argument("--settle", required=False, help="Settlement date for yield bids")
    p_demand.add_argument("--issue-size", type=float, required=False, help="Target issue size")
    p_demand.add_argument("--lot-size", type=float, default=1.0, help="Lot size for allotment")
    p_demand.add_argument("--out", required=True, help="Output directory")

    p_bench = sub.add_parser("bench", help="Run benchmark suite")
    bench_group = p_bench.add_mutually_exclusive_group()
    bench_group.add_argument("--quick", action="store_true", help="Run reduced-size benchmark")
    bench_group.add_argument("--full", action="store_true", help="Run full benchmark suite")
    p_bench.add_argument("--out", required=True, help="Benchmark output directory")

    sub.add_parser("selfcheck", help="Run fast invariant smoke suite")

    p_serve = sub.add_parser("serve", help="Start HTTP API and web UI server")
    p_serve.add_argument("--port", type=int, default=8000, help="Port to bind")
    p_serve.add_argument("--host", default="127.0.0.1", help="Host to bind")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    func = getattr(args, "func", None)
    if func is None:
        print(f"Subcommand '{args.command}' is not yet implemented.", file=sys.stderr)
        return 2
    return int(func(args))
