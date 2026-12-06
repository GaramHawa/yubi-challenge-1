"""Verify SUBMISSION.md word budget, required headings, pins, repo schema, and git state."""

from __future__ import annotations

import argparse
import re
import subprocess
import tomllib
from pathlib import Path

REQUIRED_HEADINGS: tuple[str, ...] = (
    "# Problem 1 - High-Precision Bond Pricing Engine",
    "## 1. Problem Definition",
    "## 2. Solution Approach with use case",
    "## 3. User Interface Design",
    "## 4. System Architecture & Technical Approach",
    "## 5. Invariants, Concurrency & Edge Conditions",
    "## 6. Empirical Benchmarks & Performance Metrics",
    "## 7. Trade-Off Analysis & Scalability Limits",
    "## 8. AI Assistance Audit Log",
)

REQUIRED_ROOT_ITEMS: tuple[str, ...] = (
    "README.md",
    "SUBMISSION.md",
    "Dockerfile",
    "src",
    "tests",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate submission readiness.")
    parser.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="Warn instead of failing on unfilled [...] candidate header placeholders.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Skip clean git working tree check.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    failures: list[str] = []

    for item in REQUIRED_ROOT_ITEMS:
        if not (root / item).exists():
            failures.append(f"Missing required root item: {item}")

    sub_path = root / "SUBMISSION.md"
    sub_text = sub_path.read_text(encoding="utf-8")
    words = len(sub_text.split())
    print(f"SUBMISSION.md word count: {words} / 800")
    if words > 800:
        failures.append(f"SUBMISSION.md exceeds 800 words ({words}).")

    # Verify required headings appear in exact order
    pos = -1
    for heading in REQUIRED_HEADINGS:
        idx = sub_text.find(heading)
        if idx < 0:
            failures.append(f"Missing heading in SUBMISSION.md: {heading}")
        elif idx <= pos:
            failures.append(f"Out-of-order heading in SUBMISSION.md: {heading}")
        else:
            pos = idx

    # Check leftover [...] placeholders
    placeholders = re.findall(r"\[[^\]]+\]", sub_text)
    if placeholders:
        msg = f"Unfilled placeholders in SUBMISSION.md: {placeholders}"
        if args.allow_placeholders:
            print(f"WARNING: {msg}")
        else:
            failures.append(msg)

    # Check exact dependency pins & hashes
    pyproj = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    for dep in list(pyproj["project"]["dependencies"]) + list(
        pyproj["project"]["optional-dependencies"]["dev"]
    ):
        if "==" not in dep:
            failures.append(f"Unpinned dependency in pyproject.toml: {dep}")
    for lock_name in ("requirements.lock", "requirements-dev.lock"):
        lock_text = (root / lock_name).read_text(encoding="utf-8")
        if "--hash=sha256:" not in lock_text:
            failures.append(f"Lockfile missing sha256 hashes: {lock_name}")

    # Check clean git working tree
    if not args.allow_dirty:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        if proc.stdout.strip():
            failures.append(f"Git working tree is not clean:\n{proc.stdout.strip()}")

    if failures:
        for f in failures:
            print(f"ERROR: {f}")
        return 1
    print("SUBMISSION CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
