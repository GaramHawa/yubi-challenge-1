"""Static determinism and no-float precision guards (INV-16, DET-1, section 8.2)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "bondengine"


def test_inv_16_no_wall_clock_or_unseeded_randomness() -> None:
    """DET-1: No datetime.now, time.time, stdlib random., or uuid4 in engine packages (outside bench/)."""
    for py_file in _SRC_ROOT.rglob("*.py"):
        if "bench" in py_file.parts:
            continue
        text = py_file.read_text(encoding="utf-8")
        for token in ("datetime.now", "time.time", "uuid4"):
            assert token not in text, f"Forbidden determinism violation '{token}' in {py_file}"
        assert not re.search(r"(?<!np\.)\brandom\.", text), (
            f"Forbidden stdlib random. usage in {py_file}"
        )
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "random", f"Forbidden 'import random' in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "random", f"Forbidden 'from random import ...' in {py_file}"


def test_inv_16_no_floats_in_reference_daycount_or_schedule() -> None:
    """Section 8.2: No float() calls or float literals in reference pricing, scalar daycount, or schedule."""
    exact_files = [
        _SRC_ROOT / "pricing" / "reference.py",
        _SRC_ROOT / "pricing" / "solver.py",
        _SRC_ROOT / "pricing" / "analytics.py",
        _SRC_ROOT / "pricing" / "prep.py",
        _SRC_ROOT / "pricing" / "spread.py",
        _SRC_ROOT / "daycount" / "base.py",
        _SRC_ROOT / "daycount" / "conventions.py",
        *(_SRC_ROOT / "schedule").glob("*.py"),
    ]
    for path in exact_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                raise AssertionError(f"Float literal {node.value!r} forbidden in {path.name}:{node.lineno}")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "float"
            ):
                raise AssertionError(f"float() call forbidden in {path.name}:{node.lineno}")
