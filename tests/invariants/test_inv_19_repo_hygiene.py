"""Repository hygiene and dependency pinning verification (INV-19, M2)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_inv_19_required_root_schema() -> None:
    """Section 1.3: Five mandatory root items must exist with exact names."""
    for name in ("README.md", "SUBMISSION.md", "Dockerfile", "src", "tests"):
        assert (_REPO_ROOT / name).exists(), f"Missing mandatory root item: {name}"


def test_inv_19_strict_dependency_pinning_and_lockfile_hashes() -> None:
    """M2: All pyproject.toml deps use == pins; lockfiles contain SHA-256 hashes; Dockerfile pinned."""
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = list(pyproject["project"]["dependencies"])
    dev_deps = list(pyproject["project"]["optional-dependencies"]["dev"])

    for dep in deps + dev_deps:
        assert "==" in dep, f"Dependency lacks exact == pin: {dep}"
        assert not any(op in dep for op in (">=", "<=", "~=", "!=")), f"Floating range in {dep}"

    for lock_name in ("requirements.lock", "requirements-dev.lock"):
        lock_text = (_REPO_ROOT / lock_name).read_text(encoding="utf-8")
        assert "--hash=sha256:" in lock_text, f"{lock_name} has no sha256 hashes"
        for line in lock_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "--hash")):
                continue
            pkg_part = stripped.rstrip(" \\")
            assert "==" in pkg_part, f"Unpinned entry in {lock_name}: {pkg_part}"

    dockerfile = (_REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert not re.search(r"FROM\s+\S+:latest", dockerfile), "Dockerfile uses :latest"
    assert "--only-binary=:all:" in dockerfile
    assert "--require-hashes" in dockerfile
