"""Repository hygiene and dependency pinning verification (INV-19, M2)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from bondengine.calendars import BDC_REGISTRY, CALENDAR_REGISTRY
from bondengine.daycount import DAYCOUNT_REGISTRY
from bondengine.domain import COMPOUNDING_REGISTRY, FREQUENCY_REGISTRY, INSTRUMENT_KIND_REGISTRY
from bondengine.market import INTERPOLATOR_REGISTRY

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


def test_inv_19_readme_conventions_table_in_sync() -> None:
    """Section 11.1 item 6: README supported conventions table must list every registered key."""
    readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    all_registries = (
        INSTRUMENT_KIND_REGISTRY,
        DAYCOUNT_REGISTRY,
        BDC_REGISTRY,
        CALENDAR_REGISTRY,
        FREQUENCY_REGISTRY,
        COMPOUNDING_REGISTRY,
        INTERPOLATOR_REGISTRY,
    )
    for reg in all_registries:
        for key in reg:
            assert f"`{key}`" in readme, f"Registered key '{key}' missing from README.md conventions table"
