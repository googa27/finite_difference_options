"""The compiled DTO/validation/metric boundaries are enforced, not just listed."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.architecture
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def contract_copy(tmp_path):
    spec = importlib.util.spec_from_file_location("fd_boundary_gate", ROOT / "scripts/check_architecture_contract.py")
    assert spec is not None and spec.loader is not None
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    for name in ("src", "docs", ".github"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "AGENTS.md", tmp_path / "AGENTS.md")
    return checker, tmp_path


@pytest.mark.parametrize(
    "module",
    [
        "integrations/_compiled_pde_contracts.py",
        "integrations/_compiled_pde_validation.py",
        "validation/fd_evidence/grid_metrics.py",
    ],
)
def test_extracted_module_is_required_by_contract(contract_copy, module):
    checker, root = contract_copy
    (root / "src/finite_difference_options" / module).unlink()
    errors = checker.validate_contract(root, root / "docs/architecture_contract.toml")
    assert any("canonical implementation path is missing" in error and module in error for error in errors), errors
