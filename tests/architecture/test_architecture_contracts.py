"""Executable architecture gates for the installable FD package topology."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.architecture

ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = ROOT / "src"
PACKAGE_ROOT = SRC_ROOT / "finite_difference_options"
ARCHITECTURE_DOC = ROOT / "docs" / "ARCHITECTURE.md"
CANONICAL_INVENTORY_DOC = ROOT / "docs" / "CANONICAL_IMPLEMENTATION_INVENTORY.md"
ARCHITECTURE_CONTRACT = ROOT / "docs" / "architecture_contract.toml"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
DISTRIBUTION_PACKAGE = "finite_difference_options"

EXPECTED_PACKAGE_BOUNDARIES = {
    "api",
    "boundary_conditions",
    "cli",
    "contracts",
    "exceptions",
    "greeks",
    "grids",
    "instruments",
    "integrations",
    "models",
    "plotting",
    "pricing",
    "processes",
    "solvers",
    "utils",
    "validation",
}

REQUIRED_ARCHITECTURE_PHRASES = {
    "Target package topology",
    "Dependency direction",
    "Compatibility and deprecation policy",
    "Architecture fitness gates",
    "No module imports the distribution as `src`",
    "No new root package under `src/`",
    "Canonical implementation consolidation",
    "docs/CANONICAL_IMPLEMENTATION_INVENTORY.md",
    "haircut-engine",
}


def test_architecture_contract_file_is_executable_source_of_truth() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/check_architecture_contract.py"],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _load_architecture_contract() -> dict[str, object]:
    return tomllib.loads(ARCHITECTURE_CONTRACT.read_text(encoding="utf-8"))


def _module_path_for_public_import(public_import: str) -> Path:
    suffix = public_import.removeprefix(DISTRIBUTION_PACKAGE).removeprefix(".")
    return PACKAGE_ROOT if not suffix else PACKAGE_ROOT.joinpath(*suffix.split("."))


def test_architecture_document_exists_and_covers_required_package_rules() -> None:
    assert ARCHITECTURE_DOC.is_file(), "docs/ARCHITECTURE.md is the architecture source of truth."
    text = ARCHITECTURE_DOC.read_text(encoding="utf-8")
    missing = sorted(phrase for phrase in REQUIRED_ARCHITECTURE_PHRASES if phrase not in text)
    assert not missing, "docs/ARCHITECTURE.md is missing required package language: " + ", ".join(missing)


def test_current_distribution_package_boundaries_are_declared() -> None:
    actual = {
        path.name
        for path in PACKAGE_ROOT.iterdir()
        if path.is_dir() and not path.name.startswith("__") and any(path.rglob("*.py"))
    }
    unexpected = actual - EXPECTED_PACKAGE_BOUNDARIES
    missing = EXPECTED_PACKAGE_BOUNDARIES - actual
    assert not unexpected, (
        "New package boundaries must be added to docs/ARCHITECTURE.md and the architecture "
        f"baseline before code lands. Unexpected packages: {sorted(unexpected)}"
    )
    assert not missing, (
        "Removed package boundaries must shrink docs/ARCHITECTURE.md and the architecture "
        f"baseline in the same PR. Missing packages: {sorted(missing)}"
    )


def test_ci_exposes_packaging_and_architecture_gates() -> None:
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")
    assert "tests/architecture" in workflow, "CI must run the architecture gate from tests/architecture."
    assert "tests/test_packaging_contract.py" in workflow, "CI must run the packaging contract."
    assert "python -m build --sdist --wheel" in workflow, "CI must build the sdist and wheel."


def test_canonical_capability_inventory_is_executable_and_blocks_duplicate_stacks() -> None:
    contract = _load_architecture_contract()
    capabilities = contract.get("canonical_capabilities", [])
    assert isinstance(capabilities, list)
    assert len(capabilities) >= 7
    inventory = CANONICAL_INVENTORY_DOC.read_text(encoding="utf-8")

    names: set[str] = set()
    for capability in capabilities:
        assert isinstance(capability, dict)
        name = capability["name"]
        assert isinstance(name, str)
        assert name not in names
        names.add(name)
        assert name in inventory

        canonical_modules = capability.get("canonical_modules", [])
        public_imports = capability.get("public_imports", [])
        forbidden_legacy_modules = capability.get("forbidden_legacy_modules", [])
        compatibility_shims = capability.get("compatibility_shims", [])
        assert isinstance(canonical_modules, list) and canonical_modules
        assert isinstance(public_imports, list) and public_imports
        assert isinstance(forbidden_legacy_modules, list)
        assert isinstance(compatibility_shims, list)

        for module_path in canonical_modules:
            assert isinstance(module_path, str)
            full_path = ROOT / module_path
            assert full_path.exists(), f"{name} canonical path is missing: {module_path}"
            if full_path.is_dir():
                assert any(full_path.rglob("*.py")), f"{name} canonical package has no Python files: {module_path}"

        for public_import in public_imports:
            assert isinstance(public_import, str)
            assert public_import == DISTRIBUTION_PACKAGE or public_import.startswith(f"{DISTRIBUTION_PACKAGE}.")
            import_path = _module_path_for_public_import(public_import)
            assert import_path.is_dir() or import_path.with_suffix(".py").is_file(), public_import

        for legacy_path in forbidden_legacy_modules:
            assert isinstance(legacy_path, str)
            assert not (ROOT / legacy_path).exists(), f"Forbidden duplicate implementation exists: {legacy_path}"
            assert legacy_path in inventory

        for shim_path in compatibility_shims:
            assert isinstance(shim_path, str)
            full_path = ROOT / shim_path
            assert full_path.is_file()
            assert PACKAGE_ROOT in full_path.parents


@pytest.mark.parametrize("mutation", ["remove_owner", "new_unowned"])
def test_solver_ownership_gate_refuses_uninventoried_modules(tmp_path, mutation) -> None:
    """Private kernels need the same executable ownership discipline as facades."""
    import importlib.util
    import shutil

    spec = importlib.util.spec_from_file_location("fd_contract_gate", ROOT / "scripts/check_architecture_contract.py")
    assert spec is not None and spec.loader is not None
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    for name in ("src", "docs", ".github"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "AGENTS.md", tmp_path / "AGENTS.md")
    contract = tmp_path / "docs/architecture_contract.toml"
    if mutation == "remove_owner":
        contract.write_text(
            contract.read_text().replace('  "src/finite_difference_options/solvers/_tridiagonal.py",\n', "")
        )
    else:
        (tmp_path / "src/finite_difference_options/solvers/unowned.py").write_text('"""Unreviewed kernel."""\n')
    errors = checker.validate_contract(tmp_path, contract)
    assert any("Unowned implementation" in error for error in errors), errors
