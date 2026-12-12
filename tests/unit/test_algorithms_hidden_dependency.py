"""Keep the core algorithms import independent of optional numerical profiles."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]

# Inspect native algorithms and their independent reference consumers.
ALGORITHMS_PACKAGE = ROOT / "flagquantum" / "algorithms"
ALGORITHMS_TEST_GLOB = "test_algorithms_*.py"

FORBIDDEN_MODULE = "numpy"


def _algorithm_modules() -> list[Path]:
    """Return every module of the algorithms package, in path order."""
    return sorted(ALGORITHMS_PACKAGE.rglob("*.py"))


def _algorithm_tests() -> list[Path]:
    """Return every algorithms unit test file, in path order."""
    return sorted((ROOT / "tests" / "unit").glob(ALGORITHMS_TEST_GLOB))


def _scanned_files() -> list[Path]:
    """Return every file this guard reads."""
    return _algorithm_modules() + _algorithm_tests()


def _is_forbidden(module: str) -> bool:
    """Return whether a dotted module name is the forbidden module or inside it."""
    return module == FORBIDDEN_MODULE or module.startswith(f"{FORBIDDEN_MODULE}.")


def _forbidden_imports(path: Path) -> list[str]:
    """Return a ``line: statement`` description of every numpy import in ``path``.

    Both statement forms are read at every level of the file, so an import inside
    a function, a class body, or a ``try`` block is found the same as a top-level
    one. Nothing is executed: the file is parsed and the import nodes inspected.

    Args:
        path: The source file to read.

    Returns:
        One description per forbidden import, in line order, empty if there is none.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    offenders: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_forbidden(alias.name):
                    offenders.append((node.lineno, f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom):
            # A relative import has no module to resolve, and ``None`` is what an
            # ``from . import x`` gives; neither can name numpy.
            module = node.module or ""
            if _is_forbidden(module):
                offenders.append((node.lineno, f"from {module} import ..."))
    return [f"{line}: {statement}" for line, statement in sorted(offenders)]


def test_numerical_profiles_are_declared_and_core_import_is_independent() -> None:
    """Numerical imports require a declared profile and stay outside core imports."""
    from tools.architecture.check_dependency_policy import load_toml

    policy = load_toml(ROOT / "config/dependency-policy.toml")
    requirements = policy["test_environments"]["ftqc-reference"]
    assert any(item.startswith("numpy>=") for item in requirements)
    for path in _algorithm_modules():
        if _forbidden_imports(path):
            source = path.read_text()
            assert "Qualtran v0.7.0" in source, path
            assert "SPDX-License-Identifier: Apache-2.0" in source, path
    for path in _algorithm_tests():
        if _forbidden_imports(path):
            assert "pytest.mark.ftqc_reference" in path.read_text(), path
    code = """
import importlib.abc
import sys
class NoNumpy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy" or fullname.startswith("numpy."):
            raise ModuleNotFoundError("NumPy is absent from the core profile")
sys.meta_path.insert(0, NoNumpy())
import flagquantum.algorithms
assert "numpy" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=30)


def test_the_guard_scans_the_whole_algorithms_surface() -> None:
    """A scan that found nothing would pass the check above without checking anything.

    The files this guard must read are pinned here, so a moved package, a renamed
    test file, or a glob that stopped matching fails this test instead of quietly
    turning the guard above green.
    """
    modules = {path.relative_to(ROOT).as_posix() for path in _algorithm_modules()}
    tests = {path.relative_to(ROOT).as_posix() for path in _algorithm_tests()}

    assert "flagquantum/algorithms/__init__.py" in modules
    assert "flagquantum/algorithms/primitives/__init__.py" in modules
    # Every module the package currently ships, including ones added later: the
    # scan is recursive, so a module in a subdirectory is covered too.
    assert len(modules) >= 10, sorted(modules)
    assert "tests/unit/test_algorithms_package.py" in tests, sorted(tests)
    assert "tests/unit/test_algorithms_pca.py" in tests, sorted(tests)
    assert len(tests) >= 8, sorted(tests)


def test_the_forbidden_module_is_matched_on_the_dotted_boundary() -> None:
    """The module name decides, not the alias and not a lookalike prefix.

    ``numpy`` and ``numpy.linalg`` are violations; a package whose name merely
    starts with the same letters is not.
    """
    assert _is_forbidden("numpy")
    assert _is_forbidden("numpy.linalg")
    assert not _is_forbidden("numpyro")
    assert not _is_forbidden("numpy_helpers")
    assert not _is_forbidden("")
