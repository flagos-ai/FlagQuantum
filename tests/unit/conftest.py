"""Scoped dependencies for independently pinned source comparisons."""

import importlib
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests._reference_dependencies import unavailable_reference


@pytest.fixture
def independent_git_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let temporary repositories use their own index under CI."""
    monkeypatch.delenv("GIT_INDEX_FILE", raising=False)


@pytest.fixture
def isolated_git_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent a temporary repository from using the CI checkout's index."""
    monkeypatch.delenv("GIT_INDEX_FILE", raising=False)


@pytest.fixture
def tensor_width_reference() -> Iterator[None]:
    """Load the exact Quimb and Cotengra sources verified by the width test."""
    target = (
        Path(__file__).resolve().parents[3] / "ftqc-reference-env/tensor-width-deps"
    )
    versions = {"quimb": "1.15.0", "cotengra": "0.8.3"}
    for package in versions:
        if not (target / package).is_dir():
            unavailable_reference(
                ModuleNotFoundError(
                    f"Tensor width reference {package} is missing: {target}"
                )
            )
    prefixes = tuple(f"{package}." for package in versions)
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name in versions or name.startswith(prefixes)
    }
    for name in saved:
        del sys.modules[name]
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(target))
        try:
            for package, version in versions.items():
                reference = importlib.import_module(package)
                assert reference.__version__ == version
                assert reference.__file__ is not None
                assert (
                    Path(reference.__file__).resolve().is_relative_to(target.resolve())
                )
            yield
        finally:
            for name in tuple(sys.modules):
                if name in versions or name.startswith(prefixes):
                    del sys.modules[name]
            sys.modules.update(saved)


@pytest.fixture(scope="module")
def tensor_reference() -> Iterator[None]:
    """Keep the tensor source release separate from Qualtran's Quimb release."""
    target = (
        Path(__file__).resolve().parents[3] / "ftqc-reference-env/tensor-reference-deps"
    )
    if not (target / "quimb").is_dir():
        unavailable_reference(
            ModuleNotFoundError(f"Tensor reference is missing: {target}")
        )
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name == "quimb" or name.startswith("quimb.")
    }
    for name in saved:
        del sys.modules[name]
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(target))
        try:
            reference = importlib.import_module("quimb")
            assert reference.__version__ == "1.15.0"
            assert reference.__file__ is not None
            assert Path(reference.__file__).resolve().is_relative_to(target.resolve())
            yield
        finally:
            for name in tuple(sys.modules):
                if name == "quimb" or name.startswith("quimb."):
                    del sys.modules[name]
            sys.modules.update(saved)


@pytest.fixture
def native_sdist_project(tmp_path: Path) -> Path:
    """Build native sdists outside the source tree scanned by parallel tests."""
    root = Path(__file__).resolve().parents[2]
    project = tmp_path / "native-sdist-project"
    project.mkdir()
    for name in (
        "setup.py",
        "pyproject.toml",
        "MANIFEST.in",
        "README.md",
        "LICENSE",
        "NOTICE",
        "CITATION.cff",
    ):
        shutil.copyfile(root / name, project / name)
    for name in ("flagquantum", "third_party"):
        shutil.copytree(
            root / name,
            project / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so", "*.dylib"),
        )
    return project
