"""Scoped dependencies for independently pinned source comparisons."""

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests._reference_dependencies import unavailable_reference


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
            assert Path(reference.__file__).resolve().is_relative_to(target.resolve())
            yield
        finally:
            for name in tuple(sys.modules):
                if name == "quimb" or name.startswith("quimb."):
                    del sys.modules[name]
            sys.modules.update(saved)
