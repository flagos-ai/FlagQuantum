"""Published chemistry exports work in both package import orders."""

import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("canonical_first", (False, True))
def test_chemistry_select_exports_preserve_canonical_identity(canonical_first):
    code = """
import importlib
from pathlib import Path
pairs = (("SelectSparse", "sparse.select_sparse"),
         ("SelectTHC", "factorization.select_thc"),
         ("THCRotations", "factorization.thc_rotations"))
if CANONICAL_FIRST:
    for _, owner in pairs:
        importlib.import_module("flagquantum.algorithms.chemistry." + owner)
namespace = importlib.import_module("flagquantum.algorithms.primitives.multiplexers")
for name, owner in pairs:
    canonical = importlib.import_module("flagquantum.algorithms.chemistry." + owner)
    assert name in namespace.__all__
    assert getattr(namespace, name) is getattr(canonical, name)
    assert not (Path(namespace.__file__).parent / (owner.split(".")[-1] + ".py")).exists()
try:
    namespace.missing_export
except AttributeError:
    pass
else:
    raise AssertionError("Unknown export must fail")
"""
    code = code.replace("CANONICAL_FIRST", repr(canonical_first))
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)
