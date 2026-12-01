"""Native metadata arithmetic remains usable without optional numerical packages."""

import builtins
import math

import pytest

from flagquantum.core import value_math

pytestmark = pytest.mark.unit


def test_native_scalar_math_uses_no_optional_imports(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"numpy", "sympy"}:
            raise AssertionError(f"Unexpected optional import {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert value_math.ceil(2**100 + 1) == 2**100 + 1
    assert value_math.floor(2**100 + 1) == 2**100 + 1
    assert value_math.ceil(0.2) == 1
    assert value_math.floor(-0.2) == -1
    assert value_math.pi() == math.pi
    assert value_math.sexp(0) == 1.0
    assert value_math.sexp(0j) == 1 + 0j
    assert value_math.sarg(-1j) == -math.pi / 2
    assert value_math.acos(1) == 0.0
    assert value_math.sconj(1 + 2j) == 1 - 2j
    with pytest.raises(ValueError, match="math domain"):
        value_math.acos(2)
    with pytest.raises(OverflowError):
        value_math.sexp(1000)
