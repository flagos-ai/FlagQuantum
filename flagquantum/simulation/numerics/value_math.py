# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 symbolics.math_funcs.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/symbolics/math_funcs.py

"""NumPy scalar semantics for independent numerical source comparisons."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from flagquantum.core.value_math import SymbolicComplex, SymbolicInt, SymbolicReal
from flagquantum.core.value_math import log2 as log2
from flagquantum.core.value_parameters import is_symbolic_value

if TYPE_CHECKING:
    from sympy import Expr


def ceil(value: SymbolicReal) -> SymbolicInt:
    """Round with the source scalar conversion and symbolic classification."""
    if type(value) in (int, float, bool) or not is_symbolic_value(value):
        import numpy as np

        return int(np.ceil(value))
    from sympy import ceiling

    return cast("Expr", ceiling(value))


def floor(value: SymbolicReal) -> SymbolicInt:
    """Retain the source numeric floor conversion and symbolic expression type."""
    if type(value) in (int, float, bool) or not is_symbolic_value(value):
        import numpy as np

        return int(np.floor(value))
    from sympy import floor as symbolic_floor

    return cast("Expr", symbolic_floor(value))


def pi(*values: object) -> SymbolicReal:
    """Select symbolic pi when any declared parameter is symbolic."""
    if is_symbolic_value(*values):
        from sympy import pi as symbolic_pi

        return cast("Expr", symbolic_pi)
    import numpy as np

    return np.pi


def sexp(value: SymbolicComplex) -> SymbolicComplex:
    """Preserve NumPy exponential dispatch and symbolic exact expressions."""
    if is_symbolic_value(value):
        from sympy import exp

        return cast("Expr", exp(value))
    import numpy as np

    return cast(SymbolicComplex, np.exp(value))


def sarg(value: SymbolicComplex) -> SymbolicReal:
    """Return the principal argument with the source concrete float conversion."""
    if is_symbolic_value(value):
        from sympy import arg

        return cast("Expr", arg(value))
    import numpy as np

    return float(np.angle(value))


def acos(value: SymbolicReal) -> SymbolicReal:
    """Preserve NumPy arccos dtype, warning and symbolic dispatch."""
    if not is_symbolic_value(value):
        import numpy as np

        return cast(SymbolicReal, np.arccos(value))
    from sympy import acos as symbolic_acos

    return cast("Expr", symbolic_acos(value))


def sconj(value: SymbolicComplex) -> SymbolicComplex:
    """Keep the source symbolic or NumPy conjugation protocol."""
    if is_symbolic_value(value):
        from sympy import conjugate

        return cast("Expr", conjugate(value))
    import numpy as np

    return cast(SymbolicComplex, np.conjugate(value))


def bit_length(value: SymbolicReal) -> SymbolicInt:
    """Keep the source zero interval and ordered floor/log2/ceil calculation."""
    concrete = type(value) in (int, float, bool) or not is_symbolic_value(value)
    if concrete and 0 <= value < 1:
        return 0
    return ceil(log2(floor(value) + 1))
