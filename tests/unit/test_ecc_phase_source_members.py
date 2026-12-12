"""Complete phase source members retain labels, fields and grouped multiplicity."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import sys
from unittest.mock import patch

import pytest
import sympy

from flagquantum.algorithms.cryptography.elliptic_curve_phase_estimation import (
    EllipticCurvePhaseEstimation,
)
from flagquantum.algorithms.cryptography.elliptic_curve_point import (
    ECPoint as NativePoint,
)
from tests.unit.test_elliptic_curve_phase_components import (
    frozen_phase_files as frozen_phase_files,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("symbolic", (False, True))
@pytest.mark.parametrize("window", (1, 2, 3))
def test_phase_label_constructor_selection_and_num_windows_without_sdks(
    symbolic: bool, window: int
) -> None:
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint

    n, p, x, y = sympy.symbols("n p x y")
    width, modulus, px, py = (n, p, x, y) if symbolic else (3, 3, 0, 1)
    source = ECPhaseEstimateR(width, ECPoint(px, py, modulus), window, 2)
    original = source.ec_add(R=source.point)
    expected_label, expected_windows = str(source), source.num_windows
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        native = EllipticCurvePhaseEstimation(
            width, NativePoint(px, py, modulus), window, 2
        )
        assert str(native) == expected_label
        calls = native.source_callees()
        choice = next(
            call
            for call in calls
            if isinstance(call, tuple) and call[0] in {"ECAddR", "ECWindowAddR"}
        )
        assert calls[choice] == expected_windows
        assert choice[0] == type(original).__name__
        assert choice[1] == original.n
        point = choice[2]
        assert (point.x, point.y, point.mod, point.curve_a) == (px, py, modulus, 0)
        if window != 1:
            assert choice[3:] == (original.add_window_size, original.mul_window_size)
