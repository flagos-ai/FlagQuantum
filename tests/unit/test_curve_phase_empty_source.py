"""The source empty scalar phase has one available, still-refused terminal call."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import sys
from unittest.mock import patch

import pytest

from flagquantum.compiler.formats.component_library.library import (
    deserialize_component_library,
    serialize_component_library,
)
from flagquantum.compiler.formats.component_library.resolution import (
    resolve_component_program,
)
from flagquantum.ecosystem._elliptic_curve_phase_library import (
    elliptic_curve_phase_factories,
)
from tests.unit.test_component_hierarchy_control import compare_layers
from tests.unit.test_elliptic_curve_phase_components import (
    frozen_phase_files as frozen_phase_files,
)
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize(
    "mode",
    (
        "forward",
        "inverse",
        "control",
        "control_inverse",
        "inverse_control",
        "second_control",
    ),
)
def test_empty_scalar_source_available_parent_keeps_its_single_call(mode: str) -> None:
    from qualtran import Controlled, CtrlSpec
    from qualtran._infra.adjoint import Adjoint
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint

    base = ECPhaseEstimateR(0, ECPoint(0, 1, 3))
    source = {
        "forward": base,
        "inverse": Adjoint(base),
        "control": base.controlled(),
        "control_inverse": Controlled(Adjoint(base), CtrlSpec()),
        "inverse_control": Adjoint(base.controlled()),
        "second_control": base.controlled().controlled(),
    }[mode]
    library = deserialize_component_library(
        serialize_component_library(_library(source, 0))
    )
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(library, 0, elliptic_curve_phase_factories())
    assert len(record.functions[0].blocks[0].operations) == 1
    compare_layers(record, source, {f.name for f in record.functions[1:]})


def test_empty_terminal_still_has_original_missing_fourier_argument() -> None:
    from qualtran import BloqError
    from qualtran.bloqs.cryptography._factoring_shims import MeasureQFT

    with pytest.raises(BloqError, match="does not accept Soquets"):
        MeasureQFT(0).decompose_bloq()
