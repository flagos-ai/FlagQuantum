"""Exact ECC phase inverses retain source call identities after byte transport."""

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
from flagquantum.core.ir.program import verify_program_record
from flagquantum.ecosystem._elliptic_curve_phase_library import (
    elliptic_curve_phase_factories,
)
from tests.unit.test_component_hierarchy_control import compare_layers
from tests.unit.test_elliptic_curve_phase_components import (
    frozen_phase_files as frozen_phase_files,
)
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("window", (1, 3))
@pytest.mark.parametrize("double", (False, True))
@pytest.mark.parametrize("depth", (0, 1))
def test_exact_phase_inverse_source_calls_and_point_identity(
    window: int, double: bool, depth: int
) -> None:
    from qualtran._infra.adjoint import Adjoint
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.bloqs.cryptography.ecc.find_ecc_private_key import FindECCPrivateKey

    point = ECPoint(0, 1, 3, 0)
    forward = (
        FindECCPrivateKey(3, point, 2 * point, window, 1)
        if double
        else ECPhaseEstimateR(3, point, window, 1)
    )
    source = Adjoint(forward)
    encoded = serialize_component_library(_library(source, depth))
    library = deserialize_component_library(encoded)
    assert serialize_component_library(library) == encoded
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(library, 0, elliptic_curve_phase_factories())
    assert verify_program_record(record) == ()
    # Reused curve inverse certificates cover unchanged deep children. Compare
    # these new parent boundaries and then the two distinct stored phase bodies.
    terminals = {f.name for f in record.functions[1:]}
    pairs = compare_layers(record, source, terminals)
    assert len(record.functions[0].blocks[0].operations) == (
        6 if double else 3 + 3 // window + 1
    )
    if double:
        for name, child in tuple(pairs.items()):
            if isinstance(child, Adjoint) and isinstance(
                child.subbloq, ECPhaseEstimateR
            ):
                terminals.remove(name)
        pairs = compare_layers(record, source, terminals)
        phase_children = [
            child.subbloq
            for child in pairs.values()
            if isinstance(child, Adjoint)
            and isinstance(child.subbloq, ECPhaseEstimateR)
        ]
        assert {child.point for child in phase_children} == {point, 2 * point}
