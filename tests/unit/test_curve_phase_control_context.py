"""ECC phase control adapters retain actual source calls and refused leaves."""

import sys
from unittest.mock import patch

import pytest

from flagquantum.compiler.formats.legacy_component_library import (
    deserialize_component_library,
    serialize_component_library,
)
from flagquantum.compiler.formats.legacy_component_resolution import (
    resolve_component_program,
)
from flagquantum.core.ir.program import verify_program_record
from flagquantum.ecosystem._elliptic_curve_phase_library import (
    elliptic_curve_phase_factories,
)
from tests.unit.test_component_hierarchy_control import compare_layers
from tests.unit.test_ecc_addition_model import frozen_source as frozen_source
from tests.unit.test_elliptic_curve_phase_components import (
    frozen_phase_files as frozen_phase_files,
)
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize(
    "window,double,depth",
    (
        (1, False, 0),
        (1, True, 0),
        (3, False, 0),
        (3, True, 0),
        (1, False, 1),
        (1, True, 1),
    ),
)
def test_controlled_phase_source_parent_and_distinct_point_roles(
    window: int, double: bool, depth: int
) -> None:
    from qualtran._infra.controlled import Controlled
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.bloqs.cryptography.ecc.find_ecc_private_key import FindECCPrivateKey

    point = ECPoint(0, 1, 3, 0)
    parent = (
        FindECCPrivateKey(3, point, 2 * point, window, 1)
        if double
        else ECPhaseEstimateR(3, point, window, 1)
    )
    source = parent.controlled()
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
    terminals = {function.name for function in record.functions[1:]}
    pairs = compare_layers(record, source, terminals)
    assert len(record.functions[0].blocks[0].operations) == (
        6 if double else 4 + 3 // window
    )
    if double:
        for name, child in tuple(pairs.items()):
            if isinstance(child, Controlled) and isinstance(
                child.subbloq, ECPhaseEstimateR
            ):
                terminals.remove(name)
        pairs = compare_layers(record, source, terminals)
        assert {
            child.subbloq.point
            for child in pairs.values()
            if isinstance(child, Controlled)
            and isinstance(child.subbloq, ECPhaseEstimateR)
        } == {point, 2 * point}


@pytest.mark.parametrize("values", (0, (1, 0), (0, 1, 1)))
def test_phase_predicate_control_has_a_distinct_positive_owner(
    values: int | tuple[int, ...],
) -> None:
    import numpy as np
    from qualtran import CtrlSpec
    from qualtran._infra.controlled import Controlled
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint

    source = ECPhaseEstimateR(3, ECPoint(0, 1, 3, 0)).controlled(
        CtrlSpec(cvs=np.asarray(values))
    )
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
    terminals = {function.name for function in record.functions[1:]}
    pairs = compare_layers(record, source, terminals)
    for name, child in tuple(pairs.items()):
        if isinstance(child, Controlled) and isinstance(
            child.subbloq, ECPhaseEstimateR
        ):
            terminals.remove(name)
    compare_layers(record, source, terminals)
