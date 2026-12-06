"""ECC phase control adapters retain actual source calls and refused leaves."""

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
    pytest.importorskip("numpy")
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


@pytest.mark.parametrize(
    "window,double", ((1, False), (1, True), (3, False), (3, True))
)
def test_control_of_exact_phase_inverse_retains_source_roles(
    window: int, double: bool
) -> None:
    from qualtran import Controlled, CtrlSpec
    from qualtran._infra.adjoint import Adjoint
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.bloqs.cryptography.ecc.find_ecc_private_key import FindECCPrivateKey

    point = ECPoint(0, 1, 3, 0)
    parent = (
        FindECCPrivateKey(3, point, 2 * point, window, 1)
        if double
        else ECPhaseEstimateR(3, point, window, 1)
    )
    source = Controlled(Adjoint(parent), CtrlSpec())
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
    if double:
        for name, child in tuple(pairs.items()):
            if (
                isinstance(child, Controlled)
                and isinstance(child.subbloq, Adjoint)
                and isinstance(child.subbloq.subbloq, ECPhaseEstimateR)
            ):
                terminals.remove(name)
        compare_layers(record, source, terminals)


@pytest.mark.parametrize(
    "window,double", ((1, False), (1, True), (3, False), (3, True))
)
def test_exact_reverse_of_controlled_phase_keeps_actual_source_order(
    window: int, double: bool
) -> None:
    from qualtran import Controlled
    from qualtran._infra.adjoint import Adjoint
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.bloqs.cryptography.ecc.find_ecc_private_key import FindECCPrivateKey

    point = ECPoint(0, 1, 3, 0)
    parent = (
        FindECCPrivateKey(3, point, 2 * point, window, 1)
        if double
        else ECPhaseEstimateR(3, point, window, 1)
    )
    source = Adjoint(parent.controlled())
    encoded = serialize_component_library(_library(source, 0))
    library = deserialize_component_library(encoded)
    assert serialize_component_library(library) == encoded
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(library, 0, elliptic_curve_phase_factories())
    terminals = {function.name for function in record.functions[1:]}
    pairs = compare_layers(record, source, terminals)
    if double:
        for name, child in tuple(pairs.items()):
            if (
                isinstance(child, Adjoint)
                and isinstance(child.subbloq, Controlled)
                and isinstance(child.subbloq.subbloq, ECPhaseEstimateR)
            ):
                terminals.remove(name)
        compare_layers(record, source, terminals)


@pytest.mark.parametrize(
    "window,double,count",
    (
        (1, False, 2),
        (1, True, 2),
        (1, False, 3),
        (1, True, 3),
        (3, False, 2),
        (3, True, 2),
    ),
)
def test_repeated_phase_controls_keep_nested_ports_and_point_identity(
    window: int, double: bool, count: int
) -> None:
    from qualtran import Controlled
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.bloqs.cryptography.ecc.find_ecc_private_key import FindECCPrivateKey

    point = ECPoint(0, 1, 3, 0)
    source = (
        FindECCPrivateKey(3, point, 2 * point, window, 1)
        if double
        else ECPhaseEstimateR(3, point, window, 1)
    )
    for _ in range(count):
        source = source.controlled()
    encoded = serialize_component_library(_library(source, 0))
    library = deserialize_component_library(encoded)
    assert serialize_component_library(library) == encoded
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        record = resolve_component_program(library, 0, elliptic_curve_phase_factories())
    terminals = {function.name for function in record.functions[1:]}
    pairs = compare_layers(record, source, terminals)
    if double:
        for name, child in tuple(pairs.items()):
            while isinstance(child, Controlled):
                child = child.subbloq
            if isinstance(child, ECPhaseEstimateR):
                terminals.remove(name)
        compare_layers(record, source, terminals)
