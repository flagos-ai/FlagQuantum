"""Mixed phase protocols transform stored calls rather than guessed signatures."""

# Optional comparison dependencies must be checked before dependent imports.
import pytest

pytest.importorskip("numpy")


import sys
from itertools import product
from typing import Any
from unittest.mock import patch

import numpy as np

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
from tests.unit.test_ecc_addition_model import frozen_source as frozen_source
from tests.unit.test_elliptic_curve_phase_components import (
    frozen_phase_files as frozen_phase_files,
)
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def _check(source: Any, double: bool, *, window_layer: bool = False) -> None:
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR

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
            while type(child).__name__ in {"Adjoint", "Controlled", "ControlledViaAnd"}:
                child = child.subbloq
            if isinstance(child, ECPhaseEstimateR):
                terminals.remove(name)
        pairs = compare_layers(record, source, terminals)
    if window_layer:
        from qualtran.bloqs.cryptography.ecc.ec_add_r import ECWindowAddR

        for name, child in tuple(pairs.items()):
            while type(child).__name__ in {"Adjoint", "Controlled", "ControlledViaAnd"}:
                child = child.subbloq
            if isinstance(child, ECWindowAddR):
                terminals.remove(name)
        compare_layers(record, source, terminals)


def _parent(double: bool, window: int = 1) -> Any:
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.bloqs.cryptography.ecc.find_ecc_private_key import FindECCPrivateKey

    point = ECPoint(0, 1, 3, 0)
    return (
        FindECCPrivateKey(3, point, 2 * point, window, 1)
        if double
        else ECPhaseEstimateR(3, point, window, 1)
    )


@pytest.mark.parametrize("double", (False, True))
@pytest.mark.parametrize(
    "operations", tuple("".join(word) for word in product("AC", repeat=3))
)
def test_all_three_operation_scalar_parent_orders(
    operations: str, double: bool
) -> None:
    from qualtran import Controlled, CtrlSpec
    from qualtran._infra.adjoint import Adjoint

    source = _parent(double)
    for operation in operations:
        source = Adjoint(source) if operation == "A" else Controlled(source, CtrlSpec())
    _check(source, double)


@pytest.mark.parametrize("values", (0, (1, 0), (0, 1, 1)))
@pytest.mark.parametrize("double", (False, True))
def test_explicit_adjoint_of_source_predicate_parent(
    values: int | tuple[int, ...], double: bool
) -> None:
    from qualtran import CtrlSpec
    from qualtran._infra.adjoint import Adjoint

    source = Adjoint(_parent(double).controlled(CtrlSpec(cvs=np.asarray(values))))
    _check(source, double)


@pytest.mark.parametrize("operations", ("ACA", "CAC"))
def test_mixed_window_protocols_include_the_available_point_layer(
    operations: str,
) -> None:
    from qualtran import Controlled, CtrlSpec
    from qualtran._infra.adjoint import Adjoint

    source = _parent(False, 3)
    for operation in operations:
        source = Adjoint(source) if operation == "A" else Controlled(source, CtrlSpec())
    _check(source, False, window_layer=True)


def test_symbolic_integer_one_retains_the_original_scalar_branch() -> None:
    import sympy
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint

    _check(ECPhaseEstimateR(3, ECPoint(0, 1, 3), sympy.Integer(1)), False)
