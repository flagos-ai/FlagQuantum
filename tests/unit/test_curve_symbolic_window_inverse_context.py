"""Keep inverse curve graphs and rounded history for symbolic multiply windows."""

import sys
from importlib import import_module
from unittest.mock import patch

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import_module("cirq")
    import sympy
    from qualtran import DecomposeNotImplementedError
    from qualtran.bloqs.cryptography.ecc import ec_add
except ModuleNotFoundError as error:
    unavailable_reference(error)

from flagquantum.compiler.formats.component_library.library import (
    deserialize_component_library,
    serialize_component_library,
)
from flagquantum.compiler.formats.component_library.resolution import (
    resolve_component_program,
)
from flagquantum.compiler.registers.component_definition_match import (
    component_definition_matcher,
)
from flagquantum.ecosystem._elliptic_curve_adjoint_library import (
    elliptic_curve_adjoint_factories,
)
from tests.unit.test_curve_adjoint_constructor_context import assert_curve_inverse
from tests.unit.test_ecc_addition_model import frozen_source as frozen_source
from tests.unit.test_legacy_arithmetic_factories import _library
from tests.unit.test_symbolic_modular_doubling_calls import assert_unbound

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize(
    "kind,calls",
    (
        ("_ECAddStepTwo", 24),
        ("_ECAddStepThree", 24),
        ("_ECAddStepFour", 28),
        ("_ECAddStepFive", 16),
        ("ECAdd", 6),
    ),
)
def test_symbolic_window_inverse_available_graph_and_exact_history(
    kind: str, calls: int
) -> None:
    source = getattr(ec_add, kind)(3, 3, sympy.Symbol("w")).adjoint()
    previous = None
    for depth in (0, 1):
        encoded = serialize_component_library(_library(source, depth))
        library = deserialize_component_library(encoded)
        assert serialize_component_library(library) == encoded
        denied = {
            name: None
            for name in sys.modules
            if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
        }
        with patch.dict(sys.modules, denied):
            record = resolve_component_program(
                library, 0, elliptic_curve_adjoint_factories()
            )
        assert len(record.functions[0].blocks[0].operations) == calls
        if previous is not None:
            assert component_definition_matcher(record)(
                record.functions[0].name, previous
            )
        previous = record
    pairs = assert_curve_inverse(record, source)
    functions = {function.name: function for function in record.functions}
    multipliers = 0
    for name, child in pairs.items():
        original = child
        while type(original).__name__ == "Adjoint":
            original = original.subbloq
        if type(original).__name__ != "DirtyOutOfPlaceMontgomeryModMul":
            continue
        assert not functions[name].blocks
        with pytest.raises(
            DecomposeNotImplementedError, match="symbolic decomposition"
        ):
            child.decompose_bloq()
        registers = functions[name].registers
        assert registers is not None
        history = next(
            register for register in registers if register.name == "qrom_indices"
        )
        assert (
            history.dtype.num_qubits
            == ((original.bitsize + original.window_size - 1) // original.window_size)
            * original.window_size
        )
        multipliers += 1
    assert multipliers >= 2
    assert_unbound(record)
