"""Atomic source constructors retain exact tensors through native append."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from collections import Counter
from typing import Any

import pytest
import torch

from examples.algorithms.binary_field_arithmetic import FieldOperation
from flagquantum import Circuit
from flagquantum.compiler.formats.component_library.resolution import (
    resolve_component_program,
)
from flagquantum.compiler.registers.layout.register_binding import bind_register_program
from flagquantum.core.ir.program import verify_program_record
from flagquantum.ecosystem.legacy.atomic_fixture_factories import (
    atomic_fixture_factories,
)
from flagquantum.errors import SerializationError
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("kind", ("TestAtom", "TestTwoBitOp", "TestGWRAtom"))
@pytest.mark.parametrize("tag", (None, "label"))
@pytest.mark.parametrize("adjoint", (False, True))
def test_atomic_constructor_tensor_append_and_separate_model(
    kind: str, tag: str | None, adjoint: bool
) -> None:
    from qualtran.bloqs.for_testing import atom
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    arguments: dict[str, Any] = {}
    if kind != "TestTwoBitOp":
        arguments["tag"] = tag
    if kind == "TestGWRAtom":
        arguments["is_adjoint"] = adjoint
    original = getattr(atom, kind)(**arguments)
    program = resolve_component_program(
        _library(original, 0), 0, atomic_fixture_factories()
    )
    assert verify_program_record(program) == ()
    width = 2 if kind == "TestTwoBitOp" else 1
    ports = tuple((index,) for index in reversed(range(width)))
    bound = bind_register_program(program, ports)
    assert bound.outputs == ports and not bound.events
    assert Counter(g.name for g in bound.circuit.instructions) == (
        {} if kind == "TestGWRAtom" else {"cx" if width == 2 else "x": 1}
    )
    if kind != "TestTwoBitOp":
        assert get_cost_value(original, QECGatesCost()).t == 100
    # Source tensors interleave register output/input axes. Convert to a matrix
    # before accounting for the reversed physical register placement.
    source = torch.as_tensor(original.tensor_contract().copy(), dtype=torch.complex128)
    expected = source.reshape(1 << width, 1 << width)
    if width == 2:
        expected = expected.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4)
    for column in range(1 << width):
        initial = torch.eye(1 << (width + 1), dtype=torch.complex128)[:, 2 * column]
        circuit = Circuit(width + 1, inputs=initial, dtype=initial.dtype)
        circuit.append(FieldOperation(width + 1, bound.circuit.instructions))
        wanted = torch.zeros_like(initial)
        wanted[::2] = expected[:, column]
        torch.testing.assert_close(circuit.state().flatten(), wanted, atol=0, rtol=0)
    values = torch.arange(1, 1 + (1 << (width + 1)), dtype=torch.float64)
    initial = torch.complex(values, 3 - values)
    initial /= initial.norm()
    circuit = Circuit(width + 1, inputs=initial, dtype=initial.dtype)
    circuit.append(FieldOperation(width + 1, bound.circuit.instructions))
    wanted = (expected @ initial.reshape(1 << width, 2)).flatten()
    torch.testing.assert_close(circuit.state().flatten(), wanted, atol=1e-14, rtol=0)


def test_atomic_constructor_rejects_malformed_metadata() -> None:
    factory = atomic_fixture_factories()["qualtran.bloqs.for_testing.atom.TestGWRAtom"]
    for arguments in ({"tag": 1}, {"is_adjoint": 2}, {"unexpected": 1}):
        with pytest.raises(SerializationError):
            factory("atom", None, arguments)
    with pytest.raises(SerializationError, match="signature"):
        factory("atom", (), {})
