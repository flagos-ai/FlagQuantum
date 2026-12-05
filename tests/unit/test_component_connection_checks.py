"""Frozen connection-table assertions before executable graph admission."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from dataclasses import replace

import pytest
from flagquantum_validation._component_connection_checks import (
    assert_component_connections,
    assert_connection_membership,
    assert_connection_uses,
    assert_connections_compatible,
)

from flagquantum.compiler.formats.legacy_component_library import (
    ComponentConnection,
    ComponentDeclaration,
    ComponentOccurrence,
    ComponentPort,
    LibraryBoundary,
    deserialize_component_library,
)
from flagquantum.core.ir.program.register_types import quantum_bit_type
from flagquantum.core.ir.program.registers import Register, RegisterSide

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def test_actual_source_wire_table_and_duplicate_failures() -> None:
    from qualtran.bloqs.for_testing import TestParallelCombo
    from qualtran.serialization.bloq import bloqs_to_proto
    from qualtran.testing import assert_valid_cbloq

    graph = TestParallelCombo().decompose_bloq()
    assert_valid_cbloq(graph)
    library = deserialize_component_library(bloqs_to_proto(graph).SerializeToString())
    root = library.entries[0]
    assert root.declaration.registers is not None and root.connections
    declarations = {entry.identifier: entry.declaration for entry in library.entries}
    assert_component_connections(
        root.declaration.registers, root.connections, declarations
    )
    with pytest.raises(ValueError, match="already"):
        assert_connection_uses((*root.connections, root.connections[0]))


@pytest.mark.parametrize("fault", ("boundary", "rank", "bound", "member", "side"))
def test_source_connection_fault_categories(fault: str) -> None:
    register = Register("q", quantum_bit_type(), (2,))
    left = ComponentPort(LibraryBoundary.INPUT, register, (0,))
    right = ComponentPort(ComponentOccurrence(0, 1), register, (0,))
    edge = ComponentConnection(left, right)
    declarations = {1: ComponentDeclaration("fixture", registers=(register,))}
    assert_component_connections((register,), (edge,), declarations)
    if fault == "boundary":
        bad = replace(edge, source=replace(left, owner=LibraryBoundary.OUTPUT))
        with pytest.raises(ValueError, match="boundary"):
            assert_component_connections((register,), (bad,), declarations)
    elif fault in {"rank", "bound", "member"}:
        if fault == "member":
            bad_port = replace(right, register=Register("absent", register.dtype, (2,)))
        else:
            bad_port = replace(right, index=() if fault == "rank" else (2,))
        with pytest.raises(ValueError):
            assert_connection_membership(
                (replace(edge, destination=bad_port),), declarations
            )
    else:
        bad_port = replace(
            right, register=Register("q", register.dtype, (2,), RegisterSide.RIGHT)
        )
        with pytest.raises(ValueError, match="side"):
            assert_connections_compatible((replace(edge, destination=bad_port),))


def test_original_missing_endpoint_and_negative_index_behavior() -> None:
    register = Register("q", quantum_bit_type(), (2,))
    # Source testing only checks seen boundaries, not completeness, and only the
    # upper index bound. Execution admission remains owned by Program verification.
    assert_component_connections((register,), (), {})
    port = ComponentPort(ComponentOccurrence(0, 1), register, (-1,))
    declarations = {1: ComponentDeclaration("fixture", registers=(register,))}
    assert_connection_membership((ComponentConnection(port, port),), declarations)
