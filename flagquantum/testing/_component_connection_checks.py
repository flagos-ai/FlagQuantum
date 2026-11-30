# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.py composite connection assertions.

"""Inspect interchange connections before executable Program admission."""

from collections.abc import Iterable, Mapping

from flagquantum.compiler.formats.legacy_component_library import (
    ComponentConnection,
    ComponentDeclaration,
    ComponentOccurrence,
    ComponentPort,
    LibraryBoundary,
)
from flagquantum.core.ir.program.register_compatibility import (
    RegisterTypeCheckingSeverity,
    check_register_types_consistent,
)
from flagquantum.core.ir.program.registers import Register, RegisterSide
from flagquantum.core.value_parameters import is_symbolic_value


def assert_connection_boundaries(
    registers: Iterable[Register], connections: Iterable[ComponentConnection]
) -> None:
    """Retain original boundary membership, direction and duplicate checks."""
    registers = tuple(registers)
    allowed = {
        boundary: {
            ComponentPort(boundary, register, index)
            for register in registers
            if register.side & side
            for index in register.all_idxs()
        }
        for boundary, side in (
            (LibraryBoundary.INPUT, RegisterSide.LEFT),
            (LibraryBoundary.OUTPUT, RegisterSide.RIGHT),
        )
    }
    seen: set[ComponentPort] = set()
    for edge in connections:
        for port, expected in (
            (edge.source, LibraryBoundary.INPUT),
            (edge.destination, LibraryBoundary.OUTPUT),
        ):
            if not isinstance(port.owner, LibraryBoundary):
                continue
            if port.owner is not expected:
                raise ValueError(f"Invalid connection boundary: {port!r}")
            if port not in allowed[expected]:
                raise ValueError(
                    f"Boundary does not match declared registers: {port!r}"
                )
            if port in seen:
                raise ValueError(f"Boundary was already connected: {port!r}")
            seen.add(port)


def assert_connection_types(
    connections: Iterable[ComponentConnection],
    severity: RegisterTypeCheckingSeverity = RegisterTypeCheckingSeverity.LOOSE,
) -> None:
    """Apply the source dtype predicate independently of storage admission."""
    for edge in connections:
        if not check_register_types_consistent(
            edge.source.register.dtype, edge.destination.register.dtype, severity
        ):
            raise ValueError(f"Connection register types are incompatible: {edge!r}")


def assert_connections_compatible(connections: Iterable[ComponentConnection]) -> None:
    """Check positive quantum width, loose types and source/destination sides."""
    for edge in connections:
        for port in (edge.source, edge.destination):
            width = port.register.dtype.num_qubits
            if not is_symbolic_value(width) and width <= 0:
                raise ValueError(
                    f"Connection has an invalid number of qubits: {port!r}"
                )
        assert_connection_types((edge,))
        source_side = (
            RegisterSide.LEFT
            if edge.source.owner is LibraryBoundary.INPUT
            else RegisterSide.RIGHT
        )
        target_side = (
            RegisterSide.RIGHT
            if edge.destination.owner is LibraryBoundary.OUTPUT
            else RegisterSide.LEFT
        )
        if not edge.source.register.side & source_side:
            raise ValueError(f"Connection source register has invalid side: {edge!r}")
        if not edge.destination.register.side & target_side:
            raise ValueError(
                f"Connection destination register has invalid side: {edge!r}"
            )


def assert_connection_membership(
    connections: Iterable[ComponentConnection],
    declarations: Mapping[int, ComponentDeclaration],
) -> None:
    """Check index rank/bounds and internal port declaration membership."""
    for edge in connections:
        for port in (edge.source, edge.destination):
            if len(port.index) != len(port.register.shape):
                raise ValueError(f"Connection index has the wrong shape: {port!r}")
            if any(
                index >= size
                for index, size in zip(port.index, port.register.shape, strict=True)
            ):
                raise ValueError(f"Connection index exceeds register bounds: {port!r}")
            if isinstance(port.owner, ComponentOccurrence):
                declaration = declarations[port.owner.definition_id]
                if (
                    declaration.registers is None
                    or port.register not in declaration.registers
                ):
                    raise ValueError(
                        f"Connection register is absent from its declaration: {port!r}"
                    )


def assert_connection_uses(connections: Iterable[ComponentConnection]) -> None:
    """Retain the original duplicate-producer and duplicate-consumer checks."""
    produced: set[ComponentPort] = set()
    consumed: set[ComponentPort] = set()
    for edge in connections:
        if edge.source in produced:
            raise ValueError(f"Connection source was already produced: {edge.source!r}")
        produced.add(edge.source)
        if edge.destination in consumed:
            raise ValueError(
                f"Connection destination was already consumed: {edge.destination!r}"
            )
        consumed.add(edge.destination)


def assert_component_connections(
    registers: Iterable[Register],
    connections: Iterable[ComponentConnection],
    declarations: Mapping[int, ComponentDeclaration],
) -> None:
    """Run the complete original four-stage composite graph assertion."""
    edges = tuple(connections)
    assert_connection_boundaries(registers, edges)
    assert_connections_compatible(edges)
    assert_connection_membership(edges, declarations)
    assert_connection_uses(edges)
