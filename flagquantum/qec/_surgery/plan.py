"""Compile a static Clifford+T CircuitIR into a replayable protocol plan."""

from __future__ import annotations

from dataclasses import replace

from flagquantum.algorithms.logical_resources import (
    CLIFFORD_T_OPCODES,
)
from flagquantum.compiler.basis_conversion import convert_basis
from flagquantum.core.ir import CircuitIR
from flagquantum.errors import CapabilityError

_DURATIONS = (
    ("i", 1),
    ("x", 1),
    ("y", 1),
    ("z", 1),
    ("h", 2),
    ("s", 4),
    ("cx", 8),
    ("t", 12),
)
_EXPAND = {
    "sx": ("h", "s", "h"),
    "sxdg": ("h", "s", "z", "h"),
    "sdg": ("s", "z"),
    "tdg": ("t", "s", "z"),
}
_BASIS = tuple(op for op, _ in _DURATIONS) + tuple(_EXPAND)


def _lower(
    source: CircuitIR, *, max_added_operations: int = 256
) -> tuple[CircuitIR, list[int]]:
    """Preserve original indices through fixed basis translation and adjoints."""
    if source.measurements or source.observables:
        raise CapabilityError("expected a static unitary program without readout")
    for op in source:
        if op.name not in CLIFFORD_T_OPCODES or op.matrix is not None or op.params:
            raise CapabilityError(f"expected explicit Clifford+T, got {op.name}")
    converted = convert_basis(
        source, gates=_BASIS, max_added_operations=max_added_operations
    )
    lengths = {
        record.instruction_index: len(record.replacement_opcodes)
        for record in converted.decompositions
    }
    indices = [
        i for i in range(len(source.instructions)) for _ in range(lengths.get(i, 1))
    ]
    gates = []
    owners = []
    for owner, op in zip(indices, converted.program, strict=True):
        for name in _EXPAND.get(op.name, (op.name,)):
            gates.append(replace(op, name=name))
            owners.append(owner)
    return replace(converted.program, instructions=tuple(gates)).validate(), owners
