"""Shorten physical RX/RZ runs after target legalization for ideal execution."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from importlib import import_module
from math import isfinite
from typing import TYPE_CHECKING, cast

from flagquantum.core.ir.circuit import CircuitIR, Instruction

from .one_qubit_optimization import _scalar_angle

if TYPE_CHECKING:
    from ..lowering.target_legalization import TargetLegalizationResult

Rotation = tuple[bool, float]
_CompactRuns = Callable[[list[list[Rotation]]], list[list[Rotation] | None]]
_NumericGate = tuple[str, tuple[int, ...], tuple[float, ...]]
_CancelCommutations = Callable[[int, list[_NumericGate]], list[float | None]]
_ROUTING_METADATA = frozenset(
    {
        "layout_mapped",
        "logical_wires",
        "routed",
        "routed_from",
        "routing_phase",
        "routing_strategy",
        "source_instruction_index",
    }
)

_compact_runs: _CompactRuns | None
_cancel_commutations: _CancelCommutations | None
try:
    _rust = import_module(".._rust", __package__)
except ModuleNotFoundError as exc:
    if exc.name != "flagquantum.compiler._rust":
        raise
    _compact_runs = None
    _cancel_commutations = None
else:
    _compact_runs = cast(
        _CompactRuns | None, getattr(_rust, "compact_rx_rz_runs", None)
    )
    _cancel_commutations = cast(
        _CancelCommutations | None, getattr(_rust, "cancel_static_commutations", None)
    )


def _ordinary(instruction: Instruction) -> bool:
    return (
        instruction.matrix is None and instruction.metadata.keys() <= _ROUTING_METADATA
    )


def compact_routed_target_for_simulation(
    legal: TargetLegalizationResult,
) -> CircuitIR:
    """Derive ideal executable IR from the verified routed target program."""
    program = legal.program
    topology = legal.topology_legalization
    if (
        _compact_runs is None
        or topology is None
        or topology.direction_semantics != "undirected"
        or topology.allocation_identity is not None
        or not {"rx", "rz", "cz"}.issubset(
            legal.native_gate_legalization.native_opcodes
        )
    ):
        return program

    pending: dict[int, tuple[list[int], list[Rotation]]] = {}
    positions: list[list[int]] = []
    runs: list[list[Rotation]] = []

    def close(qubits: Iterable[int]) -> None:
        for wire in qubits:
            indices, rotations = pending.pop(wire, ([], []))
            if len(indices) > 1:
                positions.append(indices)
                runs.append(rotations)

    for index, instruction in enumerate(program.instructions):
        ordinary = _ordinary(instruction)
        if ordinary and instruction.name == "cz":
            close(instruction.wires)
            continue
        if ordinary and instruction.name in {"rx", "rz"}:
            angle = _scalar_angle(instruction.params.get("theta"))
            if angle is None or not isfinite(angle):
                close(instruction.wires)
                continue
            wire = instruction.wires[0]
            if wire not in pending:
                pending[wire] = [], []
            indices, rotations = pending[wire]
            indices.append(index)
            rotations.append((instruction.name == "rx", angle))
            continue
        # A measurement, control operation, channel, or unknown annotation
        # ends every run. Routing provenance carries no execution semantics.
        close(tuple(pending))
    close(tuple(pending))
    output: list[Instruction | None] = list(program.instructions)
    changed = False
    for indices, recipe in zip(positions, _compact_runs(runs), strict=True):
        if recipe is None:
            continue
        wires = program.instructions[indices[0]].wires
        for index, (about_x, angle) in zip(indices[: len(recipe)], recipe, strict=True):
            output[index] = Instruction(
                "rx" if about_x else "rz", wires, params={"theta": angle}
            )
        for index in indices[len(recipe) :]:
            output[index] = None
        changed = True
    if changed:
        program = replace(
            program, instructions=tuple(item for item in output if item is not None)
        )
    return _cancel_target_commutations(program)


def _cancel_target_commutations(program: CircuitIR) -> CircuitIR:
    cancel = _cancel_commutations
    if cancel is None:
        return program
    output: list[Instruction | None] = list(program.instructions)
    start = 0
    segment: list[_NumericGate] = []
    changed = False

    def flush() -> None:
        nonlocal changed
        if len(segment) > 1:
            replacements = cancel(program.n_wires, segment)
            for offset, ((opcode, _, params), angle) in enumerate(
                zip(segment, replacements, strict=True)
            ):
                position = start + offset
                if angle is None:
                    output[position] = None
                    changed = True
                elif opcode != "cz" and angle != params[0]:
                    instruction = program.instructions[position]
                    output[position] = replace(instruction, params={"theta": angle})
                    changed = True
        segment.clear()

    for index, instruction in enumerate(program.instructions):
        if _ordinary(instruction):
            if instruction.name == "cz":
                segment.append(("cz", instruction.wires, ()))
                continue
            if instruction.name in {"rx", "rz"}:
                angle = _scalar_angle(instruction.params.get("theta"))
                if angle is not None and isfinite(angle):
                    segment.append((instruction.name, instruction.wires, (angle,)))
                    continue
        flush()
        start = index + 1
    flush()
    if changed:
        return replace(
            program, instructions=tuple(item for item in output if item is not None)
        )
    return program
