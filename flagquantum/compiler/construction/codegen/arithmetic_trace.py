"""Instruction and workspace evidence for generated arithmetic candidates."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from flagquantum.compiler.construction.composition import inverted_instruction
from flagquantum.compiler.construction.verification.profile import _fail
from flagquantum.compiler.frontends.structured.model import ValueId
from flagquantum.core.ir.circuit import Instruction

if TYPE_CHECKING:
    from flagquantum.compiler.construction.codegen.arithmetic import ArithmeticCandidate


InstructionRole = Literal[
    "compute", "uncompute", "xor_write", "copy", "phase", "phase_inverse"
]


@dataclass(frozen=True)
class ScheduleEvent:
    action: Literal["compute", "uncompute"]
    value: ValueId
    allocation: tuple[int, ...]
    scratch: tuple[int, ...]
    live_workspace: int
    operation_count: int
    instruction_start: int = 0
    instruction_stop: int = 0


@dataclass(frozen=True)
class InstructionSpan:
    """A non-overlapping half-open instruction range and its lowering role."""

    start: int
    stop: int
    role: InstructionRole
    value: ValueId | None


@dataclass(frozen=True)
class OwnershipTransition:
    """Acquire or release physical workspace at an instruction boundary."""

    instruction_index: int
    event_index: int
    action: Literal["allocate", "release"]
    resource: Literal["value", "scratch"]
    value: ValueId
    qubits: tuple[int, ...]


@dataclass(frozen=True)
class AllocationReplay:
    """Validated final ownership and peak live workspace for one candidate."""

    peak_workspace: int
    live_allocations: Mapping[ValueId, tuple[int, ...]]
    live_scratch: tuple[int, ...]


def _ownership_transitions(
    events: Sequence[ScheduleEvent], *, persistent_scratch: bool = False
) -> tuple[OwnershipTransition, ...]:
    transitions: list[OwnershipTransition] = []
    held_terminal_scratch: tuple[ValueId, tuple[int, ...]] | None = None
    for index, event in enumerate(events):
        if persistent_scratch:
            acquiring = event.action == "compute"
            transitions.append(
                OwnershipTransition(
                    event.instruction_start if acquiring else event.instruction_stop,
                    index,
                    "allocate" if acquiring else "release",
                    "scratch",
                    event.value,
                    event.scratch,
                )
            )
            continue
        terminal_pair = (
            event.action == "compute"
            and not event.allocation
            and index + 1 < len(events)
            and events[index + 1].value == event.value
            and events[index + 1].action == "uncompute"
            and events[index + 1].scratch == event.scratch
        )
        scratch_is_held = held_terminal_scratch == (event.value, event.scratch)
        if event.action == "compute" and event.allocation:
            transitions.append(
                OwnershipTransition(
                    event.instruction_start,
                    index,
                    "allocate",
                    "value",
                    event.value,
                    event.allocation,
                )
            )
        if event.scratch and not scratch_is_held:
            transitions.append(
                OwnershipTransition(
                    event.instruction_start,
                    index,
                    "allocate",
                    "scratch",
                    event.value,
                    event.scratch,
                )
            )
        if terminal_pair:
            held_terminal_scratch = (event.value, event.scratch)
        elif event.scratch:
            transitions.append(
                OwnershipTransition(
                    event.instruction_stop,
                    index,
                    "release",
                    "scratch",
                    event.value,
                    event.scratch,
                )
            )
            held_terminal_scratch = None
        if event.action == "uncompute" and event.allocation:
            transitions.append(
                OwnershipTransition(
                    event.instruction_stop,
                    index,
                    "release",
                    "value",
                    event.value,
                    event.allocation,
                )
            )
    return tuple(transitions)


def replay_allocation_trace(candidate: ArithmeticCandidate) -> AllocationReplay:
    """Validate instruction coverage and replay workspace ownership transitions.

    Instruction spans are disjoint, ordered, and cover the circuit exactly.
    Event spans may overlap classification spans because they separately identify
    the operation associated with each allocation lifecycle transition.
    """
    cursor = 0
    for span in candidate.instruction_spans:
        if span.start != cursor or span.stop < span.start:
            raise ValueError("instruction spans must be ordered and non-overlapping")
        cursor = span.stop
    if cursor != len(candidate.circuit.instructions):
        raise ValueError("instruction spans must cover the generated arithmetic block")
    previous_stop = 0
    for event in candidate.events:
        if not 0 <= event.instruction_start <= event.instruction_stop <= cursor:
            raise ValueError("schedule event instruction span is out of bounds")
        if event.instruction_stop - event.instruction_start != event.operation_count:
            raise ValueError("schedule event span disagrees with operation count")
        if event.instruction_start < previous_stop:
            raise ValueError(
                "schedule event instruction spans must be ordered and non-overlapping"
            )
        previous_stop = event.instruction_stop

    expected = _ownership_transitions(
        candidate.events, persistent_scratch=candidate.implementation == "boolean"
    )
    if candidate.ownership_transitions != expected:
        raise ValueError("ownership transitions do not match schedule events")
    active: dict[ValueId, tuple[int, ...]] = {}
    scratch: set[int] = set()
    owners: dict[int, tuple[str, ValueId]] = {}
    peak = 0
    transitions_by_event: dict[int, list[OwnershipTransition]] = {}
    for transition in candidate.ownership_transitions:
        transitions_by_event.setdefault(transition.event_index, []).append(transition)
    for index, event in enumerate(candidate.events):
        transitions = transitions_by_event.get(index, ())
        for transition in transitions:
            if transition.action != "allocate":
                continue
            if transition.resource == "value":
                if event.action != "compute" or transition.value in active:
                    raise ValueError("allocation overlaps a live value binding")
            elif transition.value not in active and event.allocation:
                raise ValueError("scratch allocation has no owning value")
            for wire in transition.qubits:
                if wire in owners:
                    raise ValueError("workspace wire has overlapping live allocations")
                owners[wire] = (transition.resource, transition.value)
            if transition.resource == "value":
                active[transition.value] = transition.qubits
            else:
                scratch.update(transition.qubits)
        if event.action == "uncompute" and event.allocation:
            if active.get(event.value) != event.allocation:
                raise ValueError("uncompute uses a stale physical allocation")
        if len(owners) != event.live_workspace:
            raise ValueError("event live workspace disagrees with replayed ownership")
        peak = max(peak, len(owners))
        for transition in transitions:
            if transition.action != "release":
                continue
            for wire in transition.qubits:
                if owners.get(wire) != (transition.resource, transition.value):
                    raise ValueError("release does not match a live allocation")
                del owners[wire]
            if transition.resource == "scratch":
                scratch.difference_update(transition.qubits)
            elif active.pop(transition.value, None) != transition.qubits:
                raise ValueError("release does not match the active value binding")
    if active or scratch or owners:
        raise ValueError("arithmetic workspace is not clean after replay")
    if peak != candidate.peak_workspace:
        raise ValueError("replayed peak workspace disagrees with candidate metric")
    return AllocationReplay(peak, active.copy(), tuple(sorted(scratch)))


def _self_adjoint_gates(gates: Sequence[Instruction]) -> bool:
    return all(
        gate.name in {"x", "cx", "ccx"}
        and gate.matrix is None
        and not gate.params
        and not gate.metadata
        for gate in gates
    )


def adjoint_value_candidate(candidate: ArithmeticCandidate) -> ArithmeticCandidate:
    """Reverse the selected clean value circuit and its actual allocation events."""
    computes = Counter(e.value for e in candidate.events if e.action == "compute")
    cleans = Counter(e.value for e in candidate.events if e.action == "uncompute")
    gates = candidate.circuit.instructions
    borrowed_sum = any(
        rule == "terminal_borrowed_fourier_sum"
        for _, rule in candidate.implementation_rules
    )
    fourier_gates = borrowed_sum and all(
        gate.matrix is None
        and not gate.metadata
        and (
            (gate.name in {"h", "cx", "swap"} and not gate.params)
            or (
                gate.name == "cphase"
                and set(gate.params) == {"theta"}
                and isinstance(gate.params["theta"], float)
                and math.isfinite(gate.params["theta"])
            )
        )
        for gate in gates
    )
    if not (_self_adjoint_gates(gates) or fourier_gates) or computes != cleans:
        _fail("register.adjoint", "cleanup requires a clean exact value candidate")
    events = tuple(
        replace(
            event,
            action="uncompute" if event.action == "compute" else "compute",
            instruction_start=len(candidate.circuit.instructions)
            - event.instruction_stop,
            instruction_stop=len(candidate.circuit.instructions)
            - event.instruction_start,
        )
        for event in reversed(candidate.events)
    )
    instruction_spans = tuple(
        replace(
            span,
            start=len(candidate.circuit.instructions) - span.stop,
            stop=len(candidate.circuit.instructions) - span.start,
            role=(
                "uncompute"
                if span.role == "compute"
                else "compute" if span.role == "uncompute" else span.role
            ),
        )
        for span in reversed(candidate.instruction_spans)
    )
    return replace(
        candidate,
        circuit=replace(
            candidate.circuit,
            instructions=(
                tuple(inverted_instruction(gate) for gate in reversed(gates))
                if fourier_gates
                else tuple(reversed(gates))
            ),
        ),
        events=events,
        instruction_spans=instruction_spans,
        ownership_transitions=_ownership_transitions(
            events, persistent_scratch=candidate.implementation == "boolean"
        ),
        recomputations=(
            0
            if candidate.implementation == "boolean"
            else sum(count - 1 for count in cleans.values())
        ),
        conservative=(
            adjoint_value_candidate(candidate.conservative)
            if candidate.conservative is not None
            else None
        ),
        baseline=(
            adjoint_value_candidate(candidate.baseline)
            if candidate.baseline is not None
            else None
        ),
    )
