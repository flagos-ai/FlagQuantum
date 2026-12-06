"""Private directed-CX topology and explicit placement routing."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from flagquantum.core.ir.circuit import CircuitIR, Instruction, ensure_circuit_ir

from ..lowering.operand_semantics import _require_multi_qubit_device_local


@dataclass(frozen=True)
class DirectedCouplingMap:
    """Canonical directed physical connectivity for CX instructions."""

    n_qubits: int
    edges: tuple[tuple[int, int], ...]

    def __init__(self, n_qubits: int, edges: Iterable[tuple[int, int]]) -> None:
        if type(n_qubits) is not int:
            raise ValueError("Directed coupling qubit count must be an integer.")
        normalized_count = n_qubits
        if normalized_count <= 0:
            raise ValueError("Directed coupling map requires a positive qubit count.")
        edge_tuple = tuple(edges)
        if any(
            type(left) is not int or type(right) is not int
            for left, right in edge_tuple
        ):
            raise ValueError("Directed coupling edge endpoints must be integers.")
        normalized = tuple(sorted(edge_tuple))
        if len(normalized) != len(set(normalized)):
            raise ValueError("Directed coupling edges must be unique.")
        for left, right in normalized:
            if left == right:
                raise ValueError("Directed coupling map cannot contain self edges.")
            if min(left, right) < 0 or max(left, right) >= normalized_count:
                raise ValueError("Directed coupling edge is outside the device.")
        object.__setattr__(self, "n_qubits", normalized_count)
        object.__setattr__(self, "edges", normalized)

    @property
    def topology_identity(self) -> str:
        payload = {
            "n_wires": self.n_qubits,
            "directed_edges": self.edges,
            "direction_semantics": "directed_cx",
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def has_edge(self, control: int, target: int) -> bool:
        self._validate_qubit(control)
        self._validate_qubit(target)
        return (control, target) in self.edges

    def has_weak_edge(self, left: int, right: int) -> bool:
        return self.has_edge(left, right) or self.has_edge(right, left)

    def shortest_path(self, start: int, goal: int) -> tuple[int, ...]:
        """Return the canonical weak-connectivity path between two physical qubits.

        SWAP placement travels the undirected device, so this expands from the
        lower-indexed endpoint for the same reason
        :meth:`flagquantum.compiler.routing.CouplingMap.shortest_path` does: a pair
        joined by two routes of equal length has no shortest route until one is
        chosen, and choosing by the direction the caller asked in would make the
        route a property of the call rather than of the pair.
        """

        self._validate_qubit(start)
        self._validate_qubit(goal)
        if start == goal:
            return (start,)
        first, second = (start, goal) if start < goal else (goal, start)
        adjacency: list[set[int]] = [set() for _ in range(self.n_qubits)]
        for left, right in self.edges:
            adjacency[left].add(right)
            adjacency[right].add(left)
        parents = {first: -1}
        queue: deque[int] = deque((first,))
        while queue:
            qubit = queue.popleft()
            for neighbor in sorted(adjacency[qubit]):
                if neighbor in parents:
                    continue
                parents[neighbor] = qubit
                if neighbor == second:
                    path = [second]
                    while path[-1] != first:
                        path.append(parents[path[-1]])
                    resolved = tuple(reversed(path))
                    return resolved if start < goal else tuple(reversed(resolved))
                queue.append(neighbor)
        raise ValueError(f"No coupling path between qubits {start} and {goal}.")

    def _validate_qubit(self, qubit: int) -> None:
        if type(qubit) is not int or not 0 <= qubit < self.n_qubits:
            raise ValueError(
                f"Directed coupling qubit {qubit!r} is outside "
                f"[0, {self.n_qubits - 1}]."
            )


def _validate_layout(
    ir: CircuitIR, coupling: DirectedCouplingMap, layout: object
) -> tuple[int, ...]:
    if coupling.n_qubits < ir.n_wires:
        raise ValueError(
            "Directed topology requires at least as many physical slots as "
            "CircuitIR logical qubits."
        )
    if layout is None:
        return tuple(range(ir.n_wires))
    if not isinstance(layout, tuple) or any(type(item) is not int for item in layout):
        raise TypeError("initial_layout must be a tuple of integer physical qubits")
    if coupling.n_qubits == ir.n_wires and (
        len(layout) != ir.n_wires or set(layout) != set(range(ir.n_wires))
    ):
        raise ValueError("initial_layout must be a complete physical-qubit permutation")
    if coupling.n_qubits > ir.n_wires and (
        len(layout) != ir.n_wires
        or len(set(layout)) != ir.n_wires
        or any(item < 0 or item >= coupling.n_qubits for item in layout)
    ):
        raise ValueError(
            "initial_layout must inject every logical qubit into a unique physical slot"
        )
    return layout


def _mapped_instruction(
    instruction: Instruction,
    qubits: tuple[int, ...],
    *,
    source_index: int,
) -> Instruction:
    return Instruction(
        instruction.name,
        qubits,
        params=instruction.params,
        matrix=instruction.matrix,
        metadata=dict(instruction.metadata)
        | {
            "layout_mapped": qubits != instruction.wires,
            "logical_wires": instruction.wires,
            "routing_strategy": "persistent_layout",
            "source_instruction_index": source_index,
        },
    )


def route_to_directed_topology(
    circuit_or_ir: Any,
    coupling_map: DirectedCouplingMap,
    *,
    initial_layout: tuple[int, ...] | None = None,
) -> CircuitIR:
    """Route on weak connectivity and restore the logical output layout."""

    ir = ensure_circuit_ir(circuit_or_ir)
    if not isinstance(coupling_map, DirectedCouplingMap):
        raise TypeError("coupling_map must be a DirectedCouplingMap")
    layout = _validate_layout(ir, coupling_map, initial_layout)
    if coupling_map.n_qubits > ir.n_wires:
        return _route_with_physical_workspace(ir, coupling_map, layout)
    logical_to_physical = list(layout)
    physical_to_logical = [0] * ir.n_wires
    for logical, physical in enumerate(layout):
        physical_to_logical[physical] = logical
    routed: list[Instruction] = []
    swap_count = 0
    routed_gate_count = 0

    def swap(
        left: int,
        right: int,
        source: Instruction,
        source_index: int,
        phase: str,
    ) -> None:
        nonlocal swap_count
        routed.append(
            Instruction(
                "swap",
                (left, right),
                metadata={
                    "routed_from": source.name,
                    "routing_strategy": "persistent_layout",
                    "routing_phase": phase,
                    "logical_wires": source.wires,
                    "source_instruction_index": source_index,
                },
            )
        )
        left_logical = physical_to_logical[left]
        right_logical = physical_to_logical[right]
        physical_to_logical[left], physical_to_logical[right] = (
            right_logical,
            left_logical,
        )
        logical_to_physical[left_logical] = right
        logical_to_physical[right_logical] = left
        swap_count += 1

    last_source: tuple[Instruction, int] | None = None
    for source_index, instruction in enumerate(ir.instructions):
        last_source = (instruction, source_index)
        mapped_qubits = tuple(logical_to_physical[qubit] for qubit in instruction.wires)
        if len(instruction.wires) == 2 and not instruction.metadata.get("is_channel"):
            if not coupling_map.has_weak_edge(*mapped_qubits):
                path = coupling_map.shortest_path(*mapped_qubits)
                routed_gate_count += 1
                for path_index in range(len(path) - 2):
                    swap(
                        path[path_index],
                        path[path_index + 1],
                        instruction,
                        source_index,
                        "forward",
                    )
                mapped_qubits = tuple(
                    logical_to_physical[qubit] for qubit in instruction.wires
                )
        else:
            _require_multi_qubit_device_local(
                instruction, mapped_qubits, coupling_map.has_weak_edge
            )
        routed.append(
            _mapped_instruction(
                instruction,
                mapped_qubits,
                source_index=source_index,
            )
        )

    pre_restore_layout = tuple(logical_to_physical)
    if logical_to_physical != list(range(ir.n_wires)):
        if last_source is None:
            raise ValueError("Non-identity initial layout requires a nonempty circuit.")
        source, source_index = last_source
        while True:
            misplaced_logical = next(
                (
                    item
                    for item, physical in enumerate(logical_to_physical)
                    if item != physical
                ),
                None,
            )
            if misplaced_logical is None:
                break
            path = coupling_map.shortest_path(
                logical_to_physical[misplaced_logical], misplaced_logical
            )
            edges = tuple(zip(path, path[1:], strict=False))
            for left, right in (*edges, *reversed(edges[:-1])):
                swap(left, right, source, source_index, "final_restore")

    identity_layout = tuple(range(ir.n_wires))
    if tuple(logical_to_physical) != identity_layout:
        raise RuntimeError("Directed routing failed to restore the final layout.")
    metadata = dict(ir.metadata)
    metadata["routing"] = {
        "schema": "flagquantum_directed_routing_plan_v1",
        "strategy": "persistent_layout",
        "coupling_n_wires": coupling_map.n_qubits,
        "coupling_edges": coupling_map.edges,
        "initial_logical_to_physical": layout,
        "pre_restore_logical_to_physical": pre_restore_layout,
        "final_logical_to_physical": identity_layout,
        "mapping_restored": True,
        "direction_semantics": "directed_cx",
        "topology_gate_count": sum(
            len(item.wires) == 2 and not item.metadata.get("is_channel")
            for item in ir.instructions
        ),
        "routed_gate_count": routed_gate_count,
        "inserted_swap_count": swap_count,
        "skipped_channel_count": sum(
            len(item.wires) == 2 and bool(item.metadata.get("is_channel"))
            for item in ir.instructions
        ),
    }
    return replace(ir, instructions=tuple(routed), metadata=metadata)


def _route_with_physical_workspace(
    ir: CircuitIR,
    coupling_map: DirectedCouplingMap,
    layout: tuple[int, ...],
) -> CircuitIR:
    """Route through zero-state idle slots and restore the declared placement."""

    if ir.observables:
        raise ValueError(
            "physical resource allocation does not yet support observable remapping"
        )
    if any(
        instruction.name in {"measure", "reset"}
        or instruction.metadata.get("is_dynamic")
        or instruction.metadata.get("is_channel")
        or "conditions" in instruction.metadata
        or "condition_clauses" in instruction.metadata
        for instruction in ir.instructions
    ):
        raise ValueError(
            "physical resource allocation supports only static unitary instructions"
        )
    for measurement in ir.measurements:
        output_kind = str(measurement.metadata.get("fq_output_kind", measurement.kind))
        if output_kind != "samples" or measurement.wires != tuple(range(ir.n_wires)):
            raise ValueError(
                "physical resource allocation supports only full logical-register "
                "samples"
            )

    logical_to_physical = list(layout)
    physical_to_logical: list[int | None] = [None] * coupling_map.n_qubits
    for logical, physical in enumerate(layout):
        physical_to_logical[physical] = logical
    initial_occupancy = tuple(physical_to_logical)
    routed: list[Instruction] = []
    forward_swaps: list[tuple[int, int, Instruction, int]] = []
    swap_count = 0
    routed_gate_count = 0

    def swap(
        left: int,
        right: int,
        source: Instruction,
        source_index: int,
        phase: str,
        *,
        remember: bool,
    ) -> None:
        nonlocal swap_count
        layout_before = tuple(logical_to_physical)
        occupancy_before = tuple(physical_to_logical)
        left_logical = physical_to_logical[left]
        right_logical = physical_to_logical[right]
        physical_to_logical[left], physical_to_logical[right] = (
            right_logical,
            left_logical,
        )
        if left_logical is not None:
            logical_to_physical[left_logical] = right
        if right_logical is not None:
            logical_to_physical[right_logical] = left
        routed.append(
            Instruction(
                "swap",
                (left, right),
                metadata={
                    "routed_from": source.name,
                    "routing_strategy": "persistent_layout",
                    "routing_phase": phase,
                    "logical_wires": source.wires,
                    "source_instruction_index": source_index,
                    "logical_to_physical_before": layout_before,
                    "logical_to_physical_after": tuple(logical_to_physical),
                    "physical_to_logical_before": occupancy_before,
                    "physical_to_logical_after": tuple(physical_to_logical),
                },
            )
        )
        if remember:
            forward_swaps.append((left, right, source, source_index))
        swap_count += 1

    for source_index, instruction in enumerate(ir.instructions):
        mapped_qubits = tuple(logical_to_physical[qubit] for qubit in instruction.wires)
        if len(instruction.wires) == 2 and not instruction.metadata.get("is_channel"):
            if not coupling_map.has_weak_edge(*mapped_qubits):
                path = coupling_map.shortest_path(*mapped_qubits)
                routed_gate_count += 1
                for path_index in range(len(path) - 2):
                    swap(
                        path[path_index],
                        path[path_index + 1],
                        instruction,
                        source_index,
                        "forward",
                        remember=True,
                    )
                mapped_qubits = tuple(
                    logical_to_physical[qubit] for qubit in instruction.wires
                )
        else:
            _require_multi_qubit_device_local(
                instruction, mapped_qubits, coupling_map.has_weak_edge
            )
        routed.append(
            _mapped_instruction(
                instruction,
                mapped_qubits,
                source_index=source_index,
            )
        )

    pre_restore_layout = tuple(logical_to_physical)
    pre_restore_occupancy = tuple(physical_to_logical)
    for left, right, source, source_index in reversed(forward_swaps):
        swap(
            left,
            right,
            source,
            source_index,
            "final_restore",
            remember=False,
        )

    if tuple(logical_to_physical) != layout:
        raise RuntimeError("Directed routing failed to restore the result placement.")
    if tuple(physical_to_logical) != initial_occupancy:
        raise RuntimeError("Directed routing failed to clean physical workspace.")
    measurements = tuple(
        replace(
            measurement,
            wires=layout,
            metadata=dict(measurement.metadata)
            | {
                "fq_logical_wires": tuple(range(ir.n_wires)),
                "fq_result_order": "logical_wire_order",
            },
        )
        for measurement in ir.measurements
    )
    allocation_payload = {
        "logical_wire_count": ir.n_wires,
        "physical_slot_count": coupling_map.n_qubits,
        "initial_logical_to_physical": layout,
        "initial_physical_to_logical": initial_occupancy,
        "logical_result_physical_slots": layout,
        "workspace_initial_state": "standard_zero",
        "workspace_cleanup": "inverse_routing_swaps",
    }
    allocation_identity = hashlib.sha256(
        json.dumps(allocation_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    metadata = dict(ir.metadata)
    metadata["routing"] = {
        "schema": "flagquantum_directed_routing_plan_v2",
        "strategy": "persistent_layout",
        "coupling_n_wires": coupling_map.n_qubits,
        "coupling_edges": coupling_map.edges,
        "logical_wire_count": ir.n_wires,
        "physical_slot_count": coupling_map.n_qubits,
        "initial_logical_to_physical": layout,
        "pre_restore_logical_to_physical": pre_restore_layout,
        "final_logical_to_physical": layout,
        "initial_physical_to_logical": initial_occupancy,
        "pre_restore_physical_to_logical": pre_restore_occupancy,
        "final_physical_to_logical": initial_occupancy,
        "logical_result_physical_slots": layout,
        "allocation_identity": allocation_identity,
        "mapping_restored": True,
        "workspace_cleaned": True,
        "direction_semantics": "directed_cx",
        "topology_gate_count": sum(
            len(item.wires) == 2 and not item.metadata.get("is_channel")
            for item in ir.instructions
        ),
        "routed_gate_count": routed_gate_count,
        "inserted_swap_count": swap_count,
        "skipped_channel_count": sum(
            len(item.wires) == 2 and bool(item.metadata.get("is_channel"))
            for item in ir.instructions
        ),
    }
    return replace(
        ir,
        n_wires=coupling_map.n_qubits,
        shape=(2**coupling_map.n_qubits,),
        instructions=tuple(routed),
        measurements=measurements,
        metadata=metadata,
    )


__all__ = ("DirectedCouplingMap", "route_to_directed_topology")
