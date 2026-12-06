"""Deterministic topology legalization and routing evidence for CircuitIR."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir

from ...core.target_capabilities import TargetCapabilitySnapshot
from ...errors import CompilationError
from . import routing as topology_routing
from .directed_topology import DirectedCouplingMap, route_to_directed_topology
from .routing import CouplingMap, route_to_topology
from .routing_cost import _topology_cost_model


class TopologyLegalizationError(CompilationError):
    """A circuit cannot be legalized for the supplied coupling topology."""


@dataclass(frozen=True)
class TopologyLegalizationResult:
    """Routed CircuitIR and immutable evidence bound to one target snapshot."""

    source_program: CircuitIR = field(repr=False)
    program: CircuitIR
    source_content_hash: str
    target_snapshot_id: str
    topology_identity: str
    strategy: str
    source_instruction_count: int
    routed_instruction_count: int
    inserted_swap_count: int
    final_logical_to_physical: tuple[int, ...]
    legalization_identity: str
    initial_logical_to_physical: tuple[int, ...] = ()
    direction_semantics: str = "undirected"
    logical_qubit_count: int | None = None
    physical_slot_count: int | None = None
    initial_physical_to_logical: tuple[int | None, ...] = ()
    pre_restore_physical_to_logical: tuple[int | None, ...] = ()
    final_physical_to_logical: tuple[int | None, ...] = ()
    logical_result_physical_slots: tuple[int, ...] = ()
    allocation_identity: str | None = None

    def __post_init__(self) -> None:
        if self.source_program.content_hash != self.source_content_hash:
            raise ValueError(
                "topology source program does not match source_content_hash"
            )


def _topology_identity(coupling: CouplingMap | DirectedCouplingMap) -> str:
    if isinstance(coupling, DirectedCouplingMap):
        return coupling.topology_identity
    payload = {
        "n_wires": coupling.n_qubits,
        "edges": coupling.edges,
        "direction_semantics": "undirected",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _legalization_identity(
    source: CircuitIR,
    routed: CircuitIR,
    snapshot: TargetCapabilitySnapshot,
    topology_identity: str,
    strategy: str,
) -> str:
    payload = {
        "source_content_hash": source.content_hash,
        "routed_content_hash": routed.content_hash,
        "target_snapshot_id": snapshot.snapshot_id,
        "topology_identity": topology_identity,
        "strategy": strategy,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def legalize_circuit_topology(
    program: object,
    *,
    coupling_map: CouplingMap | DirectedCouplingMap,
    snapshot: TargetCapabilitySnapshot,
    strategy: str = "auto",
    max_added_operations: int = 256,
    initial_layout: tuple[int, ...] | None = None,
) -> TopologyLegalizationResult:
    """Route two-qubit instructions and prove the resulting edge legality.

    The proof is total over qubit count: two-qubit instructions are checked onto
    edges here, and a multi-qubit instruction is only carried through the router
    when the device already carries the couplings its operands interact over.
    """

    source = ensure_circuit_ir(program)
    if not isinstance(coupling_map, (CouplingMap, DirectedCouplingMap)):
        raise TypeError("coupling_map must be a Compiler coupling map")
    if not isinstance(snapshot, TargetCapabilitySnapshot):
        raise TypeError("snapshot must be a Core TargetCapabilitySnapshot")
    if not isinstance(max_added_operations, int) or isinstance(
        max_added_operations, bool
    ):
        raise TypeError("max_added_operations must be an integer")
    if max_added_operations < 0:
        raise ValueError("max_added_operations must be non-negative")
    if coupling_map.n_qubits < source.n_wires:
        raise TopologyLegalizationError(
            "coupling map has fewer qubits than the CircuitIR"
        )
    if isinstance(coupling_map, DirectedCouplingMap):
        if strategy not in {"auto", "persistent_layout"}:
            raise TopologyLegalizationError(
                "directed topology supports only 'auto' or 'persistent_layout'"
            )
        try:
            routed = route_to_directed_topology(
                source,
                coupling_map,
                initial_layout=initial_layout,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise TopologyLegalizationError(str(error)) from error
        selected_strategy = "persistent_layout"
        deterministic_coupling: CouplingMap | DirectedCouplingMap = coupling_map
    else:
        if initial_layout is not None:
            raise TopologyLegalizationError(
                "initial_layout requires a DirectedCouplingMap"
            )
        deterministic_coupling = CouplingMap(coupling_map.n_qubits, coupling_map.edges)
        try:
            selected_plan = None
            if strategy == "auto":
                selection, selected_plan = topology_routing._select_routing_strategy(
                    source,
                    _topology_cost_model(
                        deterministic_coupling,
                        source.n_wires,
                        "select_routing_strategy",
                    ),
                )
                selected_strategy = selection.selected_strategy
                # A release-valve search can record path-cache accesses that a
                # cold emission must reproduce. Retain replanning in that case.
                if any(
                    selection.candidates[selected_strategy].path_cache_delta.values()
                ):
                    selected_plan = None
                # Selection warms path caches. Emission retains its independent,
                # cold topology so serialized evidence and identities stay stable.
                deterministic_coupling = CouplingMap(
                    coupling_map.n_qubits, coupling_map.edges
                )
            elif strategy in {
                "restore_after_each_gate",
                "persistent_layout",
                "sabre",
                "sabre_layout",
            }:
                selected_strategy = strategy
            else:
                raise ValueError(
                    "strategy must be 'auto', 'restore_after_each_gate', "
                    "'persistent_layout', 'sabre', or 'sabre_layout'"
                )
            if (
                selected_plan is not None
                and route_to_topology is topology_routing.route_to_topology
            ):
                topology = _topology_cost_model(
                    deterministic_coupling, source.n_wires, "route_to_topology"
                )
                routed = topology_routing._route_sabre(
                    source,
                    topology,
                    strategy=selected_strategy,
                    path_cache_before=topology.path_cache_info(),
                    plan=selected_plan,
                )
            else:
                routed = route_to_topology(
                    source, deterministic_coupling, strategy=selected_strategy
                )
        except (RuntimeError, ValueError) as error:
            raise TopologyLegalizationError(str(error)) from error

    added_operations = len(routed.instructions) - len(source.instructions)
    if added_operations > max_added_operations:
        raise TopologyLegalizationError("topology routing exceeds max_added_operations")
    illegal = tuple(
        (index, item.name, item.wires)
        for index, item in enumerate(routed.instructions)
        if len(item.wires) == 2
        and not (
            deterministic_coupling.has_weak_edge(*item.wires)
            if isinstance(deterministic_coupling, DirectedCouplingMap)
            else deterministic_coupling.has_edge(*item.wires)
        )
    )
    if illegal:
        raise TopologyLegalizationError(
            f"routed CircuitIR retains nonlocal two-qubit instructions: {illegal}"
        )

    routing = routed.metadata.get("routing")
    if not isinstance(routing, dict):
        raise TopologyLegalizationError("router did not emit routing evidence")
    final_layout = tuple(routing.get("final_logical_to_physical", ()))
    identity_layout = tuple(range(source.n_wires))
    allocated = (
        isinstance(deterministic_coupling, DirectedCouplingMap)
        and routed.n_wires > source.n_wires
    )
    result_slots = tuple(routing.get("logical_result_physical_slots", ()))
    expected_final = result_slots if allocated else identity_layout
    if final_layout != expected_final or routing.get("mapping_restored") is not True:
        raise TopologyLegalizationError(
            "topology routing did not restore the logical output layout"
        )
    inserted_swap_count = routing.get("inserted_swap_count")
    if not isinstance(inserted_swap_count, int) or inserted_swap_count < 0:
        raise TopologyLegalizationError("router emitted an invalid SWAP count")
    initial = tuple(routing.get("initial_logical_to_physical", ()))
    if len(initial) != source.n_wires or len(set(initial)) != source.n_wires:
        raise TopologyLegalizationError("router emitted an invalid initial layout")
    if allocated:
        if (
            any(slot < 0 or slot >= coupling_map.n_qubits for slot in initial)
            or result_slots != initial
            or routing.get("workspace_cleaned") is not True
        ):
            raise TopologyLegalizationError(
                "router emitted invalid physical allocation evidence"
            )
        expected_occupancy: list[int | None] = [None] * coupling_map.n_qubits
        for logical, physical in enumerate(initial):
            expected_occupancy[physical] = logical
        initial_occupancy = tuple(routing.get("initial_physical_to_logical", ()))
        final_occupancy = tuple(routing.get("final_physical_to_logical", ()))
        pre_restore_occupancy = tuple(
            routing.get("pre_restore_physical_to_logical", ())
        )
        allocation_identity = routing.get("allocation_identity")
        if (
            initial_occupancy != tuple(expected_occupancy)
            or final_occupancy != initial_occupancy
            or len(pre_restore_occupancy) != coupling_map.n_qubits
            or type(allocation_identity) is not str
            or len(allocation_identity) != 64
        ):
            raise TopologyLegalizationError(
                "router emitted inconsistent physical occupancy evidence"
            )
    else:
        if set(initial) != set(identity_layout):
            raise TopologyLegalizationError("router emitted an invalid initial layout")
        initial_occupancy = ()
        pre_restore_occupancy = ()
        final_occupancy = ()
        result_slots = ()
        allocation_identity = None
    direction_semantics = str(routing.get("direction_semantics", ""))
    expected_direction = (
        "directed_cx"
        if isinstance(deterministic_coupling, DirectedCouplingMap)
        else "logical_wire_order_preserved"
    )
    if direction_semantics != expected_direction:
        raise TopologyLegalizationError("router emitted invalid direction semantics")

    topology_identity = _topology_identity(deterministic_coupling)
    return TopologyLegalizationResult(
        source_program=source,
        program=routed,
        source_content_hash=source.content_hash,
        target_snapshot_id=snapshot.snapshot_id,
        topology_identity=topology_identity,
        strategy=selected_strategy,
        source_instruction_count=len(source.instructions),
        routed_instruction_count=len(routed.instructions),
        inserted_swap_count=inserted_swap_count,
        final_logical_to_physical=final_layout,
        legalization_identity=_legalization_identity(
            source,
            routed,
            snapshot,
            topology_identity,
            selected_strategy,
        ),
        initial_logical_to_physical=initial,
        direction_semantics=(
            "directed_cx"
            if isinstance(deterministic_coupling, DirectedCouplingMap)
            else "undirected"
        ),
        logical_qubit_count=source.n_wires,
        physical_slot_count=coupling_map.n_qubits,
        initial_physical_to_logical=initial_occupancy,
        pre_restore_physical_to_logical=pre_restore_occupancy,
        final_physical_to_logical=final_occupancy,
        logical_result_physical_slots=result_slots,
        allocation_identity=allocation_identity,
    )


__all__ = [
    "TopologyLegalizationError",
    "TopologyLegalizationResult",
    "legalize_circuit_topology",
]
