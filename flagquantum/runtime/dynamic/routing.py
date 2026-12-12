"""Dynamic topology-routing implementation."""

from dataclasses import replace

from flagquantum.dynamic import DynamicCircuit

from ...compiler import CouplingMap, route_to_topology


def route_dynamic_circuit(
    circuit: DynamicCircuit,
    coupling_map: CouplingMap,
) -> DynamicCircuit:
    """Route a dynamic program and retain its restored-layout evidence."""

    if not isinstance(circuit, DynamicCircuit):
        raise TypeError("dynamic routing requires DynamicCircuit")
    routed_ir = route_to_topology(
        circuit.to_ir(),
        coupling_map,
        strategy="restore_after_each_gate",
    )
    boundaries = tuple(
        index
        for index, instruction in enumerate(circuit._instructions)
        if instruction.metadata.get("is_dynamic")
    )
    metadata = dict(routed_ir.metadata)
    routing = dict(metadata["routing"])
    routing["dynamic_boundary_count"] = len(boundaries)
    routing["dynamic_boundary_source_indices"] = boundaries
    routing.setdefault("dynamic_boundary_mapping_policy", "identity_restored_per_gate")
    routing.setdefault("conditional_routing_semantics", "unconditional_swap_sandwich")
    metadata["routing"] = routing
    routed_ir = replace(routed_ir, metadata=metadata)
    routed = DynamicCircuit(
        n_qubits=circuit.n_qubits,
        bsz=circuit.bsz,
        device=circuit.device,
        dtype=circuit.dtype,
        inputs=circuit._inputs,
        config=circuit.runtime_config,
    )
    routed._instructions.extend(routed_ir.instructions)
    routed._ir_cache = routed_ir
    return routed


__all__ = ("route_dynamic_circuit",)
