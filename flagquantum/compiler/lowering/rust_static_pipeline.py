"""Adapt the Rust static RX/RZ/CZ pipeline to the verified target contracts."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from importlib import import_module
from math import isfinite
from typing import TYPE_CHECKING, Any

from flagquantum.core.ir.circuit import CircuitIR, Instruction

from ...core.target_capabilities import TargetCapabilitySnapshot
from ..optimization.one_qubit_optimization import _scalar_angle
from ..optimization.one_qubit_synthesis import _as_complex_matrix
from ..topology._pipeline_selection import _rust_pipeline_setting
from ..topology.coupling import CouplingMap
from ..topology.routing_cost import _source_routing_counts, _topology_cost_model
from ..topology.routing_emission import (
    _remap_instruction,
    _routing_metadata,
    _swap_instruction,
)
from ..topology.topology_legalization import (
    TopologyLegalizationError,
    TopologyLegalizationResult,
)
from ..topology.topology_legalization import (
    _legalization_identity_from_hashes as _routing_identity,
)
from .native_gate_legalization import (
    GateDecompositionRecord,
    NativeGateLegalizationError,
    NativeGateLegalizationResult,
    _native_descriptors,
    _supports,
)
from .native_gate_legalization import _identity as _native_identity
from .schedule_legalization import (
    CircuitSchedule,
    ScheduledInstruction,
    ScheduleLegalizationError,
    _schedule_identity,
)

if TYPE_CHECKING:
    from ..topology.directed_topology import DirectedCouplingMap

_PARAMETERS = {
    "rx": ("theta",),
    "ry": ("theta",),
    "rz": ("theta",),
    "u3": ("theta", "phi", "lbd"),
    "h": (),
    "x": (),
    "cx": (),
    "cz": (),
    "swap": (),
}
_NATIVE = ("rx", "rz", "cz")
_STRATEGY = "rust_static"


def try_rust_static_pipeline(
    source: CircuitIR,
    *,
    snapshot: TargetCapabilitySnapshot,
    evaluated_at: datetime | None,
    coupling: CouplingMap | DirectedCouplingMap | None,
    routing_strategy: str,
    initial_layout: tuple[int, ...] | None,
    max_added_operations: int,
    max_routing_added_operations: int,
    max_schedule_depth: int | None,
    pipeline: str | None = None,
    project_source_blocks: bool = True,
) -> (
    tuple[TopologyLegalizationResult, NativeGateLegalizationResult, CircuitSchedule]
    | None
):
    """Run the installed static pipeline on its supported, fully bound input."""
    if pipeline is None:
        pipeline = _rust_pipeline_setting("FQ_RUST_STATIC_PIPELINE")
    if (
        pipeline not in {"1", "sabre"}
        or not isinstance(coupling, CouplingMap)
        or coupling.n_qubits != source.n_wires
        or routing_strategy != "auto"
        or initial_layout is not None
        or source.observables
    ):
        return None
    operands: list[tuple[str, tuple[int, ...], tuple[float | None, ...]]] = []
    unitaries = []
    for index, instruction in enumerate(source.instructions):
        if instruction.metadata:
            return None
        if instruction.matrix is not None:
            if (
                pipeline != "sabre"
                or instruction.name != "unitary"
                or len(instruction.wires) != 2
                or instruction.params
            ):
                return None
            matrix = _as_complex_matrix(instruction.matrix, 4, what="unitary")
            unitaries.append((index, matrix))
            operands.append(("unitary", instruction.wires, ()))
            continue
        names = _PARAMETERS.get(instruction.name)
        if names is None:
            return None
        values = tuple(_scalar_angle(instruction.params.get(name)) for name in names)
        if any(value is None or not isfinite(value) for value in values):
            return None
        operands.append((instruction.name, instruction.wires, values))

    native_opcodes = _static_native_opcodes(snapshot, evaluated_at)
    if native_opcodes is None:
        return None
    if (
        type(max_routing_added_operations) is not int
        or max_routing_added_operations < 0
    ):
        raise ValueError("max_routing_added_operations must be a non-negative integer")
    if type(max_added_operations) is not int or max_added_operations < 0:
        raise ValueError("max_added_operations must be a non-negative integer")
    if max_schedule_depth is not None and (
        type(max_schedule_depth) is not int or max_schedule_depth < 0
    ):
        raise ScheduleLegalizationError("max_depth must be a non-negative integer")
    rust = import_module("flagquantum.compiler._rust")
    try:
        records, pre_restore, layers = rust.compile_static_rx_rz_cz(
            source.n_wires,
            coupling.edges,
            operands,
            max_routing_added_operations,
            use_sabre=pipeline == "sabre",
            unitaries=unitaries or None,
            project_source_blocks=project_source_blocks,
        )
    except ValueError as error:
        raise TopologyLegalizationError(str(error)) from error

    return _adapt_result(
        source,
        snapshot,
        coupling,
        records,
        tuple(pre_restore),
        layers,
        native_opcodes,
        max_added_operations,
        max_schedule_depth,
        compact_lineage=pipeline == "sabre",
        project_source_blocks=project_source_blocks,
    )


def _static_native_opcodes(
    snapshot: TargetCapabilitySnapshot, evaluated_at: datetime | None
) -> tuple[str, ...] | None:
    descriptors = _native_descriptors(snapshot, evaluated_at=evaluated_at)
    if not all(
        _supports(descriptors, example)
        for example in (
            Instruction("rx", (0,), {"theta": 0.0}),
            Instruction("rz", (0,), {"theta": 0.0}),
            Instruction("cz", (0, 1)),
        )
    ):
        return None
    return tuple(sorted(descriptors))


def _static_routing_metadata(
    source: CircuitIR,
    coupling: CouplingMap | DirectedCouplingMap,
    pre_restore: tuple[int, ...],
    inserted_swaps: int,
) -> dict[str, Any]:
    model = _topology_cost_model(coupling, source.n_wires, "rust_static")
    # The grouped operators are routed on weak links before CZ is converted
    # to a specific supported CX direction. Count moved blocks on that graph.
    planning_model = (
        _topology_cost_model(model.weak_coupling, source.n_wires, "rust_static")
        if model.is_ordered
        else model
    )
    topology_count, routed_count, skipped = _source_routing_counts(
        source, planning_model
    )
    cache = model.path_cache_info()
    return _routing_metadata(
        ir=source,
        topology=model,
        strategy=_STRATEGY,
        topology_gate_count=topology_count,
        routed_gate_count=routed_count,
        inserted_swap_count=inserted_swaps,
        direction_swap_count=0,
        skipped_channel_count=skipped,
        expected_link_faults=None,
        initial_layout=tuple(range(source.n_wires)),
        pre_restore_layout=pre_restore,
        path_cache_before=cache,
        path_cache_after=cache,
    )


def _adapt_result(
    source: CircuitIR,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap,
    records: list[tuple[int, int, list[int], list[tuple[int, int, int, float]]]],
    pre_restore: tuple[int, ...],
    layers: list[tuple[int, list[int]]],
    native_opcodes: tuple[str, ...],
    max_added_operations: int,
    max_schedule_depth: int | None,
    *,
    compact_lineage: bool,
    project_source_blocks: bool,
) -> tuple[TopologyLegalizationResult, NativeGateLegalizationResult, CircuitSchedule]:
    mapped = []
    native = []
    decompositions = []
    inserted_swaps = 0
    for index, (anchor, phase, wires, leaves) in enumerate(records):
        original = source.instructions[anchor]
        if phase:
            left, right = wires
            original = _swap_instruction(
                left,
                right,
                original,
                strategy=_STRATEGY,
                phase="final_restore" if phase == 2 else "forward",
                source_instruction_index=anchor,
            )
            inserted_swaps += 1
        else:
            original = _remap_instruction(
                original,
                tuple(wires),
                strategy=_STRATEGY,
                source_instruction_index=anchor,
            )
        mapped.append(original)
        if len(leaves) == 1 and original.name == _NATIVE[leaves[0][0]]:
            native.append(original)
        else:
            opcodes = tuple(_NATIVE[opcode] for opcode, _, _, _ in leaves)
            decompositions.append(
                GateDecompositionRecord(index, original.name, opcodes)
            )
            # Decomposition records link each synthesized leaf to its routed
            # parent, which owns the layout and source instruction metadata.
            metadata = {} if compact_lineage else original.metadata
            for opcode, left, right, angle in leaves:
                native.append(
                    Instruction(
                        _NATIVE[opcode],
                        (left, right) if opcode == 2 else (left,),
                        {} if opcode == 2 else {"theta": angle},
                        metadata=metadata,
                    )
                )
        if len(native) - index - 1 > max_added_operations:
            raise NativeGateLegalizationError(
                "native-gate decomposition exceeds max_added_operations"
            )
    identity = tuple(range(source.n_wires))
    routing = _static_routing_metadata(source, coupling, pre_restore, inserted_swaps)
    if (
        compact_lineage
        and project_source_blocks
        and all(op.matrix is None for op in source.instructions)
    ):
        routing["static_block_projection"] = True
    routed = replace(
        source,
        instructions=tuple(mapped),
        metadata=dict(source.metadata) | {"routing": routing},
    )
    source_hash = source.content_hash
    before_hash = routed.content_hash
    topology = TopologyLegalizationResult(
        source_program=source,
        program=routed,
        source_content_hash=source_hash,
        target_snapshot_id=snapshot.snapshot_id,
        topology_identity=coupling.topology_identity,
        strategy=_STRATEGY,
        source_instruction_count=len(source.instructions),
        routed_instruction_count=len(mapped),
        inserted_swap_count=inserted_swaps,
        final_logical_to_physical=identity,
        initial_logical_to_physical=identity,
        legalization_identity=_routing_identity(
            source_hash, before_hash, snapshot, coupling.topology_identity, _STRATEGY
        ),
        logical_qubit_count=source.n_wires,
        physical_slot_count=coupling.n_qubits,
    )
    output = replace(routed, instructions=tuple(native)) if decompositions else routed
    after_hash = output.content_hash if output is not routed else before_hash
    records_tuple = tuple(decompositions)
    legalization = NativeGateLegalizationResult(
        source_program=routed,
        program=output,
        source_content_hash=before_hash,
        target_snapshot_id=snapshot.snapshot_id,
        native_opcodes=native_opcodes,
        decompositions=records_tuple,
        legalization_identity=_native_identity(
            before_hash, after_hash, snapshot, native_opcodes, records_tuple
        ),
    )
    schedule = _adapt_schedule(
        output, after_hash, snapshot.snapshot_id, layers, max_schedule_depth
    )
    return topology, legalization, schedule


def _adapt_schedule(
    program: CircuitIR,
    program_hash: str,
    snapshot_id: str,
    rows: list[tuple[int, list[int]]],
    max_depth: int | None,
) -> CircuitSchedule:
    records = tuple(
        ScheduledInstruction(index, layer, tuple(parents), ("wire",) if parents else ())
        for index, (layer, parents) in enumerate(rows)
    )
    depth = 1 + max((record.layer for record in records), default=-1)
    if max_depth is not None and depth > max_depth:
        raise ScheduleLegalizationError(
            f"logical schedule depth {depth} exceeds maximum {max_depth}"
        )
    layers: list[list[int]] = [[] for _ in range(depth)]
    for record in records:
        layers[record.layer].append(record.instruction_index)
    return CircuitSchedule(
        program=program,
        target_snapshot_id=snapshot_id,
        instructions=records,
        layers=tuple(map(tuple, layers)),
        depth=depth,
        maximum_parallel_width=max(map(len, layers), default=0),
        dynamic_dependency_count=0,
        schedule_identity=_schedule_identity(program_hash, snapshot_id, records),
    )
