"""Experimental direct source-block compilation with in-process lineage."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cached_property
from importlib import import_module
from math import copysign, isfinite

from ...core._artifacts import ProgramArtifactV2
from ...core.ir.circuit import CircuitIR, Instruction
from ...core.target_capabilities import TargetCapabilitySnapshot
from ...errors import CompilationError
from ..formats.target_emission import TargetEmissionResult
from ..lowering.native_gate_legalization import (
    _native_descriptors,
    _supports,
    legalize_native_gates,
)
from ..lowering.operator_lowering import DEFAULT_LOWERING_REGISTRY
from ..lowering.rust_static_pipeline import (
    _PARAMETERS,
    _adapt_result,
    _adapt_schedule,
    _static_native_opcodes,
    _static_routing_metadata,
    try_rust_static_pipeline,
)
from ..lowering.target_legalization import (
    TargetLegalizationResult,
    _finalize_target_legalization,
)
from ..optimization.one_qubit_optimization import _scalar_angle
from ..optimization.one_qubit_synthesis import Matrix, _as_complex_matrix
from ..topology.coupling import CouplingMap
from ..topology.directed_topology import DirectedCouplingMap
from .artifact_compilation import (
    ArtifactCompilationError,
    _finish_target_artifact,
    _read_bound_circuit_artifact,
)
from .physical_plan import PhysicalCircuitPlan, build_physical_circuit_plan
from .target_artifact import _build_verified_target_artifact, build_target_artifact
from .target_conformance import (
    TargetConformanceResult,
    _emit_and_verify_native_openqasm3,
    _verify_replayed_native_openqasm3,
)

_COMPACT_OPCODES = ("rx", "rz", "cz", "sx", "x", "cx")


@dataclass(frozen=True)
class _DirectRoutingReceipt:
    grouped: CircuitIR
    topology: CouplingMap | DirectedCouplingMap
    snapshot: TargetCapabilitySnapshot
    evaluated_at: datetime | None
    native_opcodes: tuple[str, ...]
    native_budget: int
    routing_budget: int
    encoded: bytes
    identity: str
    compaction_revision: int = 2

    @cached_property
    def physical_plan(self) -> PhysicalCircuitPlan:
        if isinstance(self.topology, DirectedCouplingMap):
            raise ArtifactCompilationError(
                "directed compact compilation has no materialized intermediate physical plan"
            )
        records, pre_restore, layers = json.loads(self.encoded)
        topology, native, schedule = _adapt_result(
            self.grouped,
            self.snapshot,
            self.topology,
            records,
            tuple(pre_restore),
            layers,
            self.native_opcodes,
            self.native_budget,
            None,
            compact_lineage=True,
            project_source_blocks=False,
        )
        legalized = _finalize_target_legalization(
            native.program,
            backend="qasm",
            snapshot=self.snapshot,
            registry=DEFAULT_LOWERING_REGISTRY,
            evaluated_at=self.evaluated_at,
            max_schedule_depth=None,
            topology_legalization=topology,
            native_gate_legalization=native,
            rust_schedule=schedule,
        )
        return build_physical_circuit_plan(legalized, coupling_map=self.topology)


@dataclass(frozen=True)
class _StaticBlockCompilation:
    """Unserialized link from the source artifact to whole-block target output."""

    source: CircuitIR
    source_content_hash: str
    source_artifact: ProgramArtifactV2 | None
    members: tuple[tuple[int, ...], ...]
    routing: PhysicalCircuitPlan | _DirectRoutingReceipt
    output_legalization: TargetLegalizationResult
    emission: TargetEmissionResult
    conformance: TargetConformanceResult
    executable_artifact: ProgramArtifactV2
    compact_physical: bool
    identity: str

    @property
    def physical_plan(self) -> PhysicalCircuitPlan:
        if isinstance(self.routing, _DirectRoutingReceipt):
            return self.routing.physical_plan
        return self.routing

    @property
    def program(self) -> CircuitIR:
        return self.output_legalization.program


def _operands(
    source: CircuitIR,
) -> list[tuple[str, tuple[int, ...], tuple[float, ...]]]:
    if source.observables:
        raise ArtifactCompilationError(
            "static blocks require a circuit without observables"
        )
    operands = []
    for instruction in source:
        parameters = _PARAMETERS.get(instruction.name)
        if parameters is None or instruction.matrix is not None or instruction.metadata:
            raise ArtifactCompilationError(
                f"unsupported instruction for static source blocks: {instruction.name}"
            )
        angles = []
        for name in parameters:
            value = instruction.params.get(name)
            angle = value if type(value) is float else _scalar_angle(value)
            if angle is None or not isfinite(angle):
                raise ArtifactCompilationError(
                    "static blocks require finite bound angles"
                )
            angles.append(angle)
        operands.append((instruction.name, instruction.wires, tuple(angles)))
    return operands


def _identity(
    source_hash: str,
    source_artifact: ProgramArtifactV2 | None,
    members: tuple[tuple[int, ...], ...],
    routing: PhysicalCircuitPlan | _DirectRoutingReceipt,
    output_legalization: TargetLegalizationResult,
    output: ProgramArtifactV2,
    compact_physical: bool,
) -> str:
    body = {
        "source_circuit_hash": source_hash,
        "source_artifact_identity": (
            None if source_artifact is None else source_artifact.artifact_identity
        ),
        "members": members,
        "routed_plan": (
            routing.identity
            if isinstance(routing, _DirectRoutingReceipt)
            else routing.plan_identity
        ),
        "output_legalization": output_legalization.legalization_identity,
        "output": output.artifact_identity,
        "compact_physical": compact_physical,
    }
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _compile_static_block_artifact(
    source_program: CircuitIR | ProgramArtifactV2,
    *,
    snapshot: TargetCapabilitySnapshot,
    coupling_map: CouplingMap | DirectedCouplingMap,
    producer: str,
    evaluated_at: datetime | None = None,
    max_native_added_operations: int = 256,
    max_routing_added_operations: int = 256,
    compact_physical: bool = False,
    selective_source_blocks: bool = True,
) -> _StaticBlockCompilation:
    """Compile whole verified source blocks without a per-gate native baseline."""
    if isinstance(source_program, ProgramArtifactV2):
        source = _read_bound_circuit_artifact(source_program)
        source_hash = source_program.circuit_content_hash
        source_artifact = source_program
    elif isinstance(source_program, CircuitIR):
        source = source_program
        source_hash = source.content_hash
        source_artifact = None
    else:
        raise TypeError(
            "static block compilation requires a CircuitIR or circuit artifact"
        )
    rust = import_module("flagquantum.compiler._rust")
    operands = _operands(source)
    if compact_physical:
        return _compile_compact_source(
            source,
            source_hash,
            source_artifact,
            operands,
            snapshot=snapshot,
            coupling_map=coupling_map,
            producer=producer,
            evaluated_at=evaluated_at,
            native_budget=max_native_added_operations,
            routing_budget=max_routing_added_operations,
            compare=selective_source_blocks,
        )
    if isinstance(coupling_map, DirectedCouplingMap):
        raise ArtifactCompilationError(
            "directed source blocks require physical compaction"
        )
    blocks, untouched, _, _ = rust.collect_static_two_qubit_blocks(
        source.n_wires, operands, entangling_profit=selective_source_blocks
    )
    pieces = [(index, source.instructions[index], (index,)) for index in untouched]
    for left, right, positions, matrix in blocks:
        anchor = next(
            index for index in positions if len(source.instructions[index].wires) == 2
        )
        local = Instruction("unitary", (left, right), matrix=tuple(map(tuple, matrix)))
        pieces.append((anchor, local, tuple(positions)))
    pieces.sort(key=lambda item: item[0])
    members = tuple(item[2] for item in pieces)
    grouped = replace(source, instructions=tuple(item[1] for item in pieces))
    try:
        compiled = try_rust_static_pipeline(
            grouped,
            snapshot=snapshot,
            evaluated_at=evaluated_at,
            coupling=coupling_map,
            routing_strategy="auto",
            initial_layout=None,
            max_added_operations=max_native_added_operations,
            max_routing_added_operations=max_routing_added_operations,
            max_schedule_depth=None,
            pipeline="sabre",
            project_source_blocks=False,
        )
        if compiled is None:
            raise ArtifactCompilationError(
                "target does not admit static source-block compilation"
            )
        topology, native, schedule = compiled
        legalization = _finalize_target_legalization(
            native.program,
            backend="qasm",
            snapshot=snapshot,
            registry=DEFAULT_LOWERING_REGISTRY,
            evaluated_at=evaluated_at,
            max_schedule_depth=None,
            topology_legalization=topology,
            native_gate_legalization=native,
            rust_schedule=schedule,
        )
        final = legalization
        plan, emission, conformance, executable = _finish_target_artifact(
            final, coupling_map=coupling_map, profile="openqasm-3.0", producer=producer
        )
    except CompilationError as error:
        raise ArtifactCompilationError(
            f"static block target compilation failed: {error}"
        ) from error
    if not isinstance(executable, ProgramArtifactV2):
        raise ArtifactCompilationError(
            "static source blocks require a same-width output artifact"
        )
    if source.content_hash != source_hash:
        raise ArtifactCompilationError("static block source changed during compilation")
    return _StaticBlockCompilation(
        source=source,
        source_content_hash=source_hash,
        source_artifact=source_artifact,
        members=members,
        routing=plan,
        output_legalization=final,
        emission=emission,
        conformance=conformance,
        executable_artifact=executable,
        compact_physical=compact_physical,
        identity=_identity(
            source_hash,
            source_artifact,
            members,
            plan,
            final,
            executable,
            compact_physical,
        ),
    )


def _compile_compact_source(
    source: CircuitIR,
    source_hash: str,
    source_artifact: ProgramArtifactV2 | None,
    operands: list[tuple[str, tuple[int, ...], tuple[float, ...]]],
    *,
    snapshot: TargetCapabilitySnapshot,
    coupling_map: CouplingMap | DirectedCouplingMap,
    producer: str,
    evaluated_at: datetime | None,
    native_budget: int,
    routing_budget: int,
    compare: bool,
) -> _StaticBlockCompilation:
    if not isinstance(coupling_map, (CouplingMap, DirectedCouplingMap)) or (
        coupling_map.n_qubits != source.n_wires
    ):
        raise ArtifactCompilationError(
            "static source blocks require a same-width coupling map"
        )
    if (
        type(native_budget) is not int
        or native_budget < 0
        or type(routing_budget) is not int
        or routing_budget < 0
    ):
        raise ValueError("static block operation budgets must be non-negative integers")
    directed = isinstance(coupling_map, DirectedCouplingMap)
    native_opcodes = _compact_native_opcodes(snapshot, evaluated_at, coupling_map)
    if native_opcodes is None:
        raise ArtifactCompilationError(
            "target does not admit static source-block compilation"
        )
    rust = import_module("flagquantum.compiler._rust")
    try:
        groups, routed, gates, schedule = rust.compile_static_candidates(
            source.n_wires,
            coupling_map.edges,
            operands,
            routing_budget,
            native_budget,
            compare_selective=compare,
        )
        if directed:
            gates, schedule = rust.lower_static_directed_cx(
                source.n_wires, coupling_map.edges, gates
            )
            if len(gates) - len(operands) > native_budget:
                raise ValueError(
                    "directed CX pulse lowering exceeds max_added_operations"
                )
    except ValueError as error:
        raise ArtifactCompilationError(str(error)) from error
    grouped = replace(
        source,
        instructions=tuple(
            (
                source.instructions[indices[0]]
                if matrix is None
                else Instruction(
                    "unitary", tuple(wires), matrix=tuple(map(tuple, matrix))
                )
            )
            for wires, indices, matrix in groups
        ),
    )
    members = tuple(tuple(indices) for _, indices, _ in groups)
    records, pre_restore, _ = routed
    swaps = sum(phase != 0 for _, phase, _, _ in records)
    routing = _static_routing_metadata(grouped, coupling_map, tuple(pre_restore), swaps)
    output = _program_from_native_gates(
        replace(grouped, metadata=dict(grouped.metadata) | {"routing": routing}),
        gates,
    )
    final = _finalize_compacted_word(
        output, snapshot, coupling_map, evaluated_at, schedule
    )
    fresh_hash = final.native_gate_legalization.source_content_hash
    emission, conformance = _emit_and_verify_native_openqasm3(
        final,
        fresh_circuit_hash=fresh_hash,
    )
    executable = _build_verified_target_artifact(
        final, emission, conformance, producer=producer, physical_plan=None
    )
    if (
        not isinstance(executable, ProgramArtifactV2)
        or source.content_hash != source_hash
    ):
        raise ArtifactCompilationError(
            "static block source or output changed during compilation"
        )
    encoded = _encode_routing(routed)
    receipt = _DirectRoutingReceipt(
        grouped,
        coupling_map,
        snapshot,
        evaluated_at,
        native_opcodes,
        native_budget,
        routing_budget,
        encoded,
        hashlib.sha256(encoded).hexdigest(),
    )
    return _StaticBlockCompilation(
        source=source,
        source_content_hash=source_hash,
        source_artifact=source_artifact,
        members=members,
        routing=receipt,
        output_legalization=final,
        emission=emission,
        conformance=conformance,
        executable_artifact=executable,
        compact_physical=True,
        identity=_identity(
            source_hash, source_artifact, members, receipt, final, executable, True
        ),
    )


def _encode_routing(routed: tuple[object, ...]) -> bytes:
    return json.dumps(routed, separators=(",", ":"), allow_nan=False).encode()


def _compact_native_opcodes(
    snapshot: TargetCapabilitySnapshot,
    evaluated_at: datetime | None,
    coupling_map: CouplingMap | DirectedCouplingMap,
) -> tuple[str, ...] | None:
    if isinstance(coupling_map, CouplingMap):
        return _static_native_opcodes(snapshot, evaluated_at)
    descriptors = _native_descriptors(snapshot, evaluated_at=evaluated_at)
    required = (
        Instruction("rz", (0,), {"theta": 0.0}),
        Instruction("sx", (0,)),
        Instruction("x", (0,)),
        Instruction("cx", (0, 1)),
    )
    if all(_supports(descriptors, op) for op in required):
        return tuple(sorted(descriptors))
    return None


def _program_from_native_gates(
    original: CircuitIR, gates: list[tuple[int, int, int, float]]
) -> CircuitIR:
    return replace(
        original,
        instructions=tuple(
            Instruction(
                _COMPACT_OPCODES[code],
                (left, right) if code in (2, 5) else (left,),
                {"theta": angle} if code in (0, 1) else {},
            )
            for code, left, right, angle in gates
        ),
    )


def _verify_replayed_native_word(
    template: CircuitIR,
    gates: list[tuple[int, int, int, float]],
    program: CircuitIR,
) -> None:
    if len(program.instructions) != len(gates) or (
        replace(program, instructions=()).to_json()
        != replace(template, instructions=()).to_json()
    ):
        raise ArtifactCompilationError("physical rotation compaction does not replay")
    for (code, left, right, angle), instruction in zip(
        gates, program.instructions, strict=True
    ):
        wires = (left, right) if code in (2, 5) else (left,)
        if (
            instruction.name != _COMPACT_OPCODES[code]
            or instruction.wires != wires
            or instruction.matrix is not None
            or instruction.metadata
        ):
            raise ArtifactCompilationError(
                "physical rotation compaction does not replay"
            )
        if code not in (0, 1):
            matches = not instruction.params
        else:
            value = instruction.params.get("theta")
            # Match the canonical scalar, including the sign of zero.
            matches = (
                len(instruction.params) == 1
                and type(value) is float
                and value == angle
                and (value != 0.0 or copysign(1.0, value) == copysign(1.0, angle))
            )
        if not matches:
            raise ArtifactCompilationError(
                "physical rotation compaction does not replay"
            )


def _finalize_compacted_word(
    current: CircuitIR,
    snapshot: TargetCapabilitySnapshot,
    coupling_map: CouplingMap | DirectedCouplingMap,
    evaluated_at: datetime | None,
    layers: list[tuple[int, list[int]]],
) -> TargetLegalizationResult:
    entangler = "cx" if isinstance(coupling_map, DirectedCouplingMap) else "cz"
    if any(
        op.name == entangler and not coupling_map.has_edge(*op.wires) for op in current
    ):
        raise ArtifactCompilationError(
            "physical rotation compaction violated connectivity"
        )
    native = legalize_native_gates(
        current, snapshot=snapshot, evaluated_at=evaluated_at
    )
    if native.program is not current:
        raise ArtifactCompilationError(
            "physical rotation compaction must retain the target basis"
        )
    program_hash = native.source_content_hash
    return _finalize_target_legalization(
        current,
        backend="qasm",
        snapshot=snapshot,
        registry=DEFAULT_LOWERING_REGISTRY,
        evaluated_at=evaluated_at,
        max_schedule_depth=None,
        topology_legalization=None,
        native_gate_legalization=native,
        rust_schedule=_adapt_schedule(
            current, program_hash, snapshot.snapshot_id, layers, None
        ),
        fresh_circuit_hash=program_hash,
    )


def _verified_source_witnesses(
    source: CircuitIR,
    grouped: CircuitIR,
    members: tuple[tuple[int, ...], ...],
) -> tuple[
    list[tuple[str, tuple[int, ...], tuple[float, ...]]],
    list[tuple[tuple[int, ...], tuple[int, ...], Matrix | None]],
]:
    # Rust checks the instruction membership below. Compare the rest of the
    # canonical source separately to avoid serializing its full word again.
    if len(grouped.instructions) != len(members) or (
        replace(grouped, instructions=()).to_json()
        != replace(source, instructions=()).to_json()
    ):
        raise ArtifactCompilationError("static block source binding does not match")
    witnesses = []
    for instruction, indices in zip(grouped, members, strict=True):
        if instruction.matrix is None:
            if len(indices) != 1 or not 0 <= indices[0] < len(source.instructions):
                raise ArtifactCompilationError(
                    "static block singleton has invalid ancestry"
                )
            if instruction != source.instructions[indices[0]]:
                raise ArtifactCompilationError(
                    "static block singleton changed its source"
                )
            matrix = None
        else:
            if (
                instruction.name != "unitary"
                or instruction.params
                or instruction.metadata
            ):
                raise ArtifactCompilationError(
                    "static block unitary has invalid semantics"
                )
            matrix = _as_complex_matrix(
                instruction.matrix, 4, what="static source block"
            )
        witnesses.append((instruction.wires, indices, matrix))
    rust = import_module("flagquantum.compiler._rust")
    operands = _operands(source)
    try:
        rust.verify_static_two_qubit_blocks(source.n_wires, operands, witnesses)
    except ValueError as error:
        raise ArtifactCompilationError(str(error)) from error
    return operands, witnesses


def _replay_compact_source(
    source: CircuitIR,
    members: tuple[tuple[int, ...], ...],
    routing: _DirectRoutingReceipt,
    snapshot: TargetCapabilitySnapshot,
    coupling_map: CouplingMap | DirectedCouplingMap,
    evaluated_at: datetime | None,
    *,
    retained_program: CircuitIR | None = None,
) -> TargetLegalizationResult:
    grouped = routing.grouped
    if hashlib.sha256(routing.encoded).hexdigest() != routing.identity:
        raise ArtifactCompilationError(
            "static block routing receipt hash does not match"
        )
    operands, witnesses = _verified_source_witnesses(source, grouped, members)
    rust = import_module("flagquantum.compiler._rust")
    if (
        routing.snapshot.snapshot_id != snapshot.snapshot_id
        or routing.topology.topology_identity != coupling_map.topology_identity
    ):
        raise ArtifactCompilationError("static block routing target does not match")
    try:
        records, pre_restore, layers = json.loads(routing.encoded)
        routed = (
            [
                (index, phase, wires, list(map(tuple, word)))
                for index, phase, wires, word in records
            ],
            pre_restore,
            list(map(tuple, layers)),
        )
        instructions = [
            operands[indices[0]] if matrix is None else ("unitary", wires, ())
            for wires, indices, matrix in witnesses
        ]
        unitaries = [
            (index, matrix)
            for index, (_, _, matrix) in enumerate(witnesses)
            if matrix is not None
        ]
        replay_gates, replay_schedule = rust.replay_static_route(
            source.n_wires,
            coupling_map.edges,
            instructions,
            unitaries,
            routed,
            routing.routing_budget,
            routing.native_budget,
            routing.compaction_revision,
        )
        if isinstance(coupling_map, DirectedCouplingMap):
            replay_gates, replay_schedule = rust.lower_static_directed_cx(
                source.n_wires, coupling_map.edges, replay_gates
            )
            if len(replay_gates) - len(operands) > routing.native_budget:
                raise ValueError(
                    "directed CX pulse lowering exceeds max_added_operations"
                )
    except (TypeError, ValueError, OverflowError) as error:
        raise ArtifactCompilationError(
            "static block lowering evidence does not replay"
        ) from error
    metadata = _static_routing_metadata(
        grouped,
        coupling_map,
        tuple(pre_restore),
        sum(phase != 0 for _, phase, _, _ in records),
    )
    template = replace(
        grouped,
        instructions=(),
        metadata=dict(grouped.metadata) | {"routing": metadata},
    )
    if retained_program is None:
        replay_program = _program_from_native_gates(template, replay_gates)
    else:
        _verify_replayed_native_word(template, replay_gates, retained_program)
        replay_program = retained_program
    return _finalize_compacted_word(
        replay_program, snapshot, coupling_map, evaluated_at, replay_schedule
    )


def _verify_static_block_compilation(
    result: _StaticBlockCompilation,
    *,
    snapshot: TargetCapabilitySnapshot,
    coupling_map: CouplingMap | DirectedCouplingMap,
    evaluated_at: datetime | None = None,
) -> None:
    """Replay source membership, matrix values, and retained artifact binding."""
    source = result.source
    source_hash = source.content_hash
    if source_hash != result.source_content_hash or (
        result.source_artifact is not None
        and _read_bound_circuit_artifact(result.source_artifact).content_hash
        != source_hash
    ):
        raise ArtifactCompilationError("static block source hash does not match")
    routing = result.routing
    if isinstance(routing, _DirectRoutingReceipt):
        if not result.compact_physical:
            raise ArtifactCompilationError(
                "physical rotation compaction does not replay"
            )
        final = _replay_compact_source(
            source,
            result.members,
            routing,
            snapshot,
            coupling_map,
            evaluated_at,
            retained_program=result.output_legalization.program,
        )
    else:
        if isinstance(coupling_map, DirectedCouplingMap):
            raise ArtifactCompilationError(
                "directed source blocks require physical compaction"
            )
        topology = routing.legalization.topology_legalization
        if topology is None:
            raise ArtifactCompilationError(
                "static block result lacks topology evidence"
            )
        grouped = topology.source_program
        if (
            grouped.content_hash != topology.source_content_hash
            or grouped.content_hash != routing.source_circuit_hash
        ):
            raise ArtifactCompilationError("static block source binding does not match")

        _verified_source_witnesses(source, grouped, result.members)
        final = _replay_materialized_routing(
            routing.legalization,
            grouped,
            topology.inserted_swap_count,
            snapshot,
            coupling_map,
            evaluated_at,
        )
    direct = isinstance(routing, _DirectRoutingReceipt)
    fresh_hash = (
        final.native_gate_legalization.source_content_hash
        if direct
        else final.program.content_hash
    )
    if (
        final.legalization_identity != result.output_legalization.legalization_identity
        or (
            not direct and fresh_hash != result.output_legalization.program.content_hash
        )
    ):
        raise ArtifactCompilationError("physical rotation compaction does not replay")
    if isinstance(routing, _DirectRoutingReceipt):
        _verify_replayed_native_openqasm3(
            result.emission,
            result.conformance,
            final,
            fresh_circuit_hash=fresh_hash,
        )
        verified = _build_verified_target_artifact(
            final,
            result.emission,
            result.conformance,
            producer=result.executable_artifact.producer,
            physical_plan=None,
        )
    else:
        verified = build_target_artifact(
            final,
            result.emission,
            result.conformance,
            producer=result.executable_artifact.producer,
            physical_plan=routing,
        )
    if (
        verified != result.executable_artifact
        or _identity(
            source_hash,
            result.source_artifact,
            result.members,
            result.routing,
            final,
            verified,
            result.compact_physical,
        )
        != result.identity
    ):
        raise ArtifactCompilationError("static block executable binding does not match")


def _replay_materialized_routing(
    retained: TargetLegalizationResult,
    grouped: CircuitIR,
    routing_budget: int,
    snapshot: TargetCapabilitySnapshot,
    coupling_map: CouplingMap,
    evaluated_at: datetime | None,
) -> TargetLegalizationResult:
    topology = retained.topology_legalization
    if topology is None:
        raise ArtifactCompilationError("static block result lacks topology evidence")
    replay = try_rust_static_pipeline(
        grouped,
        snapshot=snapshot,
        evaluated_at=evaluated_at,
        coupling=coupling_map,
        routing_strategy="auto",
        initial_layout=None,
        max_added_operations=len(retained.program.instructions),
        max_routing_added_operations=routing_budget,
        max_schedule_depth=None,
        pipeline="sabre",
        project_source_blocks=False,
    )
    if replay is None:
        raise ArtifactCompilationError("static block routing cannot be replayed")
    replay_topology, replay_native, replay_schedule = replay
    if (
        replay_topology.legalization_identity != topology.legalization_identity
        or replay_topology.program.content_hash != topology.program.content_hash
        or replay_native.legalization_identity
        != retained.native_gate_legalization.legalization_identity
        or replay_native.program.content_hash != retained.program.content_hash
        or replay_schedule.schedule_identity != retained.schedule.schedule_identity
    ):
        raise ArtifactCompilationError("static block lowering evidence does not replay")
    return retained
