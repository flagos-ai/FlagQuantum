"""Capability-driven legality checks before target-specific emission."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime

from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir

from ...core.target_capabilities import (
    CapabilityMatchResult,
    CapabilityRequirement,
    ComparisonOperator,
    EvidenceLevel,
    FactExposure,
    RequirementSet,
    RequirementSource,
    RequirementStrength,
    TargetCapabilitySnapshot,
    match_target_capabilities,
)
from ...errors import CompilationError
from ..topology.coupling import CouplingMap
from ..topology.directed_topology import DirectedCouplingMap
from ..topology.direction_legalization import (
    DirectionLegalizationError,
    DirectionLegalizationResult,
    legalize_directed_cx,
)
from ..topology.topology_legalization import (
    TopologyLegalizationError,
    TopologyLegalizationResult,
    legalize_circuit_topology,
)
from .native_block_optimization import (
    NativeBlockOptimizationError,
    NativeBlockOptimizationResult,
    _optimize_rust_projected_blocks,
    optimize_verified_native_blocks,
)
from .native_gate_legalization import (
    NativeGateLegalizationError,
    NativeGateLegalizationResult,
    legalize_native_gates,
)
from .operator_lowering import (
    DEFAULT_LOWERING_REGISTRY,
    LoweringCapability,
    OperatorLoweringRegistry,
    UnsupportedLoweringError,
)
from .rust_static_pipeline import try_rust_static_pipeline
from .schedule_legalization import (
    CircuitSchedule,
    ScheduleLegalizationError,
    _schedule_fresh_static_program,
    schedule_circuit_dependencies,
)
from .select_lowering import SELECT_REPORT, lower_select_program


class TargetLegalizationError(CompilationError):
    """A valid circuit cannot be legalized for the requested target."""


@dataclass(frozen=True)
class TargetLegalizationResult:
    """Successful target-legality evidence without a second circuit IR."""

    program: CircuitIR
    backend: str
    requirements: RequirementSet
    target_snapshot_id: str
    topology_legalization: TopologyLegalizationResult | None
    native_gate_legalization: NativeGateLegalizationResult
    direction_legalization: DirectionLegalizationResult | None
    lowering_capabilities: tuple[LoweringCapability, ...]
    capability_match: CapabilityMatchResult
    schedule: CircuitSchedule
    legalization_identity: str
    native_block_optimization: NativeBlockOptimizationResult | None = None


def _requirement(
    name: str,
    operator: ComparisonOperator,
    value: object,
    *,
    observed: bool = False,
) -> CapabilityRequirement:
    return CapabilityRequirement(
        name=name,
        operator=operator,
        value=value,
        strength=RequirementStrength.MANDATORY,
        source=RequirementSource.COMPILER,
        minimum_evidence_level=(
            EvidenceLevel.OBSERVABLE if observed else EvidenceLevel.BASIC
        ),
        accepted_exposures=(
            (FactExposure.OBSERVED,)
            if observed
            else (FactExposure.DECLARED, FactExposure.OBSERVED)
        ),
    )


def circuit_target_requirements(program: object) -> RequirementSet:
    """Derive target requirements that are authoritative in ``CircuitIR``."""

    ir = ensure_circuit_ir(program)
    if ir.dtype not in {"complex64", "complex128"}:
        raise TargetLegalizationError(
            f"target legalization does not support CircuitIR dtype {ir.dtype!r}"
        )

    requirements = [
        _requirement(
            "qubits.logical_capacity",
            ComparisonOperator.AT_LEAST,
            ir.n_wires,
        ),
        _requirement(
            "limits.maximum_program_operations",
            ComparisonOperator.AT_LEAST,
            len(ir.instructions),
        ),
        _requirement(
            "precision.effective_dtype",
            ComparisonOperator.EQUALS,
            ir.dtype,
            observed=True,
        ),
    ]

    select_report = ir.metadata.get(SELECT_REPORT, {})
    workspace = select_report.get("workspace_qubits", 0)
    if workspace:
        requirements.extend(
            (
                _requirement(
                    "ancillas.policy", ComparisonOperator.EQUALS, "compiler_allocated"
                ),
                _requirement(
                    "ancillas.maximum_compiler", ComparisonOperator.AT_LEAST, workspace
                ),
            )
        )

    result_kinds = {
        str(item.metadata.get("fq_output_kind", item.kind)) for item in ir.measurements
    }
    if ir.observables:
        result_kinds.add("expectation")
    if result_kinds:
        requirements.append(
            _requirement(
                "measurements.results",
                ComparisonOperator.CONTAINS_ALL,
                tuple(sorted(result_kinds)),
            )
        )

    finite_shots = [item.shots for item in ir.measurements if item.shots is not None]
    if finite_shots:
        requirements.append(
            _requirement(
                "limits.maximum_shots",
                ComparisonOperator.AT_LEAST,
                max(finite_shots),
            )
        )
    return RequirementSet(requirements=tuple(requirements))


def _legalization_identity(
    ir: CircuitIR,
    backend: str,
    requirements: RequirementSet,
    snapshot: TargetCapabilitySnapshot,
    lowerings: tuple[LoweringCapability, ...],
    native_gate_legalization: NativeGateLegalizationResult,
    topology_legalization: TopologyLegalizationResult | None,
    direction_legalization: DirectionLegalizationResult | None,
    schedule: CircuitSchedule,
    native_block_optimization: NativeBlockOptimizationResult | None = None,
    *,
    fresh_circuit_hash: str | None = None,
) -> str:
    payload = {
        "backend": backend,
        "circuit_content_hash": (
            ir.content_hash if fresh_circuit_hash is None else fresh_circuit_hash
        ),
        "requirement_set_id": requirements.requirement_set_id,
        "target_snapshot_id": snapshot.snapshot_id,
        "native_gate_legalization_identity": (
            native_gate_legalization.legalization_identity
        ),
        "topology_legalization_identity": (
            None
            if topology_legalization is None
            else topology_legalization.legalization_identity
        ),
        "direction_legalization_identity": (
            None
            if direction_legalization is None
            else direction_legalization.legalization_identity
        ),
        "schedule_identity": schedule.schedule_identity,
        "lowerings": [
            {
                "opcode": item.opcode,
                "strategy": item.strategy,
                "implementation": item.implementation,
            }
            for item in lowerings
        ],
    }
    if native_block_optimization is not None and native_block_optimization.rewrites:
        payload["native_block_optimization_identity"] = (
            native_block_optimization.optimization_identity
        )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def legalize_circuit_for_target(
    program: object,
    *,
    backend: str,
    snapshot: TargetCapabilitySnapshot,
    evaluated_at: datetime | None = None,
    registry: OperatorLoweringRegistry = DEFAULT_LOWERING_REGISTRY,
    max_added_operations: int = 256,
    coupling_map: CouplingMap | DirectedCouplingMap | None = None,
    routing_strategy: str = "auto",
    max_routing_added_operations: int = 256,
    initial_layout: tuple[int, ...] | None = None,
    max_direction_added_operations: int = 256,
    max_schedule_depth: int | None = None,
) -> TargetLegalizationResult:
    """Require an exact backend lowering and a matching target snapshot.

    The accepted circuit remains a Core-owned ``CircuitIR`` and may contain
    verified native-gate decompositions. This function does not select a
    target, execute a program, authorize fallback, or create a target-specific
    IR.
    """

    source_ir = lower_select_program(ensure_circuit_ir(program), "unitary_ladder")
    try:
        rust_result = try_rust_static_pipeline(
            source_ir,
            snapshot=snapshot,
            evaluated_at=evaluated_at,
            coupling=coupling_map,
            routing_strategy=routing_strategy,
            initial_layout=initial_layout,
            max_added_operations=max_added_operations,
            max_routing_added_operations=max_routing_added_operations,
            max_schedule_depth=max_schedule_depth,
        )
    except (
        NativeGateLegalizationError,
        TopologyLegalizationError,
        ScheduleLegalizationError,
    ) as error:
        raise TargetLegalizationError(str(error)) from error
    rust_schedule = None
    if rust_result is not None:
        topology_legalization, native_gate_legalization, rust_schedule = rust_result
        ir = native_gate_legalization.program
        try:
            native_block_optimization = _optimize_rust_projected_blocks(
                native_gate_legalization,
                topology_legalization,
                snapshot=snapshot,
                evaluated_at=evaluated_at,
                max_added_operations=max_added_operations,
            )
        except NativeBlockOptimizationError as error:
            raise TargetLegalizationError(str(error)) from error
        if native_block_optimization is not None and native_block_optimization.rewrites:
            ir = native_block_optimization.program
            rust_schedule = None
        direction_legalization = None
    else:
        topology_legalization = None
        if coupling_map is not None:
            try:
                topology_legalization = legalize_circuit_topology(
                    source_ir,
                    coupling_map=coupling_map,
                    snapshot=snapshot,
                    strategy=routing_strategy,
                    max_added_operations=max_routing_added_operations,
                    initial_layout=initial_layout,
                )
            except TopologyLegalizationError as error:
                raise TargetLegalizationError(str(error)) from error
            source_ir = topology_legalization.program
        try:
            native_gate_legalization = legalize_native_gates(
                source_ir,
                snapshot=snapshot,
                evaluated_at=evaluated_at,
                max_added_operations=max_added_operations,
            )
        except NativeGateLegalizationError as error:
            raise TargetLegalizationError(str(error)) from error
        ir = native_gate_legalization.program
        native_block_optimization = None
        if coupling_map is None or (
            isinstance(coupling_map, CouplingMap)
            and topology_legalization is not None
            and topology_legalization.allocation_identity is None
            and topology_legalization.initial_logical_to_physical
            == tuple(range(ir.n_wires))
        ):
            try:
                native_block_optimization = optimize_verified_native_blocks(
                    native_gate_legalization,
                    snapshot=snapshot,
                    evaluated_at=evaluated_at,
                    max_added_operations=max_added_operations,
                    topology=topology_legalization,
                    coupling_map=coupling_map,
                )
                if native_block_optimization is not None:
                    ir = native_block_optimization.program
            except NativeBlockOptimizationError as error:
                raise TargetLegalizationError(str(error)) from error
        direction_legalization = None
        if isinstance(coupling_map, DirectedCouplingMap):
            try:
                direction_legalization = legalize_directed_cx(
                    ir,
                    coupling_map=coupling_map,
                    snapshot=snapshot,
                    native_opcodes=native_gate_legalization.native_opcodes,
                    max_added_operations=max_direction_added_operations,
                )
            except DirectionLegalizationError as error:
                raise TargetLegalizationError(str(error)) from error
            ir = direction_legalization.program
    return _finalize_target_legalization(
        ir,
        backend=backend,
        snapshot=snapshot,
        registry=registry,
        evaluated_at=evaluated_at,
        max_schedule_depth=max_schedule_depth,
        topology_legalization=topology_legalization,
        native_gate_legalization=native_gate_legalization,
        direction_legalization=direction_legalization,
        native_block_optimization=native_block_optimization,
        rust_schedule=rust_schedule,
    )


def _finalize_target_legalization(
    ir: CircuitIR,
    *,
    backend: str,
    snapshot: TargetCapabilitySnapshot,
    registry: OperatorLoweringRegistry,
    evaluated_at: datetime | None,
    max_schedule_depth: int | None,
    topology_legalization: TopologyLegalizationResult | None,
    native_gate_legalization: NativeGateLegalizationResult,
    direction_legalization: DirectionLegalizationResult | None = None,
    native_block_optimization: NativeBlockOptimizationResult | None = None,
    rust_schedule: CircuitSchedule | None = None,
    fresh_circuit_hash: str | None = None,
) -> TargetLegalizationResult:
    normalized_backend = str(backend).strip().lower()
    opcodes = tuple(sorted({item.name for item in ir.instructions}))
    try:
        lowerings = registry.validate(normalized_backend, opcodes)
    except (UnsupportedLoweringError, ValueError) as error:
        raise TargetLegalizationError(str(error)) from error

    requirements = circuit_target_requirements(ir)
    match = match_target_capabilities(
        requirements,
        snapshot,
        evaluated_at=evaluated_at,
    )
    if not match.executable:
        details = "; ".join(
            f"{item.capability_name or 'target'}: {item.code}: {item.message}"
            for item in match.blockers
        )
        raise TargetLegalizationError(
            f"target capability snapshot cannot legalize CircuitIR: {details}"
        )

    try:
        if rust_schedule is not None:
            schedule = rust_schedule
        elif fresh_circuit_hash is not None:
            schedule = _schedule_fresh_static_program(
                ir,
                target_snapshot_id=snapshot.snapshot_id,
                max_depth=max_schedule_depth,
                fresh_circuit_hash=fresh_circuit_hash,
            )
        else:
            schedule = schedule_circuit_dependencies(
                ir,
                target_snapshot_id=snapshot.snapshot_id,
                max_depth=max_schedule_depth,
            )
    except ScheduleLegalizationError as error:
        raise TargetLegalizationError(str(error)) from error

    return TargetLegalizationResult(
        program=ir,
        backend=normalized_backend,
        requirements=requirements,
        target_snapshot_id=snapshot.snapshot_id,
        topology_legalization=topology_legalization,
        native_gate_legalization=native_gate_legalization,
        direction_legalization=direction_legalization,
        lowering_capabilities=lowerings,
        capability_match=match,
        schedule=schedule,
        legalization_identity=_legalization_identity(
            ir,
            normalized_backend,
            requirements,
            snapshot,
            lowerings,
            native_gate_legalization,
            topology_legalization,
            direction_legalization,
            schedule,
            native_block_optimization,
            fresh_circuit_hash=fresh_circuit_hash,
        ),
        native_block_optimization=native_block_optimization,
    )


__all__ = [
    "TargetLegalizationError",
    "TargetLegalizationResult",
    "circuit_target_requirements",
    "legalize_circuit_for_target",
]
