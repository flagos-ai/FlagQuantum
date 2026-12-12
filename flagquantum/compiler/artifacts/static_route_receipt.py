"""Private experimental serialization format for replaying a selected static route."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime

from ...core._artifacts import ProgramArtifactV2
from ...core.ir.circuit import CircuitIR
from ...core.target_capabilities import TargetCapabilitySnapshot
from ..lowering.target_legalization import TargetLegalizationResult
from ..topology.coupling import CouplingMap
from ..topology.directed_topology import DirectedCouplingMap
from .artifact_compilation import ArtifactCompilationError, _read_bound_circuit_artifact
from .static_block_compilation import (
    _compact_native_opcodes,
    _DirectRoutingReceipt,
    _encode_routing,
    _identity,
    _replay_compact_source,
    _StaticBlockCompilation,
)
from .target_artifact import _build_verified_target_artifact
from .target_conformance import _emit_and_verify_target

_VERSIONS = {
    "flagquantum.experimental.static_route_receipt.v1": 1,
    "flagquantum.experimental.static_route_receipt.v2": 2,
}
_DIRECTED_VERSION = "flagquantum.experimental.static_route_receipt.v3"


def _serialize_static_route_receipt(result: _StaticBlockCompilation) -> str:
    """Persist a private replay witness alongside the normal two artifacts."""
    route = result.routing
    if not isinstance(route, _DirectRoutingReceipt) or result.source_artifact is None:
        raise ArtifactCompilationError(
            "route receipt requires a bound compact static compilation"
        )
    directed = isinstance(route.topology, DirectedCouplingMap)
    if directed and route.compaction_revision != 2:
        raise ArtifactCompilationError(
            "unsupported directed static route compaction revision"
        )
    version = (
        _DIRECTED_VERSION
        if directed
        else next(
            name
            for name, revision in _VERSIONS.items()
            if revision == route.compaction_revision
        )
    )
    payload = {
        "version": version,
        "source_artifact": result.source_artifact.artifact_identity,
        "source_hash": result.source_content_hash,
        "executable_artifact": result.executable_artifact.artifact_identity,
        "snapshot": route.snapshot.snapshot_id,
        "topology": route.topology.topology_identity,
        "grouped": route.grouped.to_dict(),
        "members": result.members,
        "route": json.loads(route.encoded),
        "route_hash": route.identity,
        "routing_budget": route.routing_budget,
        "native_budget": route.native_budget,
        "compilation": result.identity,
    }
    if directed:
        payload["final_schedule"] = (
            result.output_legalization.schedule.schedule_identity
        )
    else:
        payload["physical_plan"] = result.physical_plan.plan_identity
    return json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _verify_serialized_static_route(
    encoded: str,
    *,
    source_artifact: ProgramArtifactV2,
    executable_artifact: ProgramArtifactV2,
    snapshot: TargetCapabilitySnapshot,
    coupling_map: CouplingMap | DirectedCouplingMap,
    evaluated_at: datetime | None = None,
) -> TargetLegalizationResult:
    """Replay a private witness and reproduce the supplied executable."""
    try:
        payload = json.loads(encoded)
        if not isinstance(payload, dict) or not isinstance(payload.get("version"), str):
            raise ArtifactCompilationError(
                "unsupported experimental static route receipt"
            )
        directed = payload["version"] == _DIRECTED_VERSION
        revision = 2 if directed else _VERSIONS.get(payload["version"])
        if revision is None or directed != isinstance(
            coupling_map, DirectedCouplingMap
        ):
            raise ArtifactCompilationError(
                "unsupported experimental static route receipt"
            )
        plan_field = "final_schedule" if directed else "physical_plan"
        if set(payload) != {
            "version",
            "source_artifact",
            "source_hash",
            "executable_artifact",
            "snapshot",
            "topology",
            "grouped",
            "members",
            "route",
            "route_hash",
            "routing_budget",
            "native_budget",
            plan_field,
            "compilation",
        }:
            raise ArtifactCompilationError(
                "experimental static route receipt fields are invalid"
            )
        routing_budget = payload["routing_budget"]
        native_budget = payload["native_budget"]
        if any(
            type(budget) is not int or budget < 0
            for budget in (routing_budget, native_budget)
        ):
            raise ArtifactCompilationError("static route receipt budgets are invalid")
        if not isinstance(payload["members"], list) or any(
            not isinstance(group, list)
            or any(type(index) is not int or index < 0 for index in group)
            for group in payload["members"]
        ):
            raise ArtifactCompilationError("static route receipt members are invalid")
        members = tuple(tuple(group) for group in payload["members"])
        routed = _encode_routing(payload["route"])
        if not isinstance(payload["grouped"], dict):
            raise ArtifactCompilationError(
                "static route receipt grouped circuit is invalid"
            )
        grouped = CircuitIR.from_dict(payload["grouped"])
    except (TypeError, ValueError, OverflowError) as error:
        raise ArtifactCompilationError(
            "invalid experimental static route receipt"
        ) from error

    source = _read_bound_circuit_artifact(source_artifact)
    source_hash = source.content_hash
    if (
        payload["source_artifact"] != source_artifact.artifact_identity
        or payload["source_hash"] != source_hash
        or payload["executable_artifact"] != executable_artifact.artifact_identity
        or payload["snapshot"] != snapshot.snapshot_id
        or payload["topology"] != coupling_map.topology_identity
        or payload["route_hash"] != hashlib.sha256(routed).hexdigest()
    ):
        raise ArtifactCompilationError(
            "static route receipt artifact or target binding does not match"
        )
    native_opcodes = _compact_native_opcodes(snapshot, evaluated_at, coupling_map)
    if native_opcodes is None:
        raise ArtifactCompilationError(
            "target does not admit static source-block replay"
        )
    route = _DirectRoutingReceipt(
        grouped,
        coupling_map,
        snapshot,
        evaluated_at,
        native_opcodes,
        native_budget,
        routing_budget,
        routed,
        payload["route_hash"],
        revision,
    )
    final = _replay_compact_source(
        source, members, route, snapshot, coupling_map, evaluated_at
    )
    emission, conformance = _emit_and_verify_target(final, profile="openqasm-3.0")
    verified = _build_verified_target_artifact(
        final,
        emission,
        conformance,
        producer=executable_artifact.producer,
        physical_plan=None,
    )
    plan_identity = (
        final.schedule.schedule_identity
        if directed
        else route.physical_plan.plan_identity
    )
    if (
        verified != executable_artifact
        or plan_identity != payload[plan_field]
        or _identity(
            source_hash, source_artifact, members, route, final, verified, True
        )
        != payload["compilation"]
    ):
        raise ArtifactCompilationError(
            "static route receipt executable binding does not replay"
        )
    return final
