"""Shared evidence fields, primitive codecs, and mapping records."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .._topology import topology_identity

COMPILATION_EVIDENCE_VERSION = "1.0"


_SCHEMA = "flagquantum.compilation_evidence_bundle"


_SHA256 = re.compile(r"[0-9a-f]{64}")


_MAX_BUNDLE_BYTES = 16 * 1024 * 1024


_MAX_RECORDS = 4096


_MAX_PREDECESSORS = 4096


_MAX_STRING_BYTES = 256


_TOP_LEVEL_FIELDS = {
    "schema",
    "version",
    "producer",
    "source",
    "target",
    "physical_plan",
    "output",
    "bundle_identity",
}


_SOURCE_FIELDS = {
    "source_artifact_identity",
    "circuit_artifact_identity",
    "binding_identity",
    "source_circuit_hash",
    "final_circuit_hash",
}


_TARGET_FIELDS = {"snapshot_id", "target_legalization_identity"}


_OUTPUT_FIELDS = {
    "profile",
    "payload_sha256",
    "emission_identity",
    "conformance_identity",
    "executable_artifact_identity",
    "artifact_compilation_identity",
}


_PLAN_FIELDS = {
    "plan_identity",
    "source_circuit_hash",
    "physical_circuit_hash",
    "topology_identity",
    "coupling",
    "initial_logical_to_physical",
    "pre_restore_logical_to_physical",
    "final_logical_to_physical",
    "mapping_transitions",
    "instructions",
    "topology_legalization_identity",
    "native_gate_legalization_identity",
    "schedule_identity",
    "schedule_depth",
    "maximum_parallel_width",
    "critical_path",
}


_COUPLING_FIELDS = {"n_wires", "edges", "direction_semantics"}


_TRANSITION_FIELDS = {
    "routed_instruction_index",
    "source_instruction_index",
    "phase",
    "physical_wires",
    "layout_before",
    "layout_after",
}


_INSTRUCTION_FIELDS = {
    "instruction_index",
    "source_instruction_index",
    "topology_instruction_index",
    "native_replacement_ordinal",
    "origin",
    "opcode",
    "logical_wires",
    "physical_wires",
    "layer",
    "predecessors",
    "dependency_kinds",
}


_ROUTING_PHASES = {"forward", "gate_restore", "final_restore"}


_ORIGINS = {
    "source",
    "topology_mapped",
    "native_decomposition",
    "routing_swap",
    "routing_swap_decomposition",
}


_DEPENDENCY_KINDS = {"wire", "barrier", "classical"}


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _closed(value: object, fields: set[str], owner: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{owner} must be a mapping")
    unknown = set(value) - fields
    missing = fields - set(value)
    if unknown:
        raise ValueError(f"unknown {owner} field(s): " + ", ".join(sorted(unknown)))
    if missing:
        raise ValueError(f"missing {owner} field(s): " + ", ".join(sorted(missing)))
    return dict(value)


def _sha256(value: object, owner: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{owner} must be a lowercase SHA-256 digest")
    return value


def _bounded_string(value: object, owner: str) -> str:
    if type(value) is not str or not value:
        raise ValueError(f"{owner} must be a non-empty string")
    if len(value.encode("utf-8")) > _MAX_STRING_BYTES:
        raise ValueError(f"{owner} exceeds maximum UTF-8 bytes {_MAX_STRING_BYTES}")
    if value.startswith(("/", "~/", "file://", "http://", "https://")):
        raise ValueError(f"{owner} contains a prohibited locator")
    return value


def _index(value: object, owner: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{owner} must be a non-negative integer")
    return value


def _int_tuple(value: object, owner: str) -> tuple[int, ...]:
    if not isinstance(value, (tuple, list)):
        raise TypeError(f"{owner} must be an array")
    result = tuple(value)
    if any(type(item) is not int or item < 0 for item in result):
        raise ValueError(f"{owner} must contain non-negative integers")
    return result


def _wire_pair(value: object, owner: str, *, n_wires: int) -> tuple[int, int]:
    wires = _int_tuple(value, owner)
    if len(wires) != 2 or wires[0] == wires[1]:
        raise ValueError(f"{owner} must contain two distinct wires")
    if any(wire >= n_wires for wire in wires):
        raise ValueError(f"{owner} contains a wire outside the coupling map")
    return wires


@dataclass(frozen=True)
class CouplingEvidence:
    """Closed undirected coupling-map evidence."""

    n_wires: int
    edges: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if type(self.n_wires) is not int or self.n_wires <= 0:
            raise ValueError("coupling n_wires must be a positive integer")
        edges = tuple(
            _wire_pair(edge, "coupling edge", n_wires=self.n_wires)
            for edge in self.edges
        )
        if any(left > right for left, right in edges):
            raise ValueError("coupling edges must use normalized wire order")
        if len(set(edges)) != len(edges):
            raise ValueError("coupling edges must be unique")
        object.__setattr__(self, "edges", edges)

    def to_dict(self) -> dict[str, object]:
        return {
            "n_wires": self.n_wires,
            "edges": [list(edge) for edge in self.edges],
            "direction_semantics": "undirected",
        }

    @classmethod
    def from_dict(cls, payload: object) -> CouplingEvidence:
        values = _closed(payload, _COUPLING_FIELDS, "coupling evidence")
        if values["direction_semantics"] != "undirected":
            raise ValueError("coupling direction_semantics must be undirected")
        raw_edges = values["edges"]
        if not isinstance(raw_edges, (tuple, list)):
            raise TypeError("coupling edges must be an array")
        return cls(n_wires=values["n_wires"], edges=tuple(raw_edges))


@dataclass(frozen=True)
class MappingTransitionEvidence:
    """One serialized routing layout transition."""

    routed_instruction_index: int
    source_instruction_index: int
    phase: str
    physical_wires: tuple[int, int]
    layout_before: tuple[int, ...]
    layout_after: tuple[int, ...]

    def __post_init__(self) -> None:
        _index(self.routed_instruction_index, "routed_instruction_index")
        _index(self.source_instruction_index, "source_instruction_index")
        if self.phase not in _ROUTING_PHASES:
            raise ValueError("mapping transition has unsupported routing phase")
        before = _int_tuple(self.layout_before, "layout_before")
        after = _int_tuple(self.layout_after, "layout_after")
        if not before or sorted(before) != list(range(len(before))):
            raise ValueError("layout_before must be a dense permutation")
        if sorted(after) != list(range(len(before))):
            raise ValueError("layout_after must be a matching dense permutation")
        wires = _wire_pair(
            self.physical_wires,
            "mapping transition physical_wires",
            n_wires=len(before),
        )
        object.__setattr__(self, "physical_wires", wires)
        object.__setattr__(self, "layout_before", before)
        object.__setattr__(self, "layout_after", after)

    def to_dict(self) -> dict[str, object]:
        return {
            "routed_instruction_index": self.routed_instruction_index,
            "source_instruction_index": self.source_instruction_index,
            "phase": self.phase,
            "physical_wires": list(self.physical_wires),
            "layout_before": list(self.layout_before),
            "layout_after": list(self.layout_after),
        }

    @classmethod
    def from_dict(cls, payload: object) -> MappingTransitionEvidence:
        values = _closed(payload, _TRANSITION_FIELDS, "mapping transition")
        return cls(**values)


def _swap_layout(layout: list[int], wires: tuple[int, int]) -> None:
    inverse = {physical: logical for logical, physical in enumerate(layout)}
    left, right = wires
    layout[inverse[left]], layout[inverse[right]] = right, left


def _coupling_identity(coupling: CouplingEvidence) -> str:
    return topology_identity(coupling.n_wires, coupling.edges)


CouplingEvidence.__module__ = "flagquantum.core._compilation_evidence"
MappingTransitionEvidence.__module__ = "flagquantum.core._compilation_evidence"
