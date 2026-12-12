"""Version 1 compilation evidence validation."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ._shared import (
    _DEPENDENCY_KINDS,
    _INSTRUCTION_FIELDS,
    _MAX_BUNDLE_BYTES,
    _MAX_PREDECESSORS,
    _MAX_RECORDS,
    _ORIGINS,
    _OUTPUT_FIELDS,
    _PLAN_FIELDS,
    _SCHEMA,
    _SOURCE_FIELDS,
    _TARGET_FIELDS,
    _TOP_LEVEL_FIELDS,
    COMPILATION_EVIDENCE_VERSION,
    CouplingEvidence,
    MappingTransitionEvidence,
    _bounded_string,
    _canonical_bytes,
    _closed,
    _coupling_identity,
    _index,
    _int_tuple,
    _sha256,
    _swap_layout,
)


@dataclass(frozen=True)
class PhysicalInstructionEvidence:
    """One serialized final instruction provenance and dependency record."""

    instruction_index: int
    source_instruction_index: int
    topology_instruction_index: int
    native_replacement_ordinal: int
    origin: str
    opcode: str
    logical_wires: tuple[int, ...]
    physical_wires: tuple[int, ...]
    layer: int
    predecessors: tuple[int, ...]
    dependency_kinds: tuple[str, ...]

    def __post_init__(self) -> None:
        for owner in (
            "instruction_index",
            "source_instruction_index",
            "topology_instruction_index",
            "native_replacement_ordinal",
            "layer",
        ):
            _index(getattr(self, owner), owner)
        if self.origin not in _ORIGINS:
            raise ValueError("physical instruction has unsupported origin")
        _bounded_string(self.opcode, "physical instruction opcode")
        logical = _int_tuple(self.logical_wires, "logical_wires")
        physical = _int_tuple(self.physical_wires, "physical_wires")
        predecessors = _int_tuple(self.predecessors, "predecessors")
        if len(predecessors) > _MAX_PREDECESSORS:
            raise ValueError("physical instruction has too many predecessors")
        if predecessors != tuple(sorted(set(predecessors))):
            raise ValueError("predecessors must be sorted and unique")
        if any(item >= self.instruction_index for item in predecessors):
            raise ValueError("predecessors must precede the instruction")
        kinds = tuple(self.dependency_kinds)
        if any(
            type(item) is not str or item not in _DEPENDENCY_KINDS for item in kinds
        ) or kinds != tuple(sorted(set(kinds))):
            raise ValueError("dependency_kinds must be sorted supported values")
        object.__setattr__(self, "logical_wires", logical)
        object.__setattr__(self, "physical_wires", physical)
        object.__setattr__(self, "predecessors", predecessors)
        object.__setattr__(self, "dependency_kinds", kinds)

    def to_dict(self) -> dict[str, object]:
        return {
            "instruction_index": self.instruction_index,
            "source_instruction_index": self.source_instruction_index,
            "topology_instruction_index": self.topology_instruction_index,
            "native_replacement_ordinal": self.native_replacement_ordinal,
            "origin": self.origin,
            "opcode": self.opcode,
            "logical_wires": list(self.logical_wires),
            "physical_wires": list(self.physical_wires),
            "layer": self.layer,
            "predecessors": list(self.predecessors),
            "dependency_kinds": list(self.dependency_kinds),
        }

    @classmethod
    def from_dict(cls, payload: object) -> PhysicalInstructionEvidence:
        values = _closed(payload, _INSTRUCTION_FIELDS, "physical instruction")
        return cls(**values)


def _critical_path(
    instructions: tuple[PhysicalInstructionEvidence, ...], depth: int
) -> tuple[int, ...]:
    if not instructions:
        return ()
    current = min(
        (item for item in instructions if item.layer == depth - 1),
        key=lambda item: item.instruction_index,
    )
    reversed_path = [current.instruction_index]
    while current.predecessors:
        maximum_layer = max(instructions[index].layer for index in current.predecessors)
        predecessor = min(
            index
            for index in current.predecessors
            if instructions[index].layer == maximum_layer
        )
        reversed_path.append(predecessor)
        current = instructions[predecessor]
    return tuple(reversed(reversed_path))


@dataclass(frozen=True)
class PhysicalPlanEvidence:
    """Serializable projection of a verified Compiler physical plan."""

    source_circuit_hash: str
    physical_circuit_hash: str
    target_snapshot_id: str
    topology_identity: str | None
    coupling: CouplingEvidence | None
    initial_logical_to_physical: tuple[int, ...]
    pre_restore_logical_to_physical: tuple[int, ...]
    final_logical_to_physical: tuple[int, ...]
    mapping_transitions: tuple[MappingTransitionEvidence, ...]
    instructions: tuple[PhysicalInstructionEvidence, ...]
    topology_legalization_identity: str | None
    native_gate_legalization_identity: str
    schedule_identity: str
    schedule_depth: int
    maximum_parallel_width: int
    critical_path: tuple[int, ...]
    plan_identity: str = ""

    def __post_init__(self) -> None:
        for owner in (
            "source_circuit_hash",
            "physical_circuit_hash",
            "target_snapshot_id",
            "native_gate_legalization_identity",
            "schedule_identity",
        ):
            _sha256(getattr(self, owner), owner)
        topology_identity = _sha256(
            self.topology_identity, "topology_identity", optional=True
        )
        topology_legalization_identity = _sha256(
            self.topology_legalization_identity,
            "topology_legalization_identity",
            optional=True,
        )
        if (topology_identity is None) != (self.coupling is None):
            raise ValueError("topology identity and coupling evidence must coexist")
        if (topology_identity is None) != (topology_legalization_identity is None):
            raise ValueError("topology legalization evidence is inconsistent")
        if self.coupling is not None and topology_identity != _coupling_identity(
            self.coupling
        ):
            raise ValueError("coupling evidence does not match topology identity")

        initial = _int_tuple(
            self.initial_logical_to_physical, "initial_logical_to_physical"
        )
        before_restore = _int_tuple(
            self.pre_restore_logical_to_physical,
            "pre_restore_logical_to_physical",
        )
        final = _int_tuple(self.final_logical_to_physical, "final_logical_to_physical")
        if not initial or initial != tuple(range(len(initial))):
            raise ValueError("initial logical-to-physical layout must be identity")
        if sorted(before_restore) != list(range(len(initial))):
            raise ValueError("pre-restore layout must be a dense permutation")
        if final != initial:
            raise ValueError("final logical-to-physical layout must be identity")
        if self.coupling is not None and self.coupling.n_wires < len(initial):
            raise ValueError("coupling map has fewer wires than the logical layout")

        transitions = tuple(self.mapping_transitions)
        instructions = tuple(self.instructions)
        if len(transitions) > _MAX_RECORDS:
            raise ValueError("physical plan has too many mapping transitions")
        if len(instructions) > _MAX_RECORDS:
            raise ValueError("physical plan has too many instruction records")
        if any(not isinstance(item, MappingTransitionEvidence) for item in transitions):
            raise TypeError("mapping transitions must be typed evidence records")
        if any(
            not isinstance(item, PhysicalInstructionEvidence) for item in instructions
        ):
            raise TypeError("instructions must be typed evidence records")
        if self.coupling is None and transitions:
            raise ValueError("mapping transitions require coupling evidence")

        layout = list(initial)
        replay_pre_restore = tuple(layout)
        saw_final_restore = False
        for transition in transitions:
            if transition.layout_before != tuple(layout):
                raise ValueError("mapping transitions are not continuous")
            if transition.phase == "final_restore" and not saw_final_restore:
                replay_pre_restore = tuple(layout)
                saw_final_restore = True
            _swap_layout(layout, transition.physical_wires)
            if transition.layout_after != tuple(layout):
                raise ValueError("mapping transition result is inconsistent")
        if tuple(layout) != final:
            raise ValueError("mapping transitions do not reach final layout")
        if not saw_final_restore:
            replay_pre_restore = tuple(layout)
        if replay_pre_restore != before_restore:
            raise ValueError("pre-restore layout does not match mapping transitions")

        for index, instruction in enumerate(instructions):
            if instruction.instruction_index != index:
                raise ValueError(
                    "physical instruction indexes must be dense and ordered"
                )
            if any(
                instructions[predecessor].layer >= instruction.layer
                for predecessor in instruction.predecessors
            ):
                raise ValueError("physical dependencies must come from earlier layers")
            if bool(instruction.predecessors) != bool(instruction.dependency_kinds):
                raise ValueError("physical dependency kinds are inconsistent")
            if any(wire >= len(initial) for wire in instruction.logical_wires):
                raise ValueError("logical instruction wire is outside the layout")
            physical_limit = (
                len(initial) if self.coupling is None else self.coupling.n_wires
            )
            if any(wire >= physical_limit for wire in instruction.physical_wires):
                raise ValueError("physical instruction wire is outside the target")
            if self.coupling is not None and len(instruction.physical_wires) == 2:
                edge = tuple(sorted(instruction.physical_wires))
                if edge not in self.coupling.edges:
                    raise ValueError("physical instruction violates coupling evidence")

        depth = _index(self.schedule_depth, "schedule_depth")
        width = _index(self.maximum_parallel_width, "maximum_parallel_width")
        expected_depth = (
            0 if not instructions else 1 + max(i.layer for i in instructions)
        )
        layer_widths = {
            layer: sum(item.layer == layer for item in instructions)
            for layer in range(expected_depth)
        }
        expected_width = max(layer_widths.values(), default=0)
        if depth != expected_depth or width != expected_width:
            raise ValueError("physical plan schedule summary is inconsistent")
        critical_path = _int_tuple(self.critical_path, "critical_path")
        if critical_path != _critical_path(instructions, depth):
            raise ValueError("physical plan critical path is inconsistent")

        object.__setattr__(self, "topology_identity", topology_identity)
        object.__setattr__(
            self, "topology_legalization_identity", topology_legalization_identity
        )
        object.__setattr__(self, "initial_logical_to_physical", initial)
        object.__setattr__(self, "pre_restore_logical_to_physical", before_restore)
        object.__setattr__(self, "final_logical_to_physical", final)
        object.__setattr__(self, "mapping_transitions", transitions)
        object.__setattr__(self, "instructions", instructions)
        object.__setattr__(self, "critical_path", critical_path)
        expected_identity = hashlib.sha256(
            _canonical_bytes(self._plan_identity_payload())
        ).hexdigest()
        if self.plan_identity and self.plan_identity != expected_identity:
            raise ValueError("plan_identity does not match physical plan evidence")
        object.__setattr__(self, "plan_identity", expected_identity)

    def _plan_identity_payload(self) -> dict[str, object]:
        return {
            "schema": "flagquantum.physical_circuit_plan",
            "version": "1.0",
            "source_circuit_hash": self.source_circuit_hash,
            "physical_circuit_hash": self.physical_circuit_hash,
            "target_snapshot_id": self.target_snapshot_id,
            "topology_identity": self.topology_identity,
            "coupling_n_wires": (
                None if self.coupling is None else self.coupling.n_wires
            ),
            "coupling_edges": () if self.coupling is None else self.coupling.edges,
            "initial_logical_to_physical": self.initial_logical_to_physical,
            "pre_restore_logical_to_physical": self.pre_restore_logical_to_physical,
            "final_logical_to_physical": self.final_logical_to_physical,
            "mapping_transitions": [
                item.to_dict() for item in self.mapping_transitions
            ],
            "instructions": [item.to_dict() for item in self.instructions],
            "topology_legalization_identity": self.topology_legalization_identity,
            "native_gate_legalization_identity": self.native_gate_legalization_identity,
            "schedule_identity": self.schedule_identity,
            "schedule_depth": self.schedule_depth,
            "maximum_parallel_width": self.maximum_parallel_width,
            "critical_path": self.critical_path,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "plan_identity": self.plan_identity,
            "source_circuit_hash": self.source_circuit_hash,
            "physical_circuit_hash": self.physical_circuit_hash,
            "topology_identity": self.topology_identity,
            "coupling": None if self.coupling is None else self.coupling.to_dict(),
            "initial_logical_to_physical": list(self.initial_logical_to_physical),
            "pre_restore_logical_to_physical": list(
                self.pre_restore_logical_to_physical
            ),
            "final_logical_to_physical": list(self.final_logical_to_physical),
            "mapping_transitions": [
                item.to_dict() for item in self.mapping_transitions
            ],
            "instructions": [item.to_dict() for item in self.instructions],
            "topology_legalization_identity": self.topology_legalization_identity,
            "native_gate_legalization_identity": self.native_gate_legalization_identity,
            "schedule_identity": self.schedule_identity,
            "schedule_depth": self.schedule_depth,
            "maximum_parallel_width": self.maximum_parallel_width,
            "critical_path": list(self.critical_path),
        }

    @classmethod
    def from_dict(
        cls, payload: object, *, target_snapshot_id: str
    ) -> PhysicalPlanEvidence:
        values = _closed(payload, _PLAN_FIELDS, "physical plan evidence")
        coupling_value = values.pop("coupling")
        transitions = values.pop("mapping_transitions")
        instructions = values.pop("instructions")
        if not isinstance(transitions, (tuple, list)):
            raise TypeError("mapping_transitions must be an array")
        if not isinstance(instructions, (tuple, list)):
            raise TypeError("instructions must be an array")
        if len(transitions) > _MAX_RECORDS:
            raise ValueError("physical plan has too many mapping transitions")
        if len(instructions) > _MAX_RECORDS:
            raise ValueError("physical plan has too many instruction records")
        return cls(
            target_snapshot_id=target_snapshot_id,
            coupling=(
                None
                if coupling_value is None
                else CouplingEvidence.from_dict(coupling_value)
            ),
            mapping_transitions=tuple(
                MappingTransitionEvidence.from_dict(item) for item in transitions
            ),
            instructions=tuple(
                PhysicalInstructionEvidence.from_dict(item) for item in instructions
            ),
            **values,
        )


@dataclass(frozen=True)
class CompilationEvidenceBundle:
    """Strict serialized evidence joining compilation inputs, plan, and output."""

    producer: str
    source: Mapping[str, str | None]
    target: Mapping[str, str]
    physical_plan: PhysicalPlanEvidence
    output: Mapping[str, str]
    bundle_identity: str = ""
    version: str = COMPILATION_EVIDENCE_VERSION

    def __post_init__(self) -> None:
        if self.version != COMPILATION_EVIDENCE_VERSION:
            raise ValueError(
                f"unsupported compilation evidence version {self.version!r}"
            )
        producer = _bounded_string(self.producer, "compilation evidence producer")
        source = _closed(self.source, _SOURCE_FIELDS, "compilation source")
        target = _closed(self.target, _TARGET_FIELDS, "compilation target")
        output = _closed(self.output, _OUTPUT_FIELDS, "compilation output")
        for name, value in source.items():
            _sha256(value, f"source.{name}", optional=name == "binding_identity")
        for name, value in target.items():
            _sha256(value, f"target.{name}")
        for name, value in output.items():
            if name == "profile":
                _bounded_string(value, "output.profile")
            else:
                _sha256(value, f"output.{name}")
        if not isinstance(self.physical_plan, PhysicalPlanEvidence):
            raise TypeError("physical_plan must be PhysicalPlanEvidence")
        if (
            source["source_circuit_hash"] != self.physical_plan.source_circuit_hash
            or source["final_circuit_hash"] != self.physical_plan.physical_circuit_hash
            or target["snapshot_id"] != self.physical_plan.target_snapshot_id
        ):
            raise ValueError("compilation evidence lineage is inconsistent")
        object.__setattr__(self, "producer", producer)
        object.__setattr__(self, "source", MappingProxyType(dict(source)))
        object.__setattr__(self, "target", MappingProxyType(dict(target)))
        object.__setattr__(self, "output", MappingProxyType(dict(output)))
        expected_identity = hashlib.sha256(
            _canonical_bytes(self._identity_payload())
        ).hexdigest()
        if self.bundle_identity and self.bundle_identity != expected_identity:
            raise ValueError("bundle_identity does not match compilation evidence")
        object.__setattr__(self, "bundle_identity", expected_identity)
        if len(_canonical_bytes(self.to_dict())) > _MAX_BUNDLE_BYTES:
            raise ValueError("compilation evidence exceeds maximum UTF-8 bytes")

    def _identity_payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "version": self.version,
            "producer": self.producer,
            "source": dict(self.source),
            "target": dict(self.target),
            "physical_plan": self.physical_plan.to_dict(),
            "output": dict(self.output),
        }

    def to_dict(self) -> dict[str, object]:
        return {**self._identity_payload(), "bundle_identity": self.bundle_identity}

    def to_json(self) -> str:
        return _canonical_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: object) -> CompilationEvidenceBundle:
        values = _closed(payload, _TOP_LEVEL_FIELDS, "compilation evidence bundle")
        if values.pop("schema") != _SCHEMA:
            raise ValueError("invalid compilation evidence schema")
        target = _closed(values["target"], _TARGET_FIELDS, "compilation target")
        return cls(
            producer=values["producer"],
            version=values["version"],
            source=values["source"],
            target=target,
            physical_plan=PhysicalPlanEvidence.from_dict(
                values["physical_plan"],
                target_snapshot_id=target["snapshot_id"],
            ),
            output=values["output"],
            bundle_identity=values["bundle_identity"],
        )


PhysicalInstructionEvidence.__module__ = "flagquantum.core._compilation_evidence"
PhysicalPlanEvidence.__module__ = "flagquantum.core._compilation_evidence"
CompilationEvidenceBundle.__module__ = "flagquantum.core._compilation_evidence"
