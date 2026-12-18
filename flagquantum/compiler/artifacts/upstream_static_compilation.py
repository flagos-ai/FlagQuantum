"""Private CircuitIR adapter for the upstream Rust compiler."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cached_property
from importlib import import_module
from importlib.util import find_spec
from math import isfinite, pi, remainder, tau
from struct import Struct
from typing import Protocol, cast

from ...core._artifacts import ProgramArtifactV2
from ...core.ir.circuit import CircuitIR, Instruction, MeasurementNode
from ...core.operators.schema import OPERATOR_SCHEMAS, get_operator_schema
from ...core.target_capabilities import TargetCapabilitySnapshot
from ..formats.openqasm import emit_openqasm
from ..formats.target_emission import (
    EMISSION_PROFILES,
    TargetEmissionResult,
    _bind_emission,
)
from ..lowering.native_gate_legalization import (
    _native_descriptors,
    _supports_opcode,
    legalize_native_gates,
)
from ..lowering.operand_semantics import _native_hadamard, _reverse_cx_native_word
from ..lowering.operator_lowering import DEFAULT_LOWERING_REGISTRY
from ..lowering.target_legalization import (
    TargetLegalizationResult,
    _finalize_target_legalization,
)
from ..optimization.one_qubit_optimization import _scalar_angle
from ..topology.coupling import CouplingMap
from ..topology.directed_topology import DirectedCouplingMap
from ..topology.layout_restore import restore_swaps
from ..topology.link_error_rates import LinkErrorRates
from .artifact_compilation import ArtifactCompilationError, _read_bound_circuit_artifact
from .target_artifact import _build_verified_target_artifact
from .target_conformance import (
    TargetConformanceResult,
    _emit_and_verify_native_openqasm3,
    _parse_openqasm,
    _record_target_conformance,
)

_UNAVAILABLE_WIRES = "org.flagquantum.projected-unavailable-wires-v1"
_CZ_LINK_ERRORS = "org.flagquantum.projected-cz-link-errors-v1"
# Matches pack_device_word in the private Rust extension.
_DEVICE_GATE = Struct("<BIId")
_DEVICE_OPCODE = dict(zip(b"RZSXCP", ("rx", "rz", "sx", "x", "cx", "cz"), strict=True))
_UNITARY_PARAMETER_NAMES = {
    opcode: schema.parameters
    for opcode, schema in OPERATOR_SCHEMAS.items()
    if schema.unitary
}

_FeedbackAngle = float | tuple[int]
_FeedbackGate = tuple[
    tuple[str, tuple[int, ...], tuple[_FeedbackAngle, ...]], int | None
]
_FeedbackAssignment = tuple[tuple[int, ...], int, bool]
_FeedbackOperation = _FeedbackGate | _FeedbackAssignment
_FeedbackPredicate = tuple[tuple[tuple[int, bool], ...], ...]
_MatrixValues = list[list[complex]]
_FeedbackInputOperation = (
    _FeedbackOperation | tuple[tuple[int, ...], _MatrixValues] | tuple[int]
)
_FeedbackWord = list[tuple[_FeedbackPredicate | None, list[_FeedbackInputOperation]]]
_FeedbackInputWord = _FeedbackWord
_NativeBranchTrace = tuple[list[tuple[int, int]], list[int], list[tuple[int, int]]]


def _upstream_matrix_values(instruction: Instruction) -> _MatrixValues:
    import torch

    if instruction.params or not 1 <= len(instruction.wires) <= 2:
        raise ValueError(
            "upstream unitary requires one or two operands and no parameters"
        )
    dimension = 2 ** len(instruction.wires)
    try:
        tensor = torch.as_tensor(
            getattr(instruction.matrix, "tensor", instruction.matrix),
            dtype=torch.complex128,
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("invalid upstream unitary matrix") from error
    if tensor.shape != (dimension, dimension):
        raise ValueError("invalid upstream unitary shape")
    values = tensor.detach().tolist()
    return cast(_MatrixValues, values)


def _upstream_gate_operands(
    instruction: Instruction,
    remember_angle: Callable[[object], int] | None = None,
    scalar_angle: Callable[[object], float | None] | None = None,
) -> tuple[str, tuple[int, ...], tuple[_FeedbackAngle, ...]]:
    """Encode a unitary after its caller validates contextual metadata."""
    schema = OPERATOR_SCHEMAS.get(instruction.name) or get_operator_schema(
        instruction.name
    )
    if schema is None or not schema.unitary or instruction.matrix is not None:
        raise ArtifactCompilationError(
            f"unsupported upstream source instruction: {instruction.name}"
        )
    if len(instruction.wires) != schema.arity or len(instruction.params) != len(
        schema.parameters
    ):
        raise ArtifactCompilationError(
            f"invalid operands for upstream instruction: {instruction.name}"
        )
    if not schema.parameters:
        return schema.opcode, instruction.wires, ()
    angles: list[_FeedbackAngle] = []
    for name in schema.parameters:
        value = instruction.params.get(name)
        if scalar_angle is not None:
            angle = scalar_angle(value)
        else:
            angle = value if type(value) is float else _scalar_angle(value)
        if angle is None and remember_angle is not None and value is not None:
            angles.append((remember_angle(value),))
            continue
        if angle is None or not isfinite(angle):
            raise ArtifactCompilationError(
                "upstream compilation requires finite bound angles"
            )
        angles.append(angle)
    return schema.opcode, instruction.wires, tuple(angles)


class _NativePreparedTarget(Protocol):
    def compile_feedback(
        self,
        word: _FeedbackInputWord,
        logical_width: int,
        classical_width: int,
        seed: int,
        initial_layout: tuple[int, ...] | None = None,
    ) -> tuple[_FeedbackWord, list[int], list[int], list[_NativeBranchTrace]]: ...

    def compile_device_circuit(
        self,
        source: CircuitIR,
        schemas: dict[str, tuple[str, ...]],
        scalar_angle: Callable[[object], float | None],
        seed: int,
        initial_layout: tuple[int, ...] | None,
        matrix_values: Callable[[Instruction], _MatrixValues],
        *,
        prefer_entangling_depth: bool = False,
        verify_entangling_depth: bool = True,
        canonical_instructions: Sequence[Mapping[str, object]] | None = None,
    ) -> tuple[bytes, list[int], list[int], float]: ...


@dataclass(frozen=True)
class _UpstreamStaticCompilation:
    source_content_hash: str
    initial_layout: tuple[int, ...]
    final_layout: tuple[int, ...]
    upstream_global_phase: float
    legalization: TargetLegalizationResult
    emission: TargetEmissionResult
    conformance: TargetConformanceResult
    executable_artifact: ProgramArtifactV2
    restoration_global_phase: float = 0.0

    @property
    def program(self) -> CircuitIR:
        return self.legalization.program

    @property
    def global_phase(self) -> float:
        return self.upstream_global_phase + self.restoration_global_phase


@dataclass(frozen=True)
class _UpstreamSampleCompilation:
    """Physical gate word with logical-order reads for zero-state devices."""

    source_content_hash: str
    initial_layout: tuple[int, ...]
    final_layout: tuple[int, ...]
    upstream_global_phase: float
    legalization: TargetLegalizationResult
    openqasm: str

    @cached_property
    def device_evidence(self) -> tuple[TargetEmissionResult, TargetConformanceResult]:
        """Bind the ordinary emission records to the verified projected payload."""
        return self._evidence_from_replay(
            self.verify(self.openqasm, use_native_word=True)
        )

    def _evidence_from_replay(
        self,
        replay: CircuitIR,
    ) -> tuple[TargetEmissionResult, TargetConformanceResult]:
        emission = _bind_emission(
            self.legalization,
            EMISSION_PROFILES["openqasm-3.0"],
            self.openqasm,
            self.legalization.native_gate_legalization.source_content_hash,
        )
        return emission, _record_target_conformance(
            emission, replay, projected_readout=True
        )

    def verify(self, text: str, *, use_native_word: bool = False) -> CircuitIR:
        physical = self.legalization.program
        if (
            len(physical.measurements) != 1
            or physical.measurements[0].kind != "samples"
            or physical.measurements[0].wires != self.final_layout
        ):
            raise ArtifactCompilationError(
                "projected readout does not match the legalized program"
            )
        replay = _parse_openqasm(
            text,
            profile="openqasm-3.0",
            template=physical,
            result_wires=self.final_layout,
            expected_native=physical.instructions if use_native_word else None,
        )
        if replay.instructions != physical.instructions:
            raise ArtifactCompilationError("projected OpenQASM gates do not replay")
        return replay


def _validate_upstream_sample_source(source: CircuitIR) -> MeasurementNode:
    measurements = source.measurements
    if (
        source.observables
        or len(measurements) != 1
        or measurements[0].kind not in {"sample", "samples", "counts"}
    ):
        raise ArtifactCompilationError(
            "upstream sampling requires one computational-basis measurement"
        )
    measurement = measurements[0]
    metadata = measurement.metadata
    if metadata:
        kind = "counts" if measurement.kind == "counts" else "samples"
        name = metadata.get("name", metadata.get("fq_output_name"))
        if (
            set(metadata)
            - {"name", "fq_output_name", "fq_output_kind", "fq_output_index"}
            or metadata.get("fq_output_kind", kind) != kind
            or metadata.get("fq_output_index", 0) != 0
            or metadata.get("fq_output_name", name) != name
            or (name is not None and (not isinstance(name, str) or not name.strip()))
        ):
            raise ArtifactCompilationError("unsupported upstream sampling metadata")
    return measurement


def _upstream_sample_program(
    source: CircuitIR,
    physical_width: int,
    final_layout: tuple[int, ...],
    instructions: tuple[Instruction, ...],
) -> CircuitIR:
    return replace(
        source,
        n_wires=physical_width,
        shape=(
            source.shape if physical_width == source.n_wires else (2**physical_width,)
        ),
        instructions=instructions,
        measurements=(
            replace(
                source.measurements[0], kind="samples", wires=final_layout, metadata={}
            ),
        ),
    )


@dataclass(frozen=True, slots=True)
class _RestoredWord:
    """Hold the routed instructions separately until the final IR is built."""

    template: CircuitIR
    instructions: tuple[Instruction, ...]
    initial: tuple[int, ...]
    final: tuple[int, ...]
    phase: float
    restoration_phase: float = 0.0


@dataclass(frozen=True)
class _PreparedNativeTopology:
    """Own native compiler resources independently of provider qualification."""

    coupling: CouplingMap | DirectedCouplingMap
    weak_coupling: CouplingMap
    basis: tuple[str, ...]
    native: _NativePreparedTarget
    active_slots: tuple[int, ...] | None

    def _compile_restored_word(
        self,
        source: CircuitIR,
        *,
        seed: int,
        initial_layout: tuple[int, ...] | None,
        scalar_tail: list[Instruction] | None = None,
    ) -> _RestoredWord:
        """Return the target word on canonical logical slots and its scalar phase."""
        source = self._source_circuit(source)
        if self.active_slots is not None and not set(range(source.n_wires)).issubset(
            self.active_slots
        ):
            raise ArtifactCompilationError(
                "a canonical unitary slot is unavailable on the physical target"
            )
        word, initial, final, phase = self._compile_word(
            source, seed, initial_layout, restore=True, scalar_tail=scalar_tail
        )
        # Both layouts were validated by _compile_word. A full-width identity
        # needs neither workspace completion nor a restoration circuit.
        if source.n_wires == self.coupling.n_qubits and initial == final == tuple(
            range(source.n_wires)
        ):
            return _RestoredWord(source, tuple(word), initial, final, phase)
        physical, restore_phase = self._restore_layout_word(
            source, word, initial, final
        )
        return _RestoredWord(
            physical, physical.instructions, initial, final, phase, restore_phase
        )

    def _restore_layout_word(
        self,
        source: CircuitIR,
        word: Iterable[Instruction],
        initial: tuple[int, ...],
        final: tuple[int, ...],
    ) -> tuple[CircuitIR, float]:
        try:
            entry_layout = _complete_restorable_layout(initial, self.weak_coupling)
            exit_layout = _complete_restorable_layout(final, self.weak_coupling)
            entry_swaps = tuple(
                reversed(restore_swaps(entry_layout, self.weak_coupling))
            )
            exit_swaps = restore_swaps(exit_layout, self.weak_coupling)
        except ValueError as error:
            raise ArtifactCompilationError(str(error)) from error
        instructions, entry_phase = _restore_word_with_phase(
            self.coupling, self.basis, entry_swaps
        )
        exit_word, exit_phase = _restore_word_with_phase(
            self.coupling, self.basis, exit_swaps
        )
        instructions.extend(word)
        instructions.extend(exit_word)
        width = self.coupling.n_qubits
        shape = (
            source.shape if width == source.n_wires else (*source.shape[:-1], 2**width)
        )
        physical = replace(
            source, n_wires=width, shape=shape, instructions=tuple(instructions)
        )
        return physical, entry_phase + exit_phase

    def _source_circuit(self, source: CircuitIR | ProgramArtifactV2) -> CircuitIR:
        if isinstance(source, ProgramArtifactV2):
            source = _read_bound_circuit_artifact(source)
        if not isinstance(source, CircuitIR):
            raise TypeError(
                "upstream compilation requires a circuit or a circuit artifact"
            )
        if source.n_wires > self.coupling.n_qubits:
            raise ArtifactCompilationError(
                "logical width exceeds the upstream physical target"
            )
        return source

    def _compact_initial_layout(
        self, logical_width: int, initial_layout: tuple[int, ...] | None
    ) -> tuple[int, ...] | None:
        if initial_layout is not None and (
            not isinstance(initial_layout, tuple)
            or len(initial_layout) != logical_width
            or any(type(slot) is not int for slot in initial_layout)
        ):
            raise ArtifactCompilationError(
                "initial layout must assign each logical qubit an integer physical slot"
            )
        slots = self.active_slots
        native_layout = initial_layout
        if slots is not None:
            if logical_width > len(slots):
                raise ArtifactCompilationError(
                    "logical width exceeds the active physical target"
                )
            if initial_layout is not None:
                indices = {physical: compact for compact, physical in enumerate(slots)}
                try:
                    native_layout = tuple(indices[wire] for wire in initial_layout)
                except KeyError as error:
                    raise ArtifactCompilationError(
                        "initial layout selects an unavailable physical slot"
                    ) from error
        return native_layout

    @cached_property
    def _device_edges(self) -> frozenset[tuple[int, int]] | None:
        # Only the concrete immutable undirected map has symmetric edges.
        # Keep directed, remapped and large targets on their own validators.
        if (
            type(self.coupling) is not CouplingMap
            or self.active_slots is not None
            or self.coupling.n_qubits > 64
        ):
            return None
        return frozenset(
            edge for a, b in self.coupling.edges for edge in ((a, b), (b, a))
        )

    def _compile_word(
        self,
        source: CircuitIR,
        seed: int,
        initial_layout: tuple[int, ...] | None,
        *,
        restore: bool = False,
        scalar_tail: list[Instruction] | None = None,
        prefer_entangling_depth: bool = False,
        verify_entangling_depth: bool = True,
        canonical_instructions: Sequence[Mapping[str, object]] | None = None,
    ) -> tuple[list[Instruction], tuple[int, ...], tuple[int, ...], float]:
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("compiler seed must be an unsigned 64-bit integer")
        slots = self.active_slots
        native_layout = self._compact_initial_layout(source.n_wires, initial_layout)
        compile_word = self.native.compile_device_circuit
        if restore:
            compile_word = getattr(
                self.native, "compile_restored_device_circuit", compile_word
            )
        foldable = getattr(self.native, "compile_foldable_device_circuit", None)
        fold = (
            restore
            and scalar_tail is not None
            and slots is None
            and foldable is not None
            and find_spec("flagquantum.compiler._rust") is not None
        )
        if fold:
            compile_word = foldable
        try:
            gates, initial_slots, final_slots, phase = compile_word(
                source,
                _UNITARY_PARAMETER_NAMES,
                _scalar_angle,
                seed,
                native_layout,
                _upstream_matrix_values,
                prefer_entangling_depth=prefer_entangling_depth,
                verify_entangling_depth=verify_entangling_depth,
                canonical_instructions=canonical_instructions,
            )
            initial = (
                tuple(initial_slots)
                if slots is None
                else tuple(slots[index] for index in initial_slots)
            )
            final = (
                tuple(final_slots)
                if slots is None
                else tuple(slots[index] for index in final_slots)
            )
            if any(
                len(layout) != source.n_wires
                or len(set(layout)) != len(layout)
                or any(not 0 <= slot < self.coupling.n_qubits for slot in layout)
                for layout in (initial, final)
            ):
                raise ValueError(
                    "upstream compiler returned an invalid logical-to-physical layout"
                )
            if initial_layout is not None and initial != initial_layout:
                raise ValueError(
                    "upstream compiler changed the requested initial layout"
                )
        except (IndexError, OverflowError, RuntimeError, ValueError) as error:
            raise ArtifactCompilationError(str(error)) from error
        if not isfinite(phase):
            raise ArtifactCompilationError(
                "upstream compilation returned a nonfinite phase"
            )

        instructions = []
        if len(gates) % _DEVICE_GATE.size:
            raise ArtifactCompilationError(
                "upstream compiler emitted an incomplete gate"
            )
        edges = self._device_edges
        width = self.coupling.n_qubits
        basis = self.basis
        for tag, left, right, angle in _DEVICE_GATE.iter_unpack(gates):
            opcode = _DEVICE_OPCODE.get(tag)
            if opcode is None or opcode not in basis:
                raise ArtifactCompilationError(
                    "upstream compiler emitted an unsupported gate"
                )
            if slots is not None:
                left = slots[left]
            if opcode in ("cx", "cz"):
                if slots is not None:
                    right = slots[right]
                pair = (left, right)
                if not (
                    pair in edges
                    if edges is not None
                    else self.coupling.has_edge(left, right)
                ):
                    raise ArtifactCompilationError(
                        "upstream compiler emitted an unsupported edge"
                    )
                instructions.append(Instruction(opcode, pair))
            elif left >= width:
                raise ArtifactCompilationError(
                    "upstream compiler emitted an invalid physical slot"
                )
            elif opcode in ("rx", "rz"):
                instructions.append(Instruction(opcode, (left,), {"theta": angle}))
            else:
                instructions.append(Instruction(opcode, (left,)))
        if (
            fold
            and scalar_tail is not None
            and remainder(phase, tau)
            and initial == final == tuple(range(source.n_wires))
        ):
            from .._rust import phase_site

            site = phase_site(gates, source.n_wires)
            if site is not None:
                index, anchor = site
                # The suffix maps Z on the selected rotation to Z on the
                # anchor. P(2g) RZ(-2g) there is exp(ig) times identity.
                delta = 2 * remainder(phase, tau)
                rotation = instructions[index]
                instructions[index] = Instruction(
                    "rz", rotation.wires, {"theta": rotation.params["theta"] - delta}
                )
                scalar_tail.append(Instruction("phase", (anchor,), {"theta": delta}))
                phase = 0.0
        return instructions, initial, final, phase


@dataclass(frozen=True)
class _PreparedUpstreamCompiler(_PreparedNativeTopology):
    """Compile and verify artifacts against a qualified device snapshot."""

    snapshot: TargetCapabilitySnapshot
    evaluated_at: datetime | None

    def compile(
        self,
        source: CircuitIR | ProgramArtifactV2,
        *,
        producer: str,
        seed: int = 19,
        initial_layout: tuple[int, ...] | None = None,
    ) -> _UpstreamStaticCompilation:
        source = self._source_circuit(source)
        if source.n_wires != self.coupling.n_qubits:
            raise ArtifactCompilationError(
                "restored upstream compilation requires equal widths"
            )
        source_hash = source.content_hash
        legalization, initial, final, phase, restoration_phase = (
            self._compile_restored_unitary(
                source,
                seed=seed,
                initial_layout=initial_layout,
            )
        )
        emission, conformance = _emit_and_verify_native_openqasm3(
            legalization,
            fresh_circuit_hash=legalization.native_gate_legalization.source_content_hash,
        )
        executable = _build_verified_target_artifact(
            legalization,
            emission,
            conformance,
            producer=producer,
            physical_plan=None,
        )
        if (
            not isinstance(executable, ProgramArtifactV2)
            or source.content_hash != source_hash
        ):
            raise ArtifactCompilationError(
                "upstream compilation source or output changed"
            )
        return _UpstreamStaticCompilation(
            source_hash,
            initial,
            final,
            phase,
            legalization,
            emission,
            conformance,
            executable,
            restoration_global_phase=restoration_phase,
        )

    def _compile_restored_unitary(
        self,
        source: CircuitIR,
        *,
        seed: int = 19,
        initial_layout: tuple[int, ...] | None = None,
    ) -> tuple[
        TargetLegalizationResult, tuple[int, ...], tuple[int, ...], float, float
    ]:
        """Compile a restored word and verify its admission to the device."""
        routed = self._compile_restored_word(
            source, seed=seed, initial_layout=initial_layout
        )
        physical = routed.template
        if physical.instructions is not routed.instructions:
            physical = replace(physical, instructions=routed.instructions)
        return (
            self._legalize(physical),
            routed.initial,
            routed.final,
            routed.phase,
            routed.restoration_phase,
        )

    def compile_samples(
        self,
        source: CircuitIR | ProgramArtifactV2,
        *,
        seed: int = 19,
        initial_layout: tuple[int, ...] | None = None,
        prefer_entangling_depth: bool = True,
        verify_entangling_depth: bool = True,
    ) -> _UpstreamSampleCompilation:
        """Compile terminal samples for a device initialized to the all-zero state."""
        canonical_instructions = None
        if type(source) is ProgramArtifactV2:
            from .upstream_sample_artifact import _canonical_sample_source

            canonical = _canonical_sample_source(source)
            if canonical is not None:
                header, source_hash, canonical_instructions = canonical
                source = header
        source = self._source_circuit(source)
        _validate_upstream_sample_source(source)
        if canonical_instructions is None:
            source_hash = source.content_hash
        instructions, initial, final, phase = self._compile_word(
            source,
            seed,
            initial_layout,
            prefer_entangling_depth=prefer_entangling_depth,
            verify_entangling_depth=verify_entangling_depth,
            canonical_instructions=canonical_instructions,
        )
        physical = _upstream_sample_program(
            source,
            self.coupling.n_qubits,
            final,
            tuple(instructions),
        )
        legalization = self._legalize(physical)
        text = emit_openqasm(physical, version=3.0, result_qubits=final)
        result = _UpstreamSampleCompilation(
            source_hash, initial, final, phase, legalization, text
        )
        # The device record and the sample receipt share the same strict parse.
        _ = result.device_evidence
        if canonical_instructions is None and source.content_hash != source_hash:
            raise ArtifactCompilationError("upstream compilation source changed")
        return result

    def _legalize(self, output: CircuitIR) -> TargetLegalizationResult:
        return _legalize_upstream_output(output, self.snapshot, self.evaluated_at)


def _legalize_upstream_output(
    output: CircuitIR,
    snapshot: TargetCapabilitySnapshot,
    evaluated_at: datetime | None,
) -> TargetLegalizationResult:
    native = legalize_native_gates(output, snapshot=snapshot, evaluated_at=evaluated_at)
    if native.program is not output:
        raise ArtifactCompilationError("upstream output is outside the target gate set")
    return _finalize_target_legalization(
        output,
        backend="qasm",
        snapshot=snapshot,
        registry=DEFAULT_LOWERING_REGISTRY,
        evaluated_at=evaluated_at,
        max_schedule_depth=None,
        topology_legalization=None,
        native_gate_legalization=native,
        fresh_circuit_hash=native.source_content_hash,
    )


def _restore_word(
    coupling: CouplingMap | DirectedCouplingMap,
    basis: tuple[str, ...],
    swaps: tuple[tuple[int, int], ...],
) -> list[Instruction]:
    return _restore_word_with_phase(coupling, basis, swaps)[0]


def _complete_restorable_layout(
    layout: tuple[int, ...], coupling: CouplingMap
) -> tuple[int, ...]:
    """Pair unused workspace slots in the same connected component."""
    width = coupling.n_qubits
    if len(layout) == width:
        return layout

    components: dict[int, int] = {}
    for root in range(width):
        if root in components:
            continue
        components[root] = root
        pending = [root]
        while pending:
            for neighbor in coupling.neighbors(pending.pop()):
                if neighbor not in components:
                    components[neighbor] = root
                    pending.append(neighbor)
    if any(components[wire] != components[slot] for wire, slot in enumerate(layout)):
        raise ValueError("logical layout crosses disconnected target components")
    spare: dict[int, deque[int]] = {root: deque() for root in set(components.values())}
    placed = set(layout)
    for slot in range(width):
        if slot not in placed:
            spare[components[slot]].append(slot)
    return layout + tuple(
        spare[components[wire]].popleft() for wire in range(len(layout), width)
    )


def _restore_word_with_phase(
    coupling: CouplingMap | DirectedCouplingMap,
    basis: tuple[str, ...],
    swaps: tuple[tuple[int, int], ...],
) -> tuple[list[Instruction], float]:
    """Return the native restoration word and the phase correcting its operator."""
    instructions = []
    phase_quarter_turns = 0
    pulse = "sx" in basis
    if swaps and not pulse and "cx" not in basis and "cz" in basis and "rx" in basis:
        from importlib.util import find_spec

        from ..topology._pipeline_selection import _has_upstream_compiler

        if (
            not _has_upstream_compiler()
            and find_spec("flagquantum.compiler._rust") is not None
        ):
            from .._rust import cz_swap

            # The compact word corrects its own phase with a full RX turn.
            for left, right in swaps:
                for opcode, a, b, theta in cz_swap(left, right):
                    instructions.append(
                        Instruction("rx", (a,), {"theta": theta})
                        if opcode == 0
                        else Instruction("cz", (a, b))
                    )
            return instructions, 0.0
    for left, right in swaps:
        for control, target in ((left, right), (right, left), (left, right)):
            if "cx" not in basis:
                hadamard = _native_hadamard(target, pulse=pulse)
                instructions.extend(hadamard)
                instructions.append(Instruction("cz", (control, target)))
                instructions.extend(hadamard)
                # Each Hadamard has phase -pi/4 with SX and -pi/2 with RX.
                phase_quarter_turns += 1 if pulse else 2
            elif coupling.has_edge(control, target):
                instructions.append(Instruction("cx", (control, target)))
            else:
                if not coupling.has_edge(target, control):
                    raise ArtifactCompilationError(
                        "restore SWAP has no physical CX edge"
                    )
                instructions.extend(
                    _reverse_cx_native_word(control, target, pulse=pulse)
                )
                # The four Hadamards contribute a phase of -pi for SX and -2pi for RX.
                phase_quarter_turns += 2 if pulse else 4
    return instructions, (phase_quarter_turns % 4) * (pi / 2)


def _upstream_target_basis(
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    evaluated_at: datetime | None,
) -> tuple[str, ...]:
    if not isinstance(coupling, (CouplingMap, DirectedCouplingMap)):
        raise TypeError("upstream compilation requires a coupling map")
    descriptors = _native_descriptors(snapshot, evaluated_at=evaluated_at)
    # Select one rotation and one entangling family for deterministic replay.
    # A directed map declares CX links and does not describe CZ support.
    rotation = "sx" if _supports_opcode(descriptors, "sx") else "rx"
    entangler = (
        "cz"
        if isinstance(coupling, CouplingMap) and _supports_opcode(descriptors, "cz")
        else "cx"
    )
    required = {"rz", rotation, entangler}
    if all(_supports_opcode(descriptors, opcode) for opcode in required):
        if _supports_opcode(descriptors, "x"):
            required.add("x")
        return tuple(opcode for opcode in _DEVICE_OPCODE.values() if opcode in required)
    raise ArtifactCompilationError("unsupported upstream compiler target basis")


def _snapshot_cz_link_errors(
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    basis: tuple[str, ...],
) -> tuple[tuple[int, int, float], ...] | None:
    if _CZ_LINK_ERRORS not in snapshot.extensions:
        return None
    entries = snapshot.extensions[_CZ_LINK_ERRORS]
    if (
        not isinstance(coupling, CouplingMap)
        or "cz" not in basis
        or not isinstance(entries, tuple)
        or any(not isinstance(entry, tuple) or len(entry) != 3 for entry in entries)
        or tuple(entry[:2] for entry in entries) != coupling.edges
        or any(
            type(left) is not int
            or type(right) is not int
            or type(value) not in (int, float)
            or not 0 <= value <= 1
            for left, right, value in entries
        )
    ):
        raise ArtifactCompilationError("invalid target CZ link calibration")
    return tuple((left, right, float(value)) for left, right, value in entries)


def _prepare_upstream_compiler(
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    evaluated_at: datetime | None = None,
    feedback: bool = False,
) -> _PreparedUpstreamCompiler:
    """Select the target basis and construct its native compiler resources once."""
    basis = _upstream_target_basis(snapshot, coupling, evaluated_at)
    unavailable = snapshot.extensions.get(_UNAVAILABLE_WIRES, ())
    if (
        not isinstance(unavailable, tuple)
        or any(
            type(wire) is not int or not 0 <= wire < coupling.n_qubits
            for wire in unavailable
        )
        or tuple(sorted(set(unavailable))) != unavailable
    ):
        raise ArtifactCompilationError(
            "invalid unavailable physical slots in target snapshot"
        )
    weak, native, slots = _native_topology_resources(
        coupling,
        basis,
        unavailable=unavailable,
        feedback=feedback,
        link_errors=_snapshot_cz_link_errors(snapshot, coupling, basis),
    )
    return _PreparedUpstreamCompiler(
        coupling, weak, basis, native, slots, snapshot, evaluated_at
    )


def _prepare_native_topology(
    topology: CouplingMap | DirectedCouplingMap | LinkErrorRates,
    basis: tuple[str, ...],
    *,
    feedback: bool = False,
    optimization_level: int = 2,
) -> _PreparedNativeTopology:
    """Prepare the same native chain for an explicitly specified offline target."""
    rates = topology if isinstance(topology, LinkErrorRates) else None
    coupling = rates.device if rates is not None else topology
    if not isinstance(coupling, (CouplingMap, DirectedCouplingMap)):
        raise TypeError("native topology requires a coupling map or link error rates")
    names = set(basis)
    entanglers = names & {"cx", "cz"}
    rotations = names & {"rx", "sx"}
    if (
        len(names) != len(basis)
        or len(entanglers) != 1
        or len(rotations) != 1
        or "rz" not in names
        or names - set(_DEVICE_OPCODE.values())
        or (isinstance(coupling, DirectedCouplingMap) and "cx" not in names)
    ):
        raise ArtifactCompilationError("unsupported upstream compiler target basis")
    canonical = tuple(opcode for opcode in _DEVICE_OPCODE.values() if opcode in names)
    weak, native, slots = _native_topology_resources(
        coupling,
        canonical,
        feedback=feedback,
        link_errors=None if rates is None else rates.link_errors,
        optimization_level=optimization_level,
    )
    return _PreparedNativeTopology(coupling, weak, canonical, native, slots)


def _native_topology_resources(
    coupling: CouplingMap | DirectedCouplingMap,
    basis: tuple[str, ...],
    *,
    unavailable: tuple[int, ...] = (),
    feedback: bool = False,
    link_errors: tuple[tuple[int, int, float], ...] | None = None,
    optimization_level: int = 2,
) -> tuple[CouplingMap, _NativePreparedTarget, tuple[int, ...] | None]:
    directed = isinstance(coupling, DirectedCouplingMap)
    weak = (
        CouplingMap(coupling.n_qubits, coupling.edges)
        if isinstance(coupling, DirectedCouplingMap)
        else coupling
    )
    edges = (
        coupling.edges
        if directed
        else tuple(
            direction
            for left, right in coupling.edges
            for direction in ((left, right), (right, left))
        )
    )
    error_probabilities = None
    if link_errors is not None:
        rates = {(left, right): rate for left, right, rate in link_errors}
        error_probabilities = tuple(
            rates[min(left, right), max(left, right)] for left, right in edges
        )
    slots = None
    width = coupling.n_qubits
    if unavailable:
        disabled = frozenset(unavailable)
        slots = tuple(wire for wire in range(width) if wire not in disabled)
        indices = {physical: compact for compact, physical in enumerate(slots)}
        if not slots or any(not disabled.isdisjoint(edge) for edge in edges):
            raise ArtifactCompilationError(
                "target topology disagrees with the unavailable physical slots"
            )
        edges = tuple((indices[left], indices[right]) for left, right in edges)
        width = len(slots)
    from ..topology._pipeline_selection import _has_upstream_compiler

    if not _has_upstream_compiler():
        from .local_target import LocalTarget

        return (
            weak,
            LocalTarget(
                width,
                edges,
                basis,
                link_errors=error_probabilities,
                optimization_level=optimization_level,
            ),
            slots,
        )
    extension = import_module("flagquantum.compiler._native_compiler")
    native = extension.PreparedTarget(
        width,
        edges,
        basis,
        feedback,
        link_errors=error_probabilities,
        optimization_level=optimization_level,
    )
    return weak, native, slots
