"""Constrained synthesis workflow composing Compiler and checked Runtime APIs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from os import PathLike
from types import MappingProxyType
from typing import Literal, overload
from typing import get_type_hints as _class_type_hints

from flagquantum.compiler import estimate_resources
from flagquantum.compiler.construction import program_types
from flagquantum.compiler.construction.codegen.arithmetic import ArithmeticCandidate
from flagquantum.compiler.construction.program_types import (
    Const as Const,
)
from flagquantum.compiler.construction.program_types import (
    Output as Output,
)
from flagquantum.compiler.construction.program_types import (
    QArray as QArray,
)
from flagquantum.compiler.construction.program_types import (
    QBit as QBit,
)
from flagquantum.compiler.construction.program_types import (
    QNum as QNum,
)
from flagquantum.compiler.construction.program_types import (
    adjoint as adjoint,
)
from flagquantum.compiler.construction.program_types import (
    allocate as allocate,
)
from flagquantum.compiler.construction.program_types import (
    apply as apply,
)
from flagquantum.compiler.construction.program_types import (
    hadamard_transform as hadamard_transform,
)
from flagquantum.compiler.construction.program_types import (
    phase as phase,
)
from flagquantum.compiler.construction.program_types import (
    within as within,
)
from flagquantum.compiler.construction.scheduling.selection import (
    Constraints,
    ConstructionBudget,
    Selection,
    select_arithmetic,
)
from flagquantum.compiler.construction.scheduling.target import Target
from flagquantum.compiler.construction.verification.constraints import CircuitLimits
from flagquantum.compiler.construction.verification.profile import uint_type
from flagquantum.compiler.construction.verification.register_profile import (
    register_ports,
)
from flagquantum.compiler.frontends.python.python import (
    Definition,
    _QuantumFunction,
    capture_named,
)
from flagquantum.compiler.frontends.python.python import qfunc as qfunc
from flagquantum.compiler.frontends.structured.verifier import (
    Diagnostic,
    HybridVerificationError,
)
from flagquantum.compiler.lowering.basis_conversion import require_basis
from flagquantum.compiler.synthesis.programs.preparation import (
    prepare_inputs as _prepare_inputs,
)
from flagquantum.compiler.topology.coupling import CouplingMap
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.errors import PlanningError
from flagquantum.runtime.execution_plan import ExecutionPlan
from flagquantum.runtime.options import ExecutionOptions
from flagquantum.runtime.planner.synthesis import (
    CheckedExecution,
    _inspect_execution_with_resources,
    _ValidatedProgram,
)
from flagquantum.runtime.results import ExecutionResult
from flagquantum.runtime.results.readout import Distribution
from flagquantum.runtime.results.readout import probabilities as _probabilities
from flagquantum.synth._numeric_readout import decode_numeric_distribution

# Preserve the Qmod spelling for the captured Python operations.
qft = program_types.qft
qct_type2 = program_types.qct_type2
qst_type2 = program_types.qst_type2
qct_qst_type2 = program_types.qct_qst_type2
qct_qst_type1 = program_types.qct_qst_type1
unitary = program_types.unitary
modular_exp = program_types.modular_exp
suzuki_trotter = program_types.suzuki_trotter
qdrift = program_types.qdrift
H = program_types.h
S = program_types.s
CX = program_types.cx
SWAP = program_types.swap
CRX = program_types.crx
R = program_types.r
U = program_types.u
control = program_types.control
prepare_uniform_interval_state = program_types.prepare_uniform_interval_state
X = program_types.x
RX = program_types.rx
RZ = program_types.rz
PHASE = program_types.phase_gate
RZZ = program_types.rzz
prepare_bell_state = program_types.prepare_bell_state
prepare_ghz_state = program_types.prepare_ghz_state
prepare_amplitudes = program_types.prepare_amplitudes
prepare_state = program_types.prepare_state
inplace_prepare_amplitudes = program_types.inplace_prepare_amplitudes
inplace_prepare_state = program_types.inplace_prepare_state
RESET = program_types.reset
drop = program_types.drop
qpe = program_types.qpe
select_rotation = program_types.select_rotation
min = program_types.minimum
max = program_types.maximum
quantize = program_types.quantize

__all__ = (
    "ConstructionBudget",
    "InputState",
    "Program",
    "SynthesisError",
    "UInt",
    "qfunc",
    "synthesize",
    "Output",
    "Const",
    "QNum",
    "QBit",
    "allocate",
    "hadamard_transform",
    "phase",
    "within",
    "apply",
    "adjoint",
    "CX",
    "SWAP",
    "CRX",
    "R",
    "U",
    "prepare_uniform_interval_state",
    "control",
    "X",
    "RZ",
    "PHASE",
    "RZZ",
    "prepare_bell_state",
    "prepare_ghz_state",
    "prepare_amplitudes",
    "prepare_state",
    "inplace_prepare_amplitudes",
    "inplace_prepare_state",
    "drop",
    "qpe",
    "select_rotation",
    "QArray",
    "H",
    "S",
    "RX",
    "qft",
    "qct_type2",
    "qst_type2",
    "qct_qst_type2",
    "qct_qst_type1",
    "unitary",
    "modular_exp",
    "suzuki_trotter",
    "qdrift",
    "min",
    "max",
    "RESET",
    "quantize",
)


@dataclass(frozen=True)
class UInt:
    """Unsigned basis domain; width is structural and is not differentiable."""

    width: int

    def __post_init__(self) -> None:
        if type(self.width) is not int:
            raise TypeError("UInt width must be a plain Python integer")
        uint_type(self.width)
        if self.width > 256:
            raise ValueError("UInt exceeds the 256-bit construction safety cap")


@dataclass(frozen=True)
class InputState:
    """Preparation description, not an uploaded unknown quantum state."""

    kind: Literal["basis", "uniform"]
    values: Mapping[str, int]

    @classmethod
    def basis(cls, **values: int) -> InputState:
        return cls("basis", MappingProxyType(dict(values)))

    @classmethod
    def uniform(cls) -> InputState:
        return cls("uniform", MappingProxyType({}))


class SynthesisError(HybridVerificationError):
    """A failed finite search, including checked rows and executable repairs."""

    def __init__(self, selection: Selection) -> None:
        self.selection = selection
        self.repairs = tuple(
            MappingProxyType(
                {
                    "max_qubits": repair.constraints.limits.max_qubits,
                    "max_operations": repair.constraints.limits.max_operations,
                    "max_depth": repair.constraints.limits.max_depth,
                    "max_workspace": repair.constraints.max_workspace,
                }
            )
            for repair in selection.recoveries
        )
        super().__init__(
            (
                *selection.diagnostics,
                *(d for row in selection.rows for d in row.diagnostics),
                *(
                    Diagnostic(
                        "synthesis.recovery",
                        f"retry one checked candidate with {dict(repair)}; not a global lower bound",
                    )
                    for repair in self.repairs
                ),
            )
        )


@dataclass(frozen=True)
class Program:
    """One synthesis product; run execution, then read declared logical names."""

    circuit: CircuitIR = field(repr=False)
    arithmetic: CircuitIR = field(repr=False)
    report: Mapping[str, object]
    registers: Mapping[str, tuple[int, ...]]
    selection: Selection = field(repr=False)
    _checked: CheckedExecution = field(repr=False)

    def _validate(self) -> _ValidatedProgram:
        row = self.selection.selected
        if row is None or row.target is None:
            raise ValueError("synthesis has no selected target")
        try:
            row.target.validate()
        except ValueError as error:
            raise ValueError(
                "the synthesis circuit changed; synthesize again before reading or execution"
            ) from error
        # The target validation above already hashed its submitted object.
        # A separately supplied circuit still needs a full content comparison.
        if (
            self.circuit is not row.target.submitted
            and self.circuit.content_hash != row.target.submitted.content_hash
        ):
            raise ValueError("the synthesis circuit changed; synthesize again")
        if dict(self.registers) != dict(self.selection.registers):
            raise ValueError("logical registers changed; synthesize again")
        physical = {
            name: tuple(row.target.layout.physical_of(q) for q in ports)
            for name, ports in self.registers.items()
        }
        if (
            physical != dict(self._checked.registers)
            or self._checked.coupling != row.target.coupling
        ):
            raise ValueError(
                "execution layout or named ports differ from the selected target"
            )
        validated, resources = self._checked._inspect()
        actual = validated.circuit
        expected = replace(
            row.target.executable,
            dtype=validated.precision,
            metadata={
                key: value
                for key, value in row.target.executable.metadata.items()
                if key != "runtime_config"
            },
        )
        if self._checked.plan.state_mode == "density_matrix":
            from flagquantum.compiler.pipeline import schedule_layers

            def canonicalize(ir: CircuitIR) -> CircuitIR:
                return replace(
                    ir,
                    instructions=tuple(
                        op for layer in schedule_layers(ir) for op in layer
                    ),
                    metadata={
                        key: value
                        for key, value in ir.metadata.items()
                        if key != "runtime_config"
                    },
                )

            actual, expected = canonicalize(actual), canonicalize(expected)
            validated = replace(validated, circuit=actual)
        if actual.content_hash != expected.content_hash:
            raise ValueError(
                "execution identity differs from the selected Compiler product"
            )
        if (
            self._checked.limits != self.selection.constraints.limits
            or self._checked.basis != self.selection.target.basis
        ):
            raise ValueError("execution constraints or basis changed; synthesize again")
        if self.selection.constraints.violations(
            resources,
            row.arithmetic.peak_workspace if row.arithmetic is not None else 0,
        ):
            raise ValueError(
                "selected candidate no longer satisfies synthesis constraints"
            )

        return validated

    @property
    def execution(self) -> ExecutionPlan:
        """Existing checked plan for fq.run; accessing it performs no planning."""
        self._validate()
        return self._checked.plan

    def to_device(
        self,
        device: Literal["cpu", "cuda", "flagos"],
        *,
        precision: Literal["complex64", "complex128"] | None = None,
    ) -> Program:
        """Bind the selected statevector circuit to one device without fallback."""
        current = self.execution
        if device not in ("cpu", "cuda", "flagos"):
            raise ValueError("expected cpu, cuda or flagos")
        destination = "cpu" if device == "cpu" else f"{device}:0"
        if precision is None:
            precision = (
                "complex64" if current.precision == "complex64" else "complex128"
            )
        if precision not in ("complex64", "complex128"):
            raise ValueError("expected complex64 or complex128")
        if current.device == destination and current.precision == precision:
            return self
        if current.state_mode != "statevector":
            raise ValueError("accelerator binding requires an exact statevector")
        limit = self.report["memory_limit_bytes"]
        origin = self.report["memory_limit_origin"]
        if limit is not None and type(limit) is not int:
            raise ValueError("invalid synthesis memory limit")
        if origin not in ("explicit", "profile_default"):
            raise ValueError("invalid synthesis memory limit origin")
        return _complete(
            self.selection,
            self.report,
            device=destination,
            precision=precision,
            memory_limit_bytes=limit,
            memory_limit_origin=(
                "explicit" if origin == "explicit" else "profile_default"
            ),
            numeric_formats=self._checked.numeric_formats,
        )

    def sparse_probabilities(
        self,
        *,
        registers: Sequence[str] = ("result",),
        max_support: int = 65536,
        max_keys: int = 65536,
    ) -> Distribution:
        """Execute a checked sparse circuit, including phase and interference.

        No dense state is produced. Unsupported circuits fail before execution.
        Register values are raw unsigned bit patterns in declared order.
        """
        from flagquantum.runtime.results.readout import _sparse_probabilities

        program = self._validate()
        return _sparse_probabilities(
            self._checked,
            program,
            registers=registers,
            max_support=max_support,
            max_keys=max_keys,
        )

    def auto_probabilities(
        self,
        *,
        registers: Sequence[str] = ("result",),
        max_dense_bytes: int = 16 << 20,
        max_support: int = 65536,
        max_keys: int = 65536,
    ) -> Distribution:
        """Execute once using a bounded sparse or dense statevector route."""
        from flagquantum._api import run
        from flagquantum.runtime.results.readout import (
            _prefer_sparse,
            _sparse_probabilities,
        )

        program = self._validate()
        if _prefer_sparse(
            self._checked,
            program,
            registers,
            max_dense_bytes=max_dense_bytes,
            max_support=max_support,
            max_keys=max_keys,
        ):
            return _sparse_probabilities(
                self._checked,
                program,
                registers=registers,
                max_support=max_support,
                max_keys=max_keys,
            )
        width = self.circuit.n_wires
        return self.probabilities(
            run(self),
            registers=registers,
            max_keys=max_keys,
            max_bits=width,
            max_amplitudes=1 << width,
            threshold=0.0,
        )

    def probabilities(
        self,
        result: ExecutionResult,
        *,
        registers: Sequence[str] = ("result",),
        max_bits: int = 16,
        max_keys: int = 65536,
        max_amplitudes: int = 1 << 22,
        threshold: float = 1e-14,
    ) -> Distribution:
        """Read a bounded exact named marginal without execution or replanning."""
        self._validate()
        return _probabilities(
            result,
            checked=self._checked,
            registers=registers,
            max_bits=max_bits,
            max_keys=max_keys,
            max_amplitudes=max_amplitudes,
            threshold=threshold,
        )

    def numeric_probabilities(
        self,
        result: ExecutionResult,
        *,
        registers: Sequence[str] = ("result",),
        max_bits: int = 16,
        max_keys: int = 65536,
        max_amplitudes: int = 1 << 22,
        threshold: float = 1e-14,
    ) -> Mapping[tuple[Fraction, ...], float]:
        """Read exact signed/scaled values from verified native declarations.

        Raw words remain available through probabilities. Older/source-adapter
        products without native numeric declarations refuse decoded reading.

        Examples:
            >>> values = program.numeric_probabilities(result)  # doctest: +SKIP
            >>> dict(values)  # doctest: +SKIP
            {(Fraction(1, 2),): 1.0}
        """
        self._validate()
        formats = {
            name: (signed, fraction)
            for name, signed, fraction in self._checked.numeric_formats
        }
        if not formats or any(name not in formats for name in registers):
            raise ValueError(
                "numeric reading requires verified native numeric declarations for every selected register"
            )
        raw = _probabilities(
            result,
            checked=self._checked,
            registers=registers,
            max_bits=max_bits,
            max_keys=max_keys,
            max_amplitudes=max_amplitudes,
            threshold=threshold,
        )
        return decode_numeric_distribution(raw, registers, formats, self.registers)


_DEFAULT_BUDGET = ConstructionBudget()
_LINE_BASIS = ("x", "h", "s", "sdg", "t", "tdg", "ry", "rz", "cx", "u3", "swap")


def _target(
    position: int,
    budget: ConstructionBudget,
    basis: tuple[str, ...] | None,
    topology: Literal["line"] | None,
) -> Target:
    return Target(
        basis=basis,
        couplings=(
            tuple(CouplingMap.line(n) for n in range(position, budget.qubits + 1))
            if topology == "line"
            else ()
        ),
        optimize=topology is None,
        restore_layout=topology is None,
    )


@overload
def synthesize(
    function: Definition,
    *,
    inputs: Mapping[str, UInt],
    input_state: InputState | None = None,
    constants: Mapping[str, int] | None = None,
    functions: Sequence[Definition] = (),
    max_qubits: int | None = 256,
    max_operations: int | None = 100_000,
    max_depth: int | None = None,
    max_workspace: int | None = None,
    construction_budget: ConstructionBudget = _DEFAULT_BUDGET,
    objective: Literal["width", "depth"] = "width",
    basis: Iterable[str] | None = None,
    topology: Literal["line"] | None = None,
    preparation: CircuitIR | None = None,
    preparation_map: Mapping[str, Sequence[int]] | None = None,
    source_format: None = None,
    source_name: None = None,
    source_version: None = None,
    classical_inputs: Mapping[str, float | Sequence[float]] | None = None,
    memory_limit_bytes: int | None = None,
    output_mode: Literal["value"] = "value",
) -> Program: ...


@overload
def synthesize(
    function: Definition,
    *,
    inputs: Mapping[str, UInt],
    input_state: InputState | None = None,
    constants: Mapping[str, int] | None = None,
    functions: Sequence[Definition] = (),
    max_qubits: int | None = 256,
    max_operations: int | None = 100_000,
    max_depth: int | None = None,
    max_workspace: int | None = None,
    construction_budget: ConstructionBudget = _DEFAULT_BUDGET,
    objective: Literal["width", "depth"] = "width",
    basis: None = None,
    topology: None = None,
    preparation: CircuitIR | None = None,
    preparation_map: Mapping[str, Sequence[int]] | None = None,
    source_format: None = None,
    source_name: None = None,
    source_version: None = None,
    classical_inputs: Mapping[str, float | Sequence[float]] | None = None,
    memory_limit_bytes: int | None = None,
    output_mode: Literal["phase"],
) -> Program: ...


@overload
def synthesize(
    function: str,
    *,
    inputs: None = None,
    input_state: None = None,
    constants: None = None,
    functions: tuple[()] = (),
    max_qubits: int | None = 256,
    max_operations: int | None = 100_000,
    max_depth: int | None = None,
    max_workspace: int | None = None,
    construction_budget: ConstructionBudget = _DEFAULT_BUDGET,
    objective: Literal["width", "depth"] = "width",
    basis: Iterable[str] | None = None,
    topology: Literal["line"] | None = None,
    preparation: None = None,
    preparation_map: None = None,
    source_format: Literal["qmod"],
    source_name: str | None = None,
    source_version: str | None = None,
    classical_inputs: Mapping[str, float | Sequence[float]] | None = None,
    memory_limit_bytes: int | None = None,
    output_mode: Literal["value"] = "value",
) -> Program: ...


@overload
def synthesize(
    function: PathLike[str],
    *,
    inputs: None = None,
    input_state: None = None,
    constants: None = None,
    functions: tuple[()] = (),
    max_qubits: int | None = 256,
    max_operations: int | None = 100_000,
    max_depth: int | None = None,
    max_workspace: int | None = None,
    construction_budget: ConstructionBudget = _DEFAULT_BUDGET,
    objective: Literal["width", "depth"] = "width",
    basis: Iterable[str] | None = None,
    topology: Literal["line"] | None = None,
    preparation: None = None,
    preparation_map: None = None,
    source_format: Literal["qmod"] | None = None,
    source_name: None = None,
    source_version: str | None = None,
    classical_inputs: Mapping[str, float | Sequence[float]] | None = None,
    memory_limit_bytes: int | None = None,
    output_mode: Literal["value"] = "value",
) -> Program: ...


@overload
def synthesize(
    function: _QuantumFunction,
    *,
    inputs: None = None,
    input_state: None = None,
    constants: None = None,
    functions: tuple[()] = (),
    max_qubits: int | None = 256,
    max_operations: int | None = 100_000,
    max_depth: int | None = None,
    max_workspace: int | None = None,
    construction_budget: ConstructionBudget = _DEFAULT_BUDGET,
    objective: Literal["width", "depth"] = "width",
    basis: Iterable[str] | None = None,
    topology: Literal["line"] | None = None,
    preparation: None = None,
    preparation_map: None = None,
    source_format: None = None,
    source_name: None = None,
    source_version: None = None,
    classical_inputs: Mapping[str, float | Sequence[float]] | None = None,
    memory_limit_bytes: int | None = None,
    output_mode: Literal["value"] = "value",
) -> Program: ...


def synthesize(
    function: Definition | str | PathLike[str],
    *,
    inputs: Mapping[str, UInt] | None = None,
    input_state: InputState | None = None,
    constants: Mapping[str, int] | None = None,
    functions: Sequence[Definition] = (),
    max_qubits: int | None = 256,
    max_operations: int | None = 100_000,
    max_depth: int | None = None,
    max_workspace: int | None = None,
    construction_budget: ConstructionBudget = _DEFAULT_BUDGET,
    objective: Literal["width", "depth"] = "width",
    basis: Iterable[str] | None = None,
    topology: Literal["line"] | None = None,
    preparation: CircuitIR | None = None,
    preparation_map: Mapping[str, Sequence[int]] | None = None,
    source_format: Literal["qmod"] | None = None,
    source_name: str | None = None,
    source_version: str | None = None,
    classical_inputs: Mapping[str, float | Sequence[float]] | None = None,
    memory_limit_bytes: int | None = None,
    output_mode: Literal["value", "phase"] = "value",
) -> Program:
    """Synthesize high-level unsigned arithmetic for exact local CPU execution.

    Final ceilings are distinct from construction_budget. Synthesis plans once
    but never executes. Pass the resulting Program to fq.run, then read actual
    probabilities by declared names. The initial source-retaining Python profile
    and target support are documented in flagquantum.synth/README.md.

    PathLike[str] accepts local .qmod files; strings require source_format="qmod"
    and are always source text. Native source declares its own preparation and
    output names. Its default planned-state buffer ceiling is 512 MiB; explicit
    memory_limit_bytes applies to both source profiles. This is not a process
    peak-memory limit. Scalar Python retains its existing memory behavior.
    A typed qfunc root owns Output ports and in-program preparation, reusing the
    same register workflow and 512 MiB default state-buffer ceiling. Omit scalar
    inputs/state/constants/functions/preparation for that profile. classical_inputs
    binds finite scalar and one-dimensional real-array parameters at synthesis
    time for typed qfunc and Qmod sources; it is not a runtime tensor input.

    output_mode="value" preserves the reversible XOR result. "phase" accepts
    only a one-bit Python return on logical CPU targets (basis/topology=None):
    it multiplies each input amplitude by (-1)**predicate and cleans workspace.
    Preparation stays outside that oracle. No result register is exported in
    phase mode; read inputs with explicit register names. Uniform probabilities
    alone cannot verify phase. Phase reports omit arithmetic_resources, and
    result_width=0 denotes the absence of an exported result register.

    Returns:
        A factory-created Program with checked execution, circuit and report.

    Raises:
        TypeError: output_mode is not a string, or input declarations are invalid.
        ValueError: The mode, phase source/target, or one-bit return is unsupported.
        InteropConversionError: Native input violates the bounded source profile.
        PlanningError: The planned state buffer exceeds the effective memory cap.
        SynthesisError: No fully checked candidate satisfies the request, or
            construction/search is incomplete. Checked repair arguments, when
            available, are attached to the error.

    Examples:
        Define the function in a source-retaining Python file::

            import flagquantum as fq
            from flagquantum import synth

            def add(x: int, y: int) -> int:
                return x + y

            program = synth.synthesize(
                add, inputs={"x": synth.UInt(1), "y": synth.UInt(1)},
                input_state=synth.InputState.basis(x=1, y=1),
            )
            result = fq.run(program)
            probabilities = program.probabilities(result)
    """
    return _synthesize(
        function,
        inputs=inputs,
        input_state=input_state,
        constants=constants,
        functions=functions,
        max_qubits=max_qubits,
        max_operations=max_operations,
        max_depth=max_depth,
        max_workspace=max_workspace,
        construction_budget=construction_budget,
        objective=objective,
        basis=basis,
        topology=topology,
        preparation=preparation,
        preparation_map=preparation_map,
        source_format=source_format,
        source_name=source_name,
        source_version=source_version,
        classical_inputs=classical_inputs,
        memory_limit_bytes=memory_limit_bytes,
        output_mode=output_mode,
    )


def _synthesize(
    function: Definition | str | PathLike[str],
    *,
    inputs: Mapping[str, UInt] | None = None,
    input_state: InputState | None = None,
    constants: Mapping[str, int] | None = None,
    functions: Sequence[Definition] = (),
    max_qubits: int | None = 256,
    max_operations: int | None = 100_000,
    max_depth: int | None = None,
    max_workspace: int | None = None,
    construction_budget: ConstructionBudget = _DEFAULT_BUDGET,
    objective: Literal["width", "depth"] = "width",
    basis: Iterable[str] | None = None,
    topology: Literal["line"] | None = None,
    preparation: CircuitIR | None = None,
    preparation_map: Mapping[str, Sequence[int]] | None = None,
    source_format: Literal["qmod"] | None = None,
    source_name: str | None = None,
    source_version: str | None = None,
    classical_inputs: Mapping[str, float | Sequence[float]] | None = None,
    qmod_machine_precision: int | None = None,
    memory_limit_bytes: int | None = None,
    output_mode: Literal["value", "phase"] = "value",
) -> Program:
    """Compile admitted programs, including private Qmod audit bindings."""
    if not isinstance(output_mode, str):
        raise TypeError("output_mode must be a string: value or phase")
    if output_mode not in {"value", "phase"}:
        raise ValueError("output_mode must be value or phase")
    if output_mode == "phase":
        if isinstance(function, (PathLike, str)):
            raise ValueError(
                "phase output supports Python definitions only; native source requires value mode"
            )
        if basis is not None or topology is not None:
            raise ValueError(
                "phase output requires logical CPU targets: basis=None and topology=None"
            )
    constraints = Constraints(
        CircuitLimits(max_qubits, max_operations, max_depth), max_workspace
    )
    if not isinstance(construction_budget, ConstructionBudget):
        raise TypeError("construction_budget must be ConstructionBudget")
    if topology not in {None, "line"}:
        raise ValueError("the admitted topology profiles are logical (None) and line")
    if objective not in {"width", "depth"}:
        raise ValueError("objective must be width or depth")
    ExecutionOptions(memory_limit_bytes=memory_limit_bytes)
    if source_format is not None and not isinstance(source_format, str):
        raise TypeError("source_format must be a string or None")
    if source_format not in {None, "qmod"}:
        raise ValueError("the admitted source format is qmod")
    if not isinstance(functions, Sequence) or isinstance(functions, (str, bytes)):
        raise TypeError("functions must be a sequence of Python definitions")
    selected_basis = (
        (_LINE_BASIS if topology == "line" else None)
        if basis is None
        else require_basis(basis)
    )
    is_file = isinstance(function, PathLike)
    is_native_source = isinstance(function, (PathLike, str))
    if not is_native_source and qmod_machine_precision is not None:
        raise ValueError("qmod_machine_precision applies only to native Qmod source")
    if not is_native_source and any(
        value is not None for value in (source_format, source_name, source_version)
    ):
        raise ValueError("source_format/name/version apply only to native source")
    owned_source: Literal["qmod", "python"]
    owned_name: str | None = None
    owned_version: str | None = None
    fractional_bits: Mapping[str, int] | None = None
    signed_registers: tuple[str, ...] = ()
    deferred_measurements = False
    exact_mps = False
    if isinstance(function, (PathLike, str)):
        if not is_file and source_format != "qmod":
            raise ValueError("text requires source_format='qmod'; use Path for files")
        if (
            any(
                value is not None
                for value in (
                    inputs,
                    input_state,
                    constants,
                    preparation,
                    preparation_map,
                )
            )
            or functions
        ):
            raise ValueError(
                "native source owns preparation and inputs; omit Python inputs/state/constants/functions/preparation"
            )
        from flagquantum.ecosystem._qmod.source import load_qmod

        imported = load_qmod(
            function,
            source_name=source_name,
            source_version=source_version,
            classical_inputs=classical_inputs,
            machine_precision=qmod_machine_precision,
        )
        owned_program, owned_functions = imported.program, imported.functions
        fractional_bits = imported.fractional_bits
        signed_registers = imported.signed_registers
        deferred_measurements = imported.deferred_measurements
        exact_mps = imported.exact_mps
        owned_source = "qmod"
        owned_name, owned_version = imported.source_name, imported.source_version
    elif isinstance(function, _QuantumFunction) and function.source.program:
        if (
            output_mode != "value"
            or functions
            or any(
                value is not None
                for value in (
                    inputs,
                    input_state,
                    constants,
                    preparation,
                    preparation_map,
                )
            )
        ):
            raise ValueError(
                "typed qfunc programs own preparation and Output ports; omit scalar "
                "inputs/state/constants/functions/preparation and use value mode"
            )
        from flagquantum.compiler.frontends.python.program import capture_program

        owned_program, owned_functions = capture_program(function, classical_inputs)
        owned_source = "python"
    else:
        if classical_inputs is not None:
            raise ValueError(
                "classical_inputs require Qmod source or a typed qfunc program"
            )
        owned_program = None
    if owned_program is not None:
        from flagquantum.synth._program import synthesize_registers

        _, _, position = register_ports(owned_program)
        return synthesize_registers(
            owned_program,
            owned_functions,
            constraints=constraints,
            budget=construction_budget,
            target=_target(position, construction_budget, selected_basis, topology),
            objective=objective,
            memory_limit_bytes=(
                512 * 1024**2 if memory_limit_bytes is None else memory_limit_bytes
            ),
            memory_limit_origin=(
                "profile_default" if memory_limit_bytes is None else "explicit"
            ),
            source_format=owned_source,
            source_name=owned_name,
            source_version=owned_version,
            fractional_bits=fractional_bits,
            signed_registers=signed_registers,
            deferred_measurements=deferred_measurements,
            exact_mps=exact_mps,
        )
    assert not isinstance(function, (PathLike, str))
    if not isinstance(inputs, Mapping) or (
        constants is not None and not isinstance(constants, Mapping)
    ):
        raise TypeError(
            "inputs and constants must be mappings keyed by parameter names"
        )
    if any(not isinstance(spec, UInt) for spec in inputs.values()):
        raise TypeError(
            "each input must declare UInt(width); tensor and signed domains are unsupported"
        )
    if preparation is not None and input_state is not None:
        raise ValueError(
            "choose named input_state or existing preparation IR, not both"
        )
    if preparation is None and preparation_map is not None:
        raise ValueError("preparation_map requires an existing preparation IR")
    graph, names = capture_named(
        function,
        {name: spec.width for name, spec in inputs.items()},
        constants=constants,
        functions=functions,
    )
    mapping: dict[str, tuple[int, ...]] = {}
    position = 0
    for name in names:
        mapping[name] = tuple(range(position, position + inputs[name].width))
        position += inputs[name].width
    prepared, state_name = _prepare_inputs(
        inputs, mapping, input_state, preparation, preparation_map
    )
    target = _target(position, construction_budget, selected_basis, topology)
    selection = select_arithmetic(
        (graph,),
        entry=graph.name,
        input_names=names,
        preparation=CircuitIR(position, prepared, dtype="complex128"),
        constraints=constraints,
        budget=construction_budget,
        target=target,
        objective=objective,
        output_mode=output_mode,
    )
    row = selection.selected
    if row is None or row.target is None or row.arithmetic is None:
        raise SynthesisError(selection)
    block = graph.body.blocks[0]
    report: dict[str, object] = {
        "input_widths": MappingProxyType({name: inputs[name].width for name in names}),
        "result_width": len(selection.registers.get("result", ())),
        "input_state": state_name,
        "constants": MappingProxyType(dict(constants or {})),
        "max_qubits": max_qubits,
        "function": graph.name,
        "source_locations": tuple(
            dict.fromkeys(
                op.location for op in block.operations if op.location is not None
            )
        ),
        "source_format": "python",
        "output_mode": output_mode,
    }
    return _complete(
        selection,
        report,
        memory_limit_bytes=memory_limit_bytes,
        memory_limit_origin=(
            "profile_default" if memory_limit_bytes is None else "explicit"
        ),
    )


def _complete(
    selection: Selection,
    report: Mapping[str, object],
    *,
    memory_limit_bytes: int | None = None,
    memory_limit_origin: Literal["profile_default", "explicit"] = "profile_default",
    device: str = "cpu",
    precision: Literal["complex64", "complex128"] = "complex128",
    exact_mps: bool = False,
    numeric_formats: tuple[tuple[str, bool, int], ...] = (),
) -> Program:
    """Admit either construction producer through one checked execution authority."""
    row = selection.selected
    if row is None or row.target is None or row.arithmetic is None:
        raise SynthesisError(selection)
    from flagquantum._api import plan

    mixed = any(
        gate.metadata.get("is_channel") for gate in row.target.executable.instructions
    )
    options = ExecutionOptions(
        memory_limit_bytes=memory_limit_bytes,
        method="density_matrix" if mixed else "mps" if exact_mps else "statevector",
        backend="torch",
        device=device,
        precision=precision,
        require_gradients=False,
        allow_approximate=False,
        allow_backend_fallback=False,
    )
    submitted = row.target.submitted
    if precision == "complex64":
        # Keep the original compiler product immutable, including its runtime defaults.
        metadata = dict(submitted.metadata)
        if "runtime_config" in metadata:
            metadata["runtime_config"] = dict(
                metadata["runtime_config"], complex_dtype=precision
            )
        submitted = replace(submitted, dtype=precision, metadata=metadata)
    execution = plan(submitted, options=options)
    if execution.device != device or execution.precision != options.precision:
        raise PlanningError("execution device or precision differs from the request")
    checked, resources = _inspect_execution_with_resources(
        execution,
        limits=selection.constraints.limits,
        basis=selection.target.basis,
        coupling=row.target.coupling,
        registers=selection.registers,
    )
    checked = replace(checked, numeric_formats=numeric_formats)
    if memory_limit_bytes is not None and execution.state_bytes > memory_limit_bytes:
        raise PlanningError(
            f"execution memory budget exceeded: state requires {execution.state_bytes} "
            f"bytes, limit is {memory_limit_bytes}; no allocation was performed"
        )
    complete_report = dict(report)
    operation = (
        "predicate_phase" if report.get("output_mode") == "phase" else "arithmetic"
    )
    complete_report.update(
        scope=f"actual_{device.partition(':')[0]}_preparation_{operation}_cleanup",
        workspace_qubits=row.arithmetic.peak_workspace,
        candidate=row.strategy,
        resources=resources,
        source_resources=dict(row.stage_resources)["source"],
        register_widths=MappingProxyType(
            {name: len(ports) for name, ports in selection.registers.items()}
        ),
        memory_limit_bytes=memory_limit_bytes,
        memory_limit_origin=memory_limit_origin,
    )
    complete_report.setdefault("output_mode", "value")
    if (
        isinstance(row.arithmetic, ArithmeticCandidate)
        and complete_report["output_mode"] == "value"
    ):
        complete_report["arithmetic_resources"] = estimate_resources(
            row.arithmetic.circuit
        )
    program = Program(
        row.target.submitted,
        row.arithmetic.circuit,
        MappingProxyType(complete_report),
        selection.registers,
        selection,
        checked,
    )
    program._validate()
    return program


# Resolve field types for public dataclass introspection.
# Dataclass constructor/field contracts stay unchanged; introspection needs no facade import.
for _public_hint_class in (
    InputState,
    Program,
    UInt,
):
    _public_field_hints = _class_type_hints(_public_hint_class, include_extras=True)
    _public_hint_class.__annotations__ = {
        name: _public_field_hints[name] for name in _public_hint_class.__annotations__
    }
del _public_hint_class, _public_field_hints
