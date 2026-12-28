"""FlagQuantum native circuit API.

This module is intentionally implemented on top of FlagQuantum's own IR and
PyTorch tensor operations. It does not depend on tensor-network, graph, or
scientific-computing helper packages, which keeps the core runtime portable to
AI accelerators that already support mainstream deep-learning frameworks.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

import torch

from flagquantum.compiler.construction.circuit import (
    _embedded_input_state,
    bind_instructions,
    gate_instruction,
    instruction_parameter_names,
    require_width_covers_recorded_qubits,
)
from flagquantum.compiler.construction.composition import (
    adjoint_instructions,
    controlled_program,
    copy_instruction,
    powered_instructions,
)
from flagquantum.compiler.construction.dynamic import (
    append_dynamic_instruction,
    conditional_instruction,
    measurement_instruction,
    reset_instruction,
)
from flagquantum.compiler.construction.gate_methods import install_gate_method
from flagquantum.core.classical.control import is_classical_control_instruction
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.operators.schema import (
    MAX_POWER_REPEATS,
    OPERATOR_ALIASES,
    OPERATOR_SCHEMAS,
)

from .core._register import Register as Register
from .core._register import RegisterIndex
from .core.ir.mixed import MixedCircuitIR, RegisterSpec
from .core.qubit_mapping import normalize_qubits, qubit_map_from, remap_qubits
from .core.runtime_config import RuntimeConfig, get_runtime_config
from .errors import CapabilityError, ValidationError
from .runtime._register_circuit import _count_argument, _RegisterCircuit

if TYPE_CHECKING:
    from flagquantum.core.measurement import OutputRequest
    from flagquantum.core.noise import NoiseModel
    from flagquantum.runtime.results import ExecutionResult
    from flagquantum.simulation.statevector.statistics import (
        _StatevectorExecutionStatistics,
    )

    from .qec.dem import DetectorErrorModel
    from .qec.execution.context import MeasurementMap
    from .qec.execution.detector_sampling import CompiledDetectorSampler
    from .qec.execution.measurement_conversion import (
        CompiledMeasurementsToDetectionEventsConverter,
    )
    from .runtime.builder_compilation import BuilderBindings
    from .runtime.execution_plan import CircuitAnalysis, ExecutionPlan
    from .runtime.options import ExecutionOptions
    from .runtime.planner.models import RuntimeSelectionPlan
    from .simulation.stabilizer.measurement_sampler import CompiledMeasurementSampler


def _statevector_instructions(
    instructions: Sequence[Instruction],
) -> tuple[Instruction, ...]:
    """Check static instructions and materialize deferred gates."""
    from .compiler.lowering.deferred_operations import lower_deferred_operations

    return lower_deferred_operations(instructions)


class _CircuitOperation(Protocol):
    def append_to(self, circuit: Circuit, /) -> Circuit: ...


def _composition_source(other: Any) -> tuple[int, Any, tuple[Instruction, ...]]:
    """Snapshot self-composition; undeclared IR batches mean batch size one."""

    if isinstance(other, Circuit):
        return other.n_qubits, other.bsz, tuple(other._instructions)
    if isinstance(other, CircuitIR):
        # `CircuitIR.n_wires` is a frozen payload key, so it keeps its spelling.
        return other.n_wires, other.metadata.get("batch_size", 1), other.instructions
    raise TypeError(
        f"Circuit.compose accepts a Circuit or a CircuitIR, got {type(other).__name__}"
    )


class _CircuitConstructionOptions(TypedDict, total=False):
    """Configuration retained when binding or copying a circuit."""

    dimensions: tuple[int, ...]

    n_qubits: int
    bsz: int
    device: torch.device | str | None
    dtype: torch.dtype
    inputs: torch.Tensor | None
    config: RuntimeConfig


class Circuit(_RegisterCircuit):
    """FlagQuantum native differentiable circuit.

    Supply a qubit count, an ordered dimensions sequence, or positional
    registers. Register references resolve in the receiving circuit.

    Examples:
        >>> import flagquantum as fq
        >>> atoms = fq.Register(2, dim=3, name="atoms")
        >>> pair = fq.Circuit(atoms).fourier(atoms[0]).sum_gate(atoms[0], atoms[1])
        >>> fq.run(pair).statevector().shape
        torch.Size([1, 9])

        Build a two-qubit Bell circuit using the fluent gate API:

        >>> import flagquantum as fq
        >>> circuit = fq.Circuit(2).h(0).cx(0, 1)
        >>> circuit.n_qubits
        2
    """

    _parameter_bindings: BuilderBindings
    _n_qubits: int
    _bsz: int

    def __init__(
        self,
        n_qubits: int | Register | None = None,
        *registers: Register,
        dimensions: Sequence[int] | None = None,
        n_wires: int | None = None,
        nqubits: int | None = None,
        bsz: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        inputs: torch.Tensor | None = None,
        config: RuntimeConfig | None = None,
    ) -> None:
        device, dtype = self._init_layout(
            n_qubits,
            registers,
            dimensions,
            n_wires,
            nqubits,
            bsz,
            inputs,
            config,
            device,
            dtype,
        )
        self._bsz = _count_argument("bsz", bsz)
        self.runtime_config = config or get_runtime_config()
        if dtype is not None:
            self.runtime_config = self.runtime_config.with_overrides(
                complex_dtype=str(dtype).removeprefix("torch.")
            )
        self.device = device if device is not None else self.runtime_config.device
        self.dtype = dtype or getattr(torch, self.runtime_config.complex_dtype)
        self._instructions: list[Instruction] = []
        self._state_cache: torch.Tensor | None = None
        self._last_statevector_runtime: _StatevectorExecutionStatistics = {}
        self._initial_state_workspace: torch.Tensor | None = None
        self._initial_state_batch_window_workspace: torch.Tensor | None = None
        self._ir_cache: CircuitIR | None = None
        self._backend_programs: dict[tuple[Any, ...], Any] = {}
        self._statevector_constant_parameters: dict[
            tuple[int, str, torch.dtype, int], torch.Tensor
        ] = {}
        self._statevector_cx_masks: dict[
            tuple[tuple[int, ...], tuple[int, ...], str],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self._statevector_fused_matrices: dict[
            tuple[int, str, torch.dtype, int], torch.Tensor
        ] = {}
        self._statevector_z_signs: dict[
            tuple[tuple[int, ...], str, torch.dtype], torch.Tensor
        ] = {}
        self._inputs = inputs
        self.circuit_param: _CircuitConstructionOptions
        if self._qudit is not None:
            self.circuit_param = dict(
                dimensions=self.dimensions,
                dtype=self.dtype,
                device=self.device,
                bsz=self.bsz,
                inputs=inputs,
            )
            return
        self.circuit_param = {
            "n_qubits": self._n_qubits,
            "bsz": self.bsz,
            "device": self.device,
            "dtype": self.dtype,
            "inputs": inputs,
            "config": self.runtime_config,
        }

    def _invalidate_execution_cache(self, *, instructions_changed: bool) -> None:
        """Invalidate cached execution state after a circuit mutation."""

        self._state_cache = None
        if not instructions_changed:
            return
        self._ir_cache = None
        self._backend_programs.clear()
        self._statevector_constant_parameters.clear()
        self._statevector_cx_masks.clear()
        self._statevector_fused_matrices.clear()

    def _set_declared_count(self, name: str, value: Any) -> None:
        """Apply constructor count validation to assignment before invalidating caches."""

        if self._qudit is not None or (name == "n_qubits" and self._registers):
            raise ValidationError(
                "Cannot resize a register layout or mixed-dimensional circuit"
            )
        count = _count_argument(name, value)
        if name == "n_qubits":
            self._require_width_covers_recorded_qubits(count)
        if getattr(self, f"_{name}") == count:
            return
        setattr(self, f"_{name}", count)
        self._after_declared_count_change()

    def _require_width_covers_recorded_qubits(self, n_wires: int) -> None:
        """Refuse widths that strand recorded qubits; keep the private wire spelling."""
        require_width_covers_recorded_qubits(self._instructions, n_wires)

    def _after_declared_count_change(self) -> None:
        """Clear IR, backend and workspaces derived from width or batch size.

        Gate edits may keep statevector workspaces; count changes cannot.
        """

        self._invalidate_execution_cache(instructions_changed=True)
        self._initial_state_workspace = None
        self._initial_state_batch_window_workspace = None
        self._statevector_z_signs.clear()
        self.circuit_param = {
            **self.circuit_param,
            "n_qubits": self._n_qubits,
            "bsz": self._bsz,
        }

    @property
    def n_qubits(self) -> int:
        """Number of qubits the recorded instructions may reference."""

        if self._qudit is not None:
            raise CapabilityError(
                "n_qubits requires a qubit circuit. Use n_subsystems for qudits"
            )
        return self._n_qubits

    @n_qubits.setter
    def n_qubits(self, value: Any) -> None:
        self._set_declared_count("n_qubits", value)

    @property
    def n_wires(self) -> int:
        """Deprecated alias for :attr:`n_qubits`."""

        from .core._qubit_aliases import warn_qubit_alias

        warn_qubit_alias("n_wires", "n_qubits")
        return self.n_qubits

    @n_wires.setter
    def n_wires(self, value: Any) -> None:
        from .core._qubit_aliases import warn_qubit_alias

        warn_qubit_alias("n_wires", "n_qubits")
        self.n_qubits = value

    @property
    def bsz(self) -> int:
        """Declared batch size: one amplitude set per entry."""

        return self._bsz

    @bsz.setter
    def bsz(self, value: Any) -> None:
        self._set_declared_count("bsz", value)

    @property
    def num_qubits(self) -> int:
        """Qiskit-compatible alias for :attr:`n_qubits`."""

        return self.n_qubits

    def append(self, op: _CircuitOperation, /) -> Circuit:
        """Append an operation already bound to this circuit's qubit indices.

        The operation records its instruction in the circuit IR. Compilation
        and execution handle lowering. Use :meth:`compose` to insert a circuit
        or remap its qubits.
        """
        append_to = getattr(op, "append_to", None)
        if not callable(append_to):
            raise TypeError("Circuit.append expects a bound circuit operation.")
        append_to(self)
        return self

    _gate_instruction = staticmethod(gate_instruction)

    def _append_dynamic(self, instruction: Instruction) -> Circuit:
        append_dynamic_instruction(
            self._instructions, instruction, n_qubits=self.n_qubits
        )
        self._invalidate_execution_cache(instructions_changed=True)
        return self

    def measure(
        self, qubit: int | RegisterIndex, *, classical_bit: int | None = None
    ) -> Circuit:
        """Measure a qubit here and store its result in a classical bit.

        The destination defaults to the qubit index.
        """
        return self._append_dynamic(
            measurement_instruction(
                self.index(qubit) if isinstance(qubit, RegisterIndex) else qubit,
                classical_bit=classical_bit,
            )
        )

    def reset(self, qubit: int | RegisterIndex) -> Circuit:
        """Reset a qubit to the computational zero state at this point."""
        return self._append_dynamic(
            reset_instruction(
                self.index(qubit) if isinstance(qubit, RegisterIndex) else qubit
            )
        )

    def conditional(
        self,
        name: str,
        qubits: Iterable[int] | int,
        *,
        classical_bit: int | None = None,
        equals: int = 1,
        conditions: Mapping[int, int] | None = None,
        any_of: Iterable[Mapping[int, int]] | None = None,
        params: Mapping[str, Any] | None = None,
        matrix: Any | None = None,
    ) -> Circuit:
        """Append a gate controlled by previously defined classical bits.

        Args:
            name: Opcode of the gate to append.
            qubits: Qubits the gate acts on.
            classical_bit: A single bit to test against `equals`.
            equals: Expected value of `classical_bit`.
            conditions: Mapping of bits to values that must all match.
            any_of: Two or more such mappings, any one of which may match.
            params: Gate parameters.
            matrix: Explicit matrix for an opcode without an operator schema.

        Raises:
            ValidationError: If a condition reads an undefined bit, contains an
                invalid value, or uses more than one condition spelling.

        Examples:
            Copy a mid-circuit measurement into the state of another qubit.

            >>> import flagquantum as fq
            >>> circuit = fq.Circuit(2).h(0).measure(0, classical_bit=0)
            >>> _ = circuit.conditional("x", 1, classical_bit=0)
            >>> fq.run(circuit, shots=8).samples.shape
            torch.Size([8, 2])
        """
        return self._append_dynamic(
            conditional_instruction(
                name,
                qubits,
                classical_bit=classical_bit,
                equals=equals,
                conditions=conditions,
                any_of=any_of,
                params=params,
                matrix=matrix,
            )
        )

    def any(
        self,
        *qubits: int | RegisterIndex,
        matrix: Any | None = None,
        name: str = "any",
        unitary: Any | None = None,
    ) -> "Circuit":
        """Record a custom operation as the matrix it applies.

        The matrix is carried by the instruction rather than resolved through the
        operator registry, so the operation needs no registered opcode, arity,
        parameter list or inverse rule, and its entry count is checked at
        construction against ``4 ** len(qubits)``, the size the executors read.

        Args:
            qubits: The qubits the operation acts on, in the order the matrix's
                tensor factors are written, last qubit least significant.
            matrix: The dense operator, with ``4 ** len(qubits)`` entries.
            name: The opcode recorded on the instruction: how the operation appears
                in the IR, in a drawing, and in an error message. A name the registry
                does not know is admitted because the matrix is present.
            unitary: Deprecated alias for ``matrix``, removed in 0.4.0. The name was
                a false claim: a matrix that is not unitary is accepted here, which is
                what :func:`flagquantum.expectation` relies on.

        Raises:
            TypeError: If neither keyword is supplied, or both are.
            IRValidationError: If the matrix's entry count does not fit the qubits.

        Examples:
            >>> import torch
            >>> import flagquantum as fq
            >>> xx = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 0],
            ...                    [0, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.complex128)
            >>> circuit = fq.Circuit(2).x(0).any(0, 1, matrix=xx, name="xx")
            >>> [round(float(value), 6) for value in circuit.state().reshape(-1).real]
            [0.0, 1.0, 0.0, 0.0]
        """

        from .core._qubit_aliases import warn_qubit_alias

        # Preserve the former required-keyword exception text.
        called = f"{type(self).__name__}.any()"
        if matrix is not None and unitary is not None:
            raise TypeError(
                f"{called} received both 'matrix' and its deprecated alias "
                "'unitary'; supply exactly one"
            )
        if unitary is not None:
            warn_qubit_alias("any(unitary=...)", "any(matrix=...)")
            matrix = unitary
        if matrix is None:
            raise TypeError(
                f"{called} missing 1 required keyword-only argument: 'matrix'"
            )
        return self.gate(name, qubits, matrix=matrix)

    unitary = any

    def adjoint(self) -> "Circuit":
        """Return the circuit that undoes this one.

        The instructions are emitted in reverse order, and each one is replaced by the
        single gate that inverts it. The rule belongs to the opcode, is declared once in
        :data:`flagquantum.core.OPERATOR_SCHEMAS`, and is read from there: a gate that is
        its own inverse is kept as it is, an angle is negated, and ``s``/``t``/``sx``
        become ``sdg``/``tdg``/``sxdg``. The qubits of every instruction are unchanged,
        because the inverse of a gate acts on the same qubits in the same order.

        A custom operation recorded through :meth:`any` is inverted through its own
        matrix rather than through an opcode rule, since that matrix is what executes.

        This is a construction-time operation: it emits instructions the IR already
        describes, so ``IR_VERSION`` does not change. The result is a new circuit, so
        the circuit being inverted stays usable, and a reusable block can be inverted
        before it is appended a second time.

        Returns:
            A new circuit with the same qubit count, batch size, device, and dtype.

        Raises:
            CapabilityError: If an instruction is not an invertible fixed gate: a noise
                channel, a mid-circuit measurement or reset, a classically conditioned
                gate, or a custom operation whose matrix is not a unitary.

        Examples:
            >>> import flagquantum as fq
            >>> circuit = fq.Circuit(2).h(0).s(0).cx(0, 1)
            >>> [item.name for item in circuit.adjoint().to_ir().instructions]
            ['cx', 'sdg', 'h']
        """

        inverse = type(self)(
            n_qubits=self.n_qubits,
            bsz=self.bsz,
            device=self.device,
            dtype=self.dtype,
            inputs=self._inputs,
            config=self.runtime_config,
        )
        inverse._registers, inverse._offsets = self._registers, self._offsets
        inverse._instructions.extend(adjoint_instructions(self._instructions))
        if self._instructions:
            inverse._invalidate_execution_cache(instructions_changed=True)
        return inverse

    def power(self, exponent: int) -> "Circuit":
        """Return the program applied ``exponent`` times.

        ``power(2)`` is this program followed by itself, ``power(1)`` is a copy of it,
        ``power(0)`` is the empty program of the same width -- the identity, which is
        also the answer for an empty receiver at any exponent -- and a negative
        ``exponent`` is the inverse applied that many times, so ``power(-1)`` is
        :meth:`adjoint`. The four cases share one implementation rather than four:
        ``k < 0`` delegates to :meth:`adjoint`, so the rule for what an inverse is stays
        written once, in :data:`flagquantum.core.OPERATOR_SCHEMAS`.

        The power of a program is the program repeated, in order: ``(g1 g2)**2`` is
        ``g1 g2 g1 g2``. The one exception is a receiver that holds a single
        instruction whose declaration is the exponential of one parameter, because
        then ``g**k`` is the same gate with that parameter multiplied by ``k`` -- the
        shortest exact form of the same unitary, and one that stays differentiable. That
        is a rewrite of the same program, never a rewrite of a longer one: in
        ``(g1 g2)**2`` the two copies of ``g1`` are separated by ``g2`` and do not
        compose into one instruction, so the program is repeated instead. A
        single-instruction receiver whose gate declares no such form -- a
        parameter-free gate, a gate with several angles, a custom operation carrying
        its own matrix, a noise channel -- is repeated too. ``power(1)`` is a copy in
        every case, because multiplying every angle by one would leave the numbers alone
        and change the expressions.

        The exponent must already be an integer, which is what keeps this operation
        exact. A fractional exponent is the matrix power of a gate, which the IR cannot
        express, so it is refused here rather than decomposed to within some tolerance.

        This is a construction-time operation: it emits instructions the IR already
        describes, so ``IR_VERSION`` does not change. The result is a new circuit, so
        the program being raised stays usable.

        Args:
            exponent: The number of times to apply the program. ``0`` is the empty
                program, a positive value applies it that many times, and a negative
                value applies its inverse ``abs(exponent)`` times.

        Returns:
            A new circuit with the same qubit count, batch size, device, and dtype.

        Raises:
            TypeError: If ``exponent`` is not an integer, including a float, a string,
                or a ``bool``.
            CapabilityError: If ``exponent`` is negative and an instruction has no
                inverse.
            ValueError: If the power would emit more than
                :data:`flagquantum.core.MAX_POWER_REPEATS` instructions.

        Examples:
            >>> import flagquantum as fq
            >>> fq.Circuit(1).rx(0, 0.3).power(2).to_ir().instructions[0].params["theta"]
            0.6

            A two-instruction program is repeated rather than rescaled, because the
            copies of one gate are separated by the other:

            >>> block = fq.Circuit(2).rx(0, 0.3).cnot(0, 1)
            >>> [(item.name, item.params) for item in block.power(2).to_ir().instructions]
            [('rx', {'theta': 0.3}), ('cx', {}), ('rx', {'theta': 0.3}), ('cx', {})]
        """

        requested = _count_argument(
            "power",
            exponent,
            minimum=None,
            message="Circuit power must be an integer, got",
        )
        if requested < 0:
            return self.adjoint().power(-requested)

        powered = type(self)(
            n_qubits=self.n_qubits,
            bsz=self.bsz,
            device=self.device,
            dtype=self.dtype,
            inputs=self._inputs,
            config=self.runtime_config,
        )
        powered._registers, powered._offsets = self._registers, self._offsets
        if requested == 0 or not self._instructions:
            return powered

        emitted = len(self._instructions) * requested
        if emitted > MAX_POWER_REPEATS:
            raise ValueError(
                f"Circuit power {requested} on a {len(self._instructions)}-instruction "
                f"program would emit {emitted} instructions; the supported limit is "
                f"{MAX_POWER_REPEATS}"
            )

        if len(self._instructions) == 1 and requested != 1:
            body = powered_instructions(self._instructions[0], count=requested)
        else:
            # Identity power preserves symbolic expressions and trainable tensor identity.
            body = [
                copy_instruction(instruction)
                for _ in range(requested)
                for instruction in self._instructions
            ]
        powered._instructions.extend(body)
        powered._invalidate_execution_cache(instructions_changed=True)
        return powered

    def compose(
        self,
        other: "Circuit | CircuitIR",
        *,
        qubits: Iterable[int] | int | None = None,
        qubit_map: Mapping[int, int] | None = None,
    ) -> "Circuit":
        """Continue this circuit with another program, placed on chosen qubits.

        Every instruction of ``other`` is rewritten onto the target qubits and
        appended, so the result is the circuit that building those instructions by
        hand in the same order would have produced. Composition is a construction-time
        operation: it emits instructions the IR already describes, so ``IR_VERSION``
        does not change.

        Args:
            other: The program to append, as a :class:`Circuit` or a
                :class:`CircuitIR`.
            qubits: Target qubit for each qubit of ``other``, in ``other``'s own
                order. A single qubit is accepted for a one-qubit program.
            qubit_map: Target qubit of each qubit of ``other``, keyed by the qubit
                label ``other`` uses. At most one of ``qubits`` and ``qubit_map`` may
                be given.

        Returns:
            This circuit, so that calls chain.

        Raises:
            TypeError: If both ``qubits`` and ``qubit_map`` are given, if ``other`` is
                neither a :class:`Circuit` nor a :class:`CircuitIR`, or if a label is
                not an integer.
            ValidationError: If the two programs disagree on batch size, if the target
                map does not name every qubit of ``other``, if it names one target
                qubit twice, or if a target qubit is outside this circuit.

        Examples:
            >>> import flagquantum as fq
            >>> bell = fq.Circuit(2).h(0).cx(0, 1)
            >>> fq.Circuit(4).x(0).compose(bell, qubits=(1, 2)).to_ir().instructions[-1].wires
            (1, 2)
        """

        local_qubits, other_bsz, instructions = _composition_source(other)
        if other_bsz != self.bsz:
            raise ValidationError(
                f"Circuit.compose cannot mix batch sizes: this circuit has "
                f"bsz={self.bsz}, the composed program has bsz={other_bsz}."
            )
        target = qubit_map_from(
            local_qubits,
            qubits=qubits,
            qubit_map=qubit_map,
            owner="Circuit.compose",
        )
        negative = tuple(qubit for qubit in target if qubit < 0)
        if negative:
            raise ValidationError(
                f"Circuit.compose target qubit(s) {negative} must be non-negative."
            )
        outside = tuple(qubit for qubit in target if qubit >= self.n_qubits)
        if outside:
            raise ValidationError(
                f"Circuit.compose target qubit(s) {outside} outside circuit range "
                f"[0, {self.n_qubits - 1}]."
            )
        for instruction in instructions:
            self._instructions.append(
                copy_instruction(
                    instruction,
                    qubits=remap_qubits(
                        instruction.wires, target, owner="Circuit.compose"
                    ),
                )
            )
        if instructions:
            self._invalidate_execution_cache(instructions_changed=True)
        return self

    def control(
        self,
        n_controls: int,
        ctrl_qubits: Iterable[int] | int,
    ) -> "Circuit":
        """Return this circuit with every gate turned into a controlled gate.

        The result is a new circuit, so a reusable block can be controlled and then used
        again unconditionally. Every gate in the receiver is replaced by its controlled
        form, and each control qubit is added to the circuit rather than borrowed from
        it: a control qubit must be outside the receiver's own range, which is what makes
        the result's width ``max(ctrl_qubits) + 1`` and what keeps the receiver's gates
        acting on the qubits they were written for.

        The expansion belongs to the opcode and is declared once in
        :data:`flagquantum.core.OPERATOR_SCHEMAS`, next to the rules that say how a gate
        inverts and how an angle shifts. A gate the registry already has in controlled
        form is used directly -- ``x`` under one control is ``cx`` -- and every further
        control is built from ``cphase``, ``phase``, ``ry``, ``h``, ``s``, and ``sdg`` by
        an ancilla-free ladder. No ancilla is requested, because a program builder cannot
        know which qubit of the caller's circuit starts in ``|0>`` and a construction that
        depends on that precondition would return a wrong answer rather than a refusal.
        The price is depth: the ladder for ``k`` controls on a one-qubit gate emits
        ``4 * 3 ** (k - 1) - 3`` instructions, which is exponential in ``k``, and
        :data:`flagquantum.core.MAX_LADDER_LEVEL` publishes the deepest ladder this build
        will emit. Every expansion is exact, including at a zero angle, and an angle that
        is still a parameter, or a per-batch sequence of angles, is scaled in place so the
        result stays inside the autograd graph. An input state set on the receiver is
        carried into the wider register with every added qubit in ``|0>``.

        This is a construction-time operation: it emits instructions the IR already
        describes, so ``IR_VERSION`` does not change, and no root export is added.

        Args:
            n_controls: How many control qubits to add. Must be at least one.
            ctrl_qubits: One control qubit, or one label per control qubit. A label may
                be given as a single integer when exactly one control is added.

        Returns:
            A new circuit whose width covers every control qubit named.

        Raises:
            CapabilityError: If a gate in the receiver has no controlled form, such as a
                noise channel, a classically conditioned operation, or a gate recorded
                through :meth:`any` that carries its own matrix.
            TypeError: If ``n_controls`` is not an integer or a control label is not an
                integer.
            ValidationError: If ``n_controls`` is not at least one, if the number of
                control qubits does not match it, if a control qubit is repeated, or if a
                control qubit lies inside the receiver's own range.

        Examples:
            >>> import flagquantum as fq
            >>> block = fq.Circuit(1).x(0).control(1, ctrl_qubits=(1,))
            >>> [item.name for item in block.to_ir().instructions]
            ['cx']
            >>> wide = fq.Circuit(1).rx(0, theta=0.3).control(2, ctrl_qubits=(1, 2))
            >>> len(wide.to_ir().instructions)
            12
        """

        count = _count_argument("n_controls", n_controls)
        controls = normalize_qubits(ctrl_qubits, owner="Circuit.control ctrl_qubits")
        if len(controls) != count:
            raise ValidationError(
                f"Circuit.control ctrl_qubits must name {count} control qubit(s), got "
                f"{len(controls)}"
            )
        if len(set(controls)) != len(controls):
            raise ValidationError(
                f"Circuit.control ctrl_qubits must be distinct, got {controls}"
            )
        negative = tuple(qubit for qubit in controls if qubit < 0)
        if negative:
            raise ValidationError(
                f"Circuit.control ctrl_qubits must be non-negative, got {negative}."
            )
        inside = tuple(qubit for qubit in controls if qubit < self.n_qubits)
        if inside:
            raise ValidationError(
                f"Circuit.control ctrl_qubits {inside} must be outside the receiver's "
                f"own range [0, {self.n_qubits - 1}]; a control qubit is added to the "
                "circuit rather than taken from it."
            )

        controlled = type(self)(
            n_qubits=max(controls) + 1,
            bsz=self.bsz,
            device=self.device,
            dtype=self.dtype,
            inputs=_embedded_input_state(
                self._inputs, self.n_qubits, max(controls) + 1, self.dtype, self.device
            ),
            config=self.runtime_config,
        )
        controlled._instructions.extend(
            controlled_program(self._instructions, controls)
        )
        if controlled._instructions:
            controlled._invalidate_execution_cache(instructions_changed=True)
        return controlled

    def to_ir(self) -> CircuitIR:
        if self._qudit is not None:
            return self._qudit.to_ir(self._layout_specs())
        if self._ir_cache is None:
            # Symbolic large shapes avoid Python's integer-string guard for MPS/TN.
            dense_shape_available = self.n_qubits <= 4096
            self._ir_cache = CircuitIR(
                self.n_qubits,
                tuple(self._instructions),
                dtype=str(self.dtype).removeprefix("torch."),
                shape=(
                    (self.bsz, 2**self.n_qubits)
                    if dense_shape_available
                    else (self.bsz,)
                ),
                metadata={
                    **self._register_metadata(),
                    "batch_size": self.bsz,
                    "logical_state_shape": (
                        None
                        if dense_shape_available
                        else {
                            "batch_size": self.bsz,
                            "amplitude_dimension": "power_of_two",
                            "amplitude_exponent": self.n_qubits,
                        }
                    ),
                    "runtime_config": self.runtime_config.to_manifest(),
                },
            )
        return self._ir_cache

    def to_qir(self) -> list[dict[str, Any]]:
        if self._qudit is not None:
            raise CapabilityError("QIR export requires qubits")
        return [
            {
                "name": inst.name,
                "index": inst.wires,
                "parameters": dict(inst.params),
                "gate": inst.matrix,
                "mpo": False,
                "split": None,
            }
            for inst in self._instructions
        ]

    def draw(self, format: str = "text", **kwargs: Any) -> Any:
        """Draw this circuit through FlagQuantum's unified drawer."""

        from .drawer import draw

        return draw(self, format=format, **kwargs)

    @classmethod
    def from_ir(cls, ir: CircuitIR, **kwargs: Any) -> "Circuit":
        if isinstance(ir, MixedCircuitIR):
            return cls._from_mixed(ir, kwargs)
        kwargs.pop("n_qubits", None)
        kwargs.pop("n_wires", None)
        kwargs.pop("nqubits", None)
        if "dtype" not in kwargs and "config" not in kwargs:
            kwargs["dtype"] = getattr(torch, ir.dtype)
        circuit = cls(ir.n_wires, **kwargs)
        circuit._restore_layout(
            tuple(RegisterSpec(**r) for r in ir.metadata.get("registers", ()))
        )
        circuit._instructions.extend(ir.instructions)
        return circuit

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Names of symbolic parameters used by this circuit."""

        return instruction_parameter_names(self._instructions)

    def is_parameterized(self) -> bool:
        """Return whether the circuit contains unbound symbolic parameters."""

        return bool(self.parameter_names)

    def bind_parameters(self, values: Mapping[str | Any, Any]) -> "Circuit":
        """Return a copy with named symbolic parameters replaced by values."""

        if self._qudit is not None:
            raise CapabilityError("Mixed circuits accept live tensor parameters only")
        bound = type(self)(**self.circuit_param)
        bound._registers, bound._offsets = self._registers, self._offsets
        bound._instructions.extend(bind_instructions(self._instructions, values))
        return bound

    @classmethod
    def from_qir(cls, qir: Sequence[Mapping[str, Any]], **kwargs: Any) -> "Circuit":
        explicit_counts = {
            name: kwargs.pop(name)
            for name in ("n_qubits", "n_wires", "nqubits")
            if name in kwargs
        }
        if explicit_counts:
            circuit = cls(**explicit_counts, **kwargs)
        else:
            inferred = 1 + max(max(item["index"]) for item in qir if item.get("index"))
            circuit = cls(inferred, **kwargs)
        for item in qir:
            circuit.gate(
                str(item["name"]),
                item["index"],
                params=item.get("parameters", {}),
                matrix=item.get("gate"),
            )
        return circuit

    def initial_state(self) -> torch.Tensor:
        from .simulation.statevector.batching import _initial_state

        # Functional kernels may share this immutable leaf across autograd graphs.
        return _initial_state(self)

    def _statevector_instructions(self) -> tuple[Instruction, ...]:
        if any(map(is_classical_control_instruction, self._instructions)):
            raise CapabilityError(
                "dynamic circuits require fq.experimental.dynamic.run_dynamic(..., shots=...)"
            )
        return _statevector_instructions(self._instructions)

    def state(self, *, refresh: bool = False) -> torch.Tensor:
        if self._qudit is not None:
            return self._qudit.execute().statevector()
        from .simulation.statevector.local import state

        return state(self, refresh=refresh)

    wavefunction = state

    def probabilities(self) -> torch.Tensor:
        if self._qudit is not None and self._qudit.requires_density:
            from .core.measurement import probabilities

            return self.run(outputs=probabilities()).probabilities
        return torch.abs(self.state()) ** 2

    probability = probabilities

    def density_matrix(self) -> torch.Tensor:
        if self._qudit is not None:
            return self._mixed_density()
        from flagquantum.simulation.density_matrix import density_matrix

        return density_matrix(self)

    def noisy_density_matrix(
        self, noise_model: NoiseModel | None = None
    ) -> torch.Tensor:
        """Return the noisy density matrix on this circuit's device and dtype."""

        if self._qudit is not None:
            return self._mixed_density(noise_model)
        from .runtime.noise_registry import noisy_density_matrix

        return noisy_density_matrix(
            self, noise_model, device=self.device, dtype=self.dtype
        )

    def compile_sampler(self, *, seed: int | None = None) -> CompiledMeasurementSampler:
        """Prepare one CPU Clifford sampler for explicit measurement records.

        Examples:
            >>> from importlib.util import find_spec
            >>> from flagquantum.dynamic import DynamicCircuit
            >>> if find_spec("stim") is not None:
            ...     sampler = DynamicCircuit(1).x(0).measure(0).compile_sampler(seed=7)
            ...     assert sampler.sample(1).tolist() == [[True]]
        """
        from .simulation.stabilizer.measurement_sampler import (
            _compile_measurement_sampler,
        )

        return _compile_measurement_sampler(self, seed=seed)

    def compile_detector_sampler(
        self,
        *,
        detector_map: MeasurementMap,
        observable_map: MeasurementMap,
        seed: int | None = None,
    ) -> CompiledDetectorSampler:
        """Prepare reference-normalized detector flips from explicit Z records.

        Map columns include overwritten slots. Unsupported source capabilities
        refuse before preparation; see CompiledDetectorSampler for bounds.

        Examples:
            >>> from importlib.util import find_spec
            >>> from flagquantum.dynamic import DynamicCircuit
            >>> from flagquantum.qec.execution.context import MeasurementMap
            >>> if find_spec("stim") is not None:
            ...     sampler = DynamicCircuit(1).measure(0).compile_detector_sampler(
            ...         detector_map=MeasurementMap(1, ((0,),)),
            ...         observable_map=MeasurementMap(1, ()), seed=7,
            ...     )
            ...     assert sampler.sample(1).tolist() == [[False]]
        """
        from .qec.execution.detector_sampling import _compile_detector_sampler

        return _compile_detector_sampler(
            self, detector_map=detector_map, observable_map=observable_map, seed=seed
        )

    def detector_error_model(
        self,
        *,
        detector_map: MeasurementMap,
        observable_map: MeasurementMap,
    ) -> DetectorErrorModel:
        """Derive an exact DEM from this circuit and explicit record maps.

        Gauge parities and unsupported exact noise analysis refuse. No
        decomposition, disjoint approximation or sampling-based inference occurs.

        Examples:
            >>> from importlib.util import find_spec
            >>> from flagquantum.dynamic import DynamicCircuit
            >>> from flagquantum.qec.execution.context import MeasurementMap
            >>> if find_spec("stim") is not None:
            ...     model = DynamicCircuit(1).measure(0).detector_error_model(
            ...         detector_map=MeasurementMap(1, ((0,),)),
            ...         observable_map=MeasurementMap(1, ()),
            ...     )
            ...     assert model.num_detectors == 1
        """
        from .qec.execution.detector_sampling import _detector_error_model

        return _detector_error_model(
            self, detector_map=detector_map, observable_map=observable_map
        )

    def compile_m2d_converter(
        self,
        *,
        detector_map: MeasurementMap,
        observable_map: MeasurementMap,
    ) -> CompiledMeasurementsToDetectionEventsConverter:
        """Prepare QEC event conversion for this circuit's explicit Z measurements.

        Map columns follow measurement instruction order, including repeated
        measurements of the same qubit or classical slot.

        Examples:
            >>> from importlib.util import find_spec
            >>> from flagquantum.dynamic import DynamicCircuit
            >>> from flagquantum.qec.execution.context import MeasurementMap
            >>> if find_spec("stim") is not None:
            ...     converter = DynamicCircuit(1).x(0).measure(0).compile_m2d_converter(
            ...         detector_map=MeasurementMap(1, ((0,),)),
            ...         observable_map=MeasurementMap(1, ()),
            ...     )
            ...     dets, obs = converter.convert(
            ...         measurements=torch.tensor([[True]]), separate_observables=True
            ...     )
            ...     assert dets.tolist() == [[False]] and obs.shape == (1, 0)
        """
        from .qec.execution.measurement_conversion import (
            _compile_explicit_m2d_converter,
        )

        return _compile_explicit_m2d_converter(
            self, detector_map=detector_map, observable_map=observable_map
        )

    def run(
        self,
        *,
        options: ExecutionOptions | None = None,
        outputs: OutputRequest | Sequence[OutputRequest] | None = None,
        noise_model: NoiseModel | None = None,
    ) -> ExecutionResult:
        """Execute the circuit and return an :class:`ExecutionResult`.

        This is exactly the object-oriented spelling of
        ``flagquantum.run(circuit, ...)``. Backend-native controls belong to
        :mod:`flagquantum.runtime`.
        """

        from ._api import run

        return run(
            self,
            options=options,
            outputs=outputs,
            noise_model=noise_model,
        )

    def expectation_z(self, qubits: Iterable[int] | int | None = None) -> torch.Tensor:
        from flagquantum.simulation.statevector.measurement_ops import _expectation_z

        if qubits is None:
            qubits = range(self.n_qubits)
        return _expectation_z(self, normalize_qubits(qubits, owner="expectation_z"))

    def expectation_ps(
        self,
        *,
        z: Sequence[int] | None = None,
        x: Sequence[int] | None = None,
        y: Sequence[int] | None = None,
    ) -> torch.Tensor:
        from .simulation.statevector.measurement_ops import _expectation_pauli_string

        x_set = set(x or ())
        y_set = set(y or ())
        z_set = set(z or ())
        if (x_set & y_set) or (x_set & z_set) or (y_set & z_set):
            raise ValidationError("A qubit can appear in only one of x, y, or z.")

        return _expectation_pauli_string(
            self,
            x=tuple(x or ()),
            y=tuple(y or ()),
            z=tuple(z or ()),
        )

    def sample(
        self,
        shots: int = 1,
        *,
        generator: torch.Generator | None = None,
        format: str = "bits",
    ) -> torch.Tensor:
        """Draw computational-basis digits or flat indices in batch order."""

        if self._qudit is not None:
            return self._mixed_sample(shots, generator, format)
        from .simulation.statevector.measurement_ops import _sample_statevector

        if format not in {"bits", "index"}:
            raise ValidationError("sample format must be 'bits' or 'index'.")
        return _sample_statevector(
            self,
            shots=shots,
            generator=generator,
            return_bits=format == "bits",
        )

    def counts(
        self,
        shots: int,
        *,
        generator: torch.Generator | None = None,
        format: str = "bin",
    ) -> list[dict[str | int, int]]:
        """Return batched sample counts."""

        if self._qudit is not None and format != "int":
            raise CapabilityError(
                "Qudit counts require format='int' for mixed-radix indices"
            )
        # Refuse invalid formats before spending shots, as MPS/TN do.
        if format not in ("bin", "int"):
            raise ValidationError("counts format must be 'bin' or 'int'.")

        samples = self.sample(shots, generator=generator, format="index")
        outputs: list[dict[str | int, int]] = []
        for row in samples:
            unique, counts = torch.unique(row, return_counts=True)
            batch_counts: dict[str | int, int] = {}
            for key, count in zip(unique.tolist(), counts.tolist(), strict=True):
                if format == "int":
                    out_key: str | int = int(key)
                else:
                    out_key = f"{int(key):0{self.n_qubits}b}"
                batch_counts[out_key] = int(count)
            outputs.append(batch_counts)
        return outputs

    def run_distributed(self, **options: Any) -> Any:
        """Run through the distributed statevector engine."""

        from .runtime.execution import run_distributed

        return run_distributed(self.to_ir(), **options)

    def to_device(self, **options: Any) -> Any:
        return self.run_distributed(**options)

    def compile(self, **options: Any) -> "Circuit":
        from .compiler import compile as compile_program

        compiled_ir = compile_program(self, **options)
        compiled = type(self).from_ir(
            compiled_ir,
            **dict(self.circuit_param),
        )
        compiled._registers, compiled._offsets = self._registers, self._offsets
        compiled._ir_cache = compiled_ir
        return compiled

    def layers(self) -> list[list[Instruction]]:
        from .compiler import schedule_layers

        return schedule_layers(self.to_ir())

    def analysis(self) -> CircuitAnalysis:
        from .runtime.planner import analyze

        return analyze(self.to_ir())

    def plan(
        self,
        *,
        options: ExecutionOptions | None = None,
        outputs: OutputRequest | Sequence[OutputRequest] | None = None,
        noise_model: NoiseModel | None = None,
    ) -> ExecutionPlan:
        """Plan this circuit using stable backend-neutral execution options."""

        from ._api import plan

        return plan(
            self,
            options=options,
            outputs=outputs,
            noise_model=noise_model,
        )

    def runtime_plan(self, **options: Any) -> RuntimeSelectionPlan:
        """Explain the best local, JAX, or distributed runtime for this circuit."""

        from .runtime.planner import plan_runtime_selection

        options.setdefault("bsz", self.bsz)
        return plan_runtime_selection(self.to_ir(), **options)

    def copy(self) -> "Circuit":
        if self._qudit is not None:
            other = type(self)(**self.circuit_param)
            other._qudit = self._qudit.copy()
        else:
            other = type(self).from_ir(self.to_ir(), **dict(self.circuit_param))
        other._registers, other._offsets = self._registers, self._offsets
        return other

    def __len__(self) -> int:
        return len(self._qudit) if self._qudit is not None else len(self._instructions)

    def __repr__(self) -> str:
        if self._qudit is not None:
            return f"Circuit(dimensions={self.dimensions}, instructions={len(self)})"
        return f"Circuit(n_qubits={self.n_qubits}, instructions={len(self)})"


def expectation(*ops: tuple[Any, Sequence[int]], ket: torch.Tensor) -> torch.Tensor:
    """Compute a small dense expectation value with native PyTorch tensors."""

    from .simulation.statevector.measurement_ops import _expectation_from_operators

    return _expectation_from_operators(*ops, ket=ket)


for _gate_name in sorted(set(OPERATOR_SCHEMAS) | set(OPERATOR_ALIASES)):
    install_gate_method(Circuit, _gate_name)


__all__ = ["Circuit", "expectation"]
