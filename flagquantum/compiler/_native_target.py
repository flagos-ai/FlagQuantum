"""Compile an offline topology and gate basis to executable CircuitIR."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import remainder, tau
from os import getpid
from threading import local

from ..core.classical.control import is_classical_control_instruction
from ..core.ir.circuit import CircuitIR, Instruction
from ..core.runtime_config import get_runtime_config
from ..errors import CompilationError
from .artifacts.upstream_feedback_compilation import _compile_upstream_feedback
from .artifacts.upstream_static_compilation import (
    _prepare_native_topology,
    _PreparedNativeTopology,
    _RestoredWord,
)
from .lowering.pipeline import _lower_source
from .optimization.optimization_levels import DEFAULT_OPTIMIZATION_LEVEL
from .optimization.pass_manager import PassBinding, PassManager
from .optimization.pipeline import (
    _registry_admitting,
    _same_round_value,
    _with_recorded_level,
)
from .registers.primitives.global_phase import scalar_phase_ir
from .topology.coupling import CouplingMap
from .topology.directed_topology import DirectedCouplingMap
from .topology.link_error_rates import LinkErrorRates

# PreparedTarget is bound to its creating thread. Retain just the current
# target so large topology resources cannot accumulate across compilations.
_prepared = local()


def compile_native_target(
    source: CircuitIR,
    target: Mapping[str, object],
    target_qubits: Sequence[int] | None,
    *,
    passes: Mapping[str, PassBinding] | None = None,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
) -> CircuitIR:
    """Compile against an explicit target and restore logical qubit order."""
    if type(optimization_level) is not int or optimization_level not in (0, 1, 2, 3):
        raise CompilationError(
            "offline target compilation supports optimization levels 0 through 3"
        )
    if target.keys() != {"coupling_map", "basis_gates"}:
        raise ValueError("offline compilation accepts coupling_map and basis_gates")
    coupling = target["coupling_map"]
    if not isinstance(coupling, (CouplingMap, DirectedCouplingMap, LinkErrorRates)):
        raise TypeError(
            "coupling_map must be a CouplingMap, DirectedCouplingMap or LinkErrorRates"
        )
    gates = target["basis_gates"]
    if (
        not isinstance(gates, Sequence)
        or isinstance(gates, (str, bytes))
        or not all(isinstance(gate, str) for gate in gates)
    ):
        raise TypeError("basis_gates must be a sequence of gate names")
    basis = tuple(gates)
    layout = None if target_qubits is None else tuple(target_qubits)
    manager = None
    admitted = tuple(passes or ())
    if passes:
        manager = PassManager(_registry_admitting(passes))
        source, lowered = _lower_source(source)
        logical = replace(
            source,
            instructions=lowered,
            metadata={
                **source.metadata,
                "runtime_config": get_runtime_config().to_manifest(),
            },
        )
        source = manager._to_fixed_point(
            logical, admitted, equivalent=_same_round_value
        )
    scalar_tail: list[Instruction] = []
    fold = (
        manager is None
        and optimization_level == 2
        and isinstance(coupling, CouplingMap)
        and layout is None
        and source.n_wires == coupling.n_qubits
        and source.n_wires <= 8
        and set(basis) == {"rz", "sx", "x", "cx"}
    )
    routed = _compile_native_word(
        source,
        coupling,
        basis,
        layout,
        optimization_level,
        preserve_branch_anchors=bool(passes),
        scalar_tail=scalar_tail if fold else None,
    )
    physical = routed.template
    instructions = routed.instructions
    phase = routed.phase + routed.restoration_phase
    placement = {
        "logical_qubits": tuple(range(source.n_wires)),
        "workspace_qubits": tuple(range(source.n_wires, physical.n_wires)),
        "workspace_initial_state": "standard_zero",
        "routed_initial_layout": routed.initial,
        "routed_final_layout": routed.final,
        "native_operation_count": len(instructions),
    }

    if manager is not None:
        physical = replace(
            physical,
            instructions=instructions,
            observables=source.observables,
            metadata={**physical.metadata, "native_topology_compilation": placement},
        )
        physical, added_phase = _optimize_routed_program(
            physical, coupling, basis, manager, admitted, optimization_level
        )
        instructions = physical.instructions
        phase += added_phase
        placement = {**placement, "native_operation_count": len(physical.instructions)}

    correction: tuple[Instruction, ...] = tuple(scalar_tail)
    if phase and (not passes or not _is_feedback(physical)):
        anchor = 0
        compact = False
        # Feedback routing returns zero phase without physical passes.
        if (
            manager is None
            and optimization_level == 2
            and isinstance(coupling, CouplingMap)
            and layout is None
            and source.n_wires == physical.n_wires
            and set(basis) == {"rz", "sx", "x", "cx"}
        ):
            from .topology._pipeline_selection import _has_upstream_compiler

            if not _has_upstream_compiler():
                # The scalar acts identically on every qubit, including
                # entangled inputs. Place it off the critical path.
                compact = True
                depths = [0] * physical.n_wires
                for op in instructions:
                    # The packed basis contains only one-qubit gates and CX.
                    if len(op.wires) == 1:
                        depths[op.wires[0]] += 1
                    else:
                        a, b = op.wires
                        depths[a] = depths[b] = max(depths[a], depths[b]) + 1
                anchor = min(range(len(depths)), key=depths.__getitem__)
        angle = remainder(phase, tau)
        if compact and angle:
            # P(2γ) RZ(-2γ) = exp(iγ) I on either basis state.
            correction = (
                Instruction("rz", (anchor,), {"theta": -2 * angle}),
                Instruction("phase", (anchor,), {"theta": 2 * angle}),
            )
        else:
            correction = scalar_phase_ir(anchor, angle)

    output = replace(
        physical,
        instructions=instructions + correction,
        observables=physical.observables if passes else source.observables,
        metadata={**physical.metadata, "native_topology_compilation": placement},
    )
    if admitted or optimization_level != DEFAULT_OPTIMIZATION_LEVEL:
        return _with_recorded_level(output, optimization_level, admitted)
    return output


def _is_feedback(source: CircuitIR) -> bool:
    return any(
        (bool(instruction.metadata) and is_classical_control_instruction(instruction))
        or instruction.name in {"measure", "reset", "classical_xor"}
        for instruction in source.instructions
    )


def _compile_native_word(
    source: CircuitIR,
    coupling: CouplingMap | DirectedCouplingMap | LinkErrorRates,
    basis: tuple[str, ...],
    layout: tuple[int, ...] | None,
    optimization_level: int,
    *,
    preserve_branch_anchors: bool = False,
    scalar_tail: list[Instruction] | None = None,
) -> _RestoredWord:
    feedback = _is_feedback(source)
    key = (getpid(), coupling, basis, feedback, optimization_level)
    if getattr(_prepared, "key", None) != key:
        _prepared.compiler = _prepare_native_topology(
            coupling, basis, feedback=feedback, optimization_level=optimization_level
        )
        _prepared.key = key
    compiler: _PreparedNativeTopology = _prepared.compiler

    if feedback:
        compiled = _compile_upstream_feedback(
            replace(source, measurements=(), observables=()),
            compiler,
            initial_layout=layout,
            preserve_branch_anchors=preserve_branch_anchors,
        )
        initial, final = compiled.initial_layout, compiled.final_layout
        physical, _ = compiler._restore_layout_word(
            source, compiled.program.instructions, initial, final
        )
        return _RestoredWord(physical, physical.instructions, initial, final, 0.0)

    return compiler._compile_restored_word(
        replace(source, observables=()) if source.observables else source.validate(),
        seed=19,
        initial_layout=layout,
        scalar_tail=scalar_tail,
    )


def _optimize_routed_program(
    physical: CircuitIR,
    coupling: CouplingMap | DirectedCouplingMap | LinkErrorRates,
    basis: tuple[str, ...],
    manager: PassManager,
    admitted: tuple[str, ...],
    optimization_level: int,
) -> tuple[CircuitIR, float]:
    """Apply physical passes and repair target constraints after each changed word."""
    authorized_width = physical.n_wires
    fixed_slots = tuple(range(authorized_width))
    legal_instructions = physical.instructions
    added_phase = 0.0

    def legalize(program: CircuitIR) -> CircuitIR:
        nonlocal legal_instructions, added_phase
        if program.n_wires != authorized_width:
            raise CompilationError("a routed pass changed the physical register width")
        if _same_round_value(program.instructions, legal_instructions):
            return program
        # Input operands already refer to physical slots. A fresh automatic
        # placement here could invalidate the published logical placement.
        restored = _compile_native_word(
            program,
            coupling,
            basis,
            fixed_slots,
            optimization_level,
            preserve_branch_anchors=True,
        )
        legal_instructions = restored.instructions
        added_phase += restored.phase + restored.restoration_phase
        return replace(
            restored.template,
            instructions=legal_instructions,
            observables=program.observables,
        )

    optimized = manager._to_fixed_point(
        physical,
        admitted,
        before_round=legalize,
        equivalent=_same_round_value,
    )
    # A pass may keep returning one spelling of a gate that the target uses
    # another spelling for. The exported word must still obey the target.
    return legalize(optimized), added_phase
