"""Compile an offline topology and gate basis to executable CircuitIR."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import remainder, tau
from os import getpid
from threading import local

from ..core.classical.control import is_classical_control_instruction
from ..core.ir.circuit import CircuitIR, Instruction
from .artifacts.upstream_feedback_compilation import _compile_upstream_feedback
from .artifacts.upstream_static_compilation import (
    _prepare_native_topology,
    _PreparedNativeTopology,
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
) -> CircuitIR:
    """Compile against an explicit target and restore logical wire order."""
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
    feedback = any(
        is_classical_control_instruction(instruction)
        or instruction.name in {"measure", "reset", "classical_xor"}
        for instruction in source.instructions
    )
    key = (getpid(), coupling, basis, feedback)
    if getattr(_prepared, "key", None) != key:
        _prepared.compiler = _prepare_native_topology(
            coupling, basis, feedback=feedback
        )
        _prepared.key = key
    compiler: _PreparedNativeTopology = _prepared.compiler

    correction: tuple[Instruction, ...] = ()
    if feedback:
        compiled = _compile_upstream_feedback(
            replace(source, measurements=(), observables=()),
            compiler,
            initial_layout=layout,
        )
        initial, final = compiled.initial_layout, compiled.final_layout
        physical, _ = compiler._restore_layout_word(
            source, compiled.program.instructions, initial, final
        )
    else:
        physical, initial, final, phase, restore_phase = (
            compiler._compile_restored_word(
                replace(source, observables=()), seed=19, initial_layout=layout
            )
        )
        correction = scalar_phase_ir(0, remainder(phase + restore_phase, tau))

    return replace(
        physical,
        instructions=physical.instructions + correction,
        observables=source.observables,
        metadata={
            **physical.metadata,
            "native_topology_compilation": {
                "logical_qubits": tuple(range(source.n_wires)),
                "workspace_qubits": tuple(range(source.n_wires, physical.n_wires)),
                "workspace_initial_state": "standard_zero",
                "routed_initial_layout": initial,
                "routed_final_layout": final,
                "native_operation_count": len(physical.instructions),
            },
        },
    )
