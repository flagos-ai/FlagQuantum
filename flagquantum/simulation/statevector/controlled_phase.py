"""Compile exact portable controlled-phase decompositions for CPU execution."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, TypeAlias

import torch

from flagquantum.core.operators.schema import canonical_opcode

from ..kernels.native_cpu.rotation import fused_hadamard_controlled_phase_graph_
from .program import (
    _StatevectorControlledPhaseDecompositionStep,
    _StatevectorControlledPhaseGraphStep,
    _StatevectorGateStep,
    _StatevectorHadamardControlledPhaseGraphStep,
    _StatevectorPreCXStep,
    _StatevectorRXRZLoopStep,
)

if TYPE_CHECKING:
    from ...circuit import Circuit
    from .local import _StatevectorWorkspace

_ControlledPhaseStep: TypeAlias = (
    _StatevectorGateStep
    | _StatevectorRXRZLoopStep
    | _StatevectorControlledPhaseDecompositionStep
)


def _controlled_phase_decomposition_matrix(
    circuit: Circuit | _StatevectorWorkspace,
    step: _StatevectorControlledPhaseDecompositionStep,
    state: torch.Tensor,
) -> torch.Tensor:
    """Materialize and cache the exact diagonal of the fused five-gate region."""

    key = (id(step), str(state.device), state.dtype, int(state.shape[0]))
    cached = circuit._statevector_fused_matrices.get(key)
    if cached is None:
        real_dtype = torch.float32 if state.dtype == torch.complex64 else torch.float64
        angle = torch.tensor(
            step.half_angle / 2,
            device=state.device,
            dtype=real_dtype,
        )
        phases = torch.stack((-angle, -angle, -angle, 3 * angle))
        diagonal = torch.polar(torch.ones_like(phases), phases).to(dtype=state.dtype)
        cached = torch.diag(diagonal).detach()
        circuit._statevector_fused_matrices[key] = cached
    return cached


def _controlled_phase_graph_factors(
    circuit: Circuit | _StatevectorWorkspace,
    step: (
        _StatevectorControlledPhaseGraphStep
        | _StatevectorHadamardControlledPhaseGraphStep
    ),
    state: torch.Tensor,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Return cached factors for one compiled static controlled-phase graph."""

    key = (id(step), str(state.device), state.dtype, circuit.n_qubits)
    cached = circuit._statevector_fused_matrices.get(key)
    graph_wires = tuple(
        sorted(
            {wire for control, target, _ in step.edges for wire in (control, target)}
        )
    )
    if cached is None:
        cached, built_wires = _controlled_phase_graph_factors_cpu(
            step.edges,
            device=state.device,
            dtype=state.dtype,
        )
        if built_wires != graph_wires:
            raise RuntimeError(
                "compiled controlled-phase graph wire order changed unexpectedly"
            )
        circuit._statevector_fused_matrices[key] = cached
    return cached, graph_wires


def _constant_rz_angle(step: _StatevectorGateStep) -> float | None:
    """Return a scalar constant RZ angle, declining every ambiguous case."""

    instruction = step.instruction
    if (
        instruction.matrix is not None
        or canonical_opcode(instruction.name) != "rz"
        or len(instruction.wires) != 1
    ):
        return None
    angle = instruction.params.get("theta")
    if isinstance(angle, bool) or not isinstance(angle, Real):
        return None
    real_angle = float(angle)
    return real_angle if isfinite(real_angle) else None


def _fuse_controlled_phase_decompositions(
    program: Sequence[_StatevectorGateStep | _StatevectorRXRZLoopStep],
) -> list[_ControlledPhaseStep]:
    """Fuse the exact ``RZ-RZ-CX-RZ-CX`` controlled-phase decomposition.

    Only literal scalar angles with exact equality are accepted. Parameterized
    and approximately matching sequences deliberately remain on the general
    path so this optimization cannot infer an algebraic relation that the IR
    does not prove.
    """

    optimized: list[_ControlledPhaseStep] = []
    index = 0
    while index < len(program):
        window = program[index : index + 5]
        gate_window = tuple(
            step for step in window if isinstance(step, _StatevectorGateStep)
        )
        if len(gate_window) == 5:
            first, second, first_cx, inverse, second_cx = gate_window
            first_angle = _constant_rz_angle(first)
            second_angle = _constant_rz_angle(second)
            inverse_angle = _constant_rz_angle(inverse)
            first_cx_instruction = first_cx.instruction
            second_cx_instruction = second_cx.instruction
            control = first.instruction.wires[0]
            target = second.instruction.wires[0]
            if (
                control != target
                and first_angle is not None
                and second_angle == first_angle
                and inverse_angle == -first_angle
                and inverse.instruction.wires == (target,)
                and first_cx_instruction.matrix is None
                and second_cx_instruction.matrix is None
                and canonical_opcode(first_cx_instruction.name) == "cx"
                and canonical_opcode(second_cx_instruction.name) == "cx"
                and first_cx_instruction.wires == (control, target)
                and second_cx_instruction.wires == (control, target)
            ):
                optimized.append(
                    _StatevectorControlledPhaseDecompositionStep(
                        control=control,
                        target=target,
                        half_angle=first_angle,
                    )
                )
                index += 5
                continue
        optimized.append(program[index])
        index += 1
    return optimized


def _fuse_controlled_phase_graphs(
    program: Sequence[_StatevectorPreCXStep],
) -> list[_StatevectorPreCXStep]:
    """Combine consecutive static controlled phases into one weighted graph."""

    optimized: list[_StatevectorPreCXStep] = []
    index = 0
    while index < len(program):
        step = program[index]
        if not isinstance(step, _StatevectorControlledPhaseDecompositionStep):
            optimized.append(step)
            index += 1
            continue

        phase_steps: list[_StatevectorControlledPhaseDecompositionStep] = []
        cursor = index
        while cursor < len(program):
            candidate = program[cursor]
            if not isinstance(candidate, _StatevectorControlledPhaseDecompositionStep):
                break
            phase_steps.append(candidate)
            cursor += 1

        if len(phase_steps) < 2:
            optimized.extend(phase_steps)
        else:
            optimized.append(
                _StatevectorControlledPhaseGraphStep(
                    tuple(
                        (step.control, step.target, step.half_angle)
                        for step in phase_steps
                    )
                )
            )
        index = cursor
    return optimized


def _fuse_hadamard_controlled_phase_graphs(
    program: Sequence[_StatevectorPreCXStep],
) -> list[_StatevectorPreCXStep]:
    """Fuse exact QFT-style Hadamard and controlled-phase graph pairs."""

    optimized: list[_StatevectorPreCXStep] = []
    index = 0
    while index < len(program):
        window = program[index : index + 2]
        if len(window) == 2:
            hadamard, graph = window
            if (
                isinstance(hadamard, _StatevectorGateStep)
                and hadamard.instruction.matrix is None
                and not hadamard.instruction.params
                and canonical_opcode(hadamard.instruction.name) == "h"
                and len(hadamard.instruction.wires) == 1
                and isinstance(graph, _StatevectorControlledPhaseGraphStep)
            ):
                target = int(hadamard.instruction.wires[0])
                if graph.edges and all(
                    target in (int(control), int(edge_target))
                    for control, edge_target, _ in graph.edges
                ):
                    optimized.append(
                        _StatevectorHadamardControlledPhaseGraphStep(
                            target=target,
                            edges=graph.edges,
                        )
                    )
                    index += 2
                    continue
        optimized.append(program[index])
        index += 1
    return optimized


def _controlled_phase_graph_factors_cpu(
    edges: Sequence[tuple[int, int, float]],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Build exact amplitude factors for a static controlled-phase graph."""

    if dtype not in {torch.complex64, torch.complex128}:
        raise TypeError("controlled-phase graph requires a complex state dtype")
    graph_wires = tuple(
        sorted(
            {int(wire) for control, target, _ in edges for wire in (control, target)}
        )
    )
    if not graph_wires:
        raise ValueError("controlled-phase graph requires at least one edge")
    if any(int(control) == int(target) for control, target, _ in edges):
        raise ValueError("controlled-phase graph edges require distinct wires")

    positions = {wire: position for position, wire in enumerate(graph_wires)}
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    basis = torch.arange(1 << len(graph_wires), device=device, dtype=torch.int64)
    phases = torch.full(
        basis.shape,
        -sum(float(half_angle) / 2.0 for _, _, half_angle in edges),
        device=device,
        dtype=real_dtype,
    )
    for control, target, half_angle in edges:
        control_shift = len(graph_wires) - 1 - positions[int(control)]
        target_shift = len(graph_wires) - 1 - positions[int(target)]
        selected = ((basis >> control_shift) & 1) * ((basis >> target_shift) & 1)
        phases = phases + selected.to(real_dtype) * (2.0 * float(half_angle))
    factors = torch.polar(torch.ones_like(phases), phases).to(dtype=dtype)
    return factors, graph_wires


def _apply_controlled_phase_graph_cpu(
    state: torch.Tensor,
    factors: torch.Tensor,
    wires: Sequence[int],
    n_wires: int,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply precomputed controlled-phase graph factors in one state pass."""

    normalized_wires = tuple(int(wire) for wire in wires)
    if factors.ndim != 1 or factors.dtype != state.dtype:
        raise ValueError("controlled-phase graph factors must match the state dtype")
    if factors.numel() != 2 ** len(normalized_wires):
        raise ValueError("controlled-phase graph factors do not match the wire count")
    if len(set(normalized_wires)) != len(normalized_wires):
        raise ValueError("controlled-phase graph wires must be unique")
    if any(not 0 <= wire < int(n_wires) for wire in normalized_wires):
        raise ValueError("wire is outside the statevector")

    factor_shape = [1] + [1] * int(n_wires)
    for wire in normalized_wires:
        factor_shape[wire + 1] = 2
    tensor = state.reshape((state.shape[0],) + (2,) * int(n_wires))
    shaped_factors = factors.reshape(factor_shape)
    if (
        inplace
        and not state.requires_grad
        and not factors.requires_grad
        and os.getenv("FQ_CPU_INPLACE_DIAGONAL_GRAPHS", "1").strip().lower()
        not in {"0", "false", "off", "no"}
    ):
        tensor.mul_(shaped_factors)
        return state
    return (tensor * shaped_factors).reshape(state.shape)


def _apply_hadamard_controlled_phase_graph_cpu(
    state: torch.Tensor,
    factors: torch.Tensor,
    qubits: Sequence[int],
    target: int,
    n_qubits: int,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply a Hadamard and its following static phase graph together."""

    normalized_qubits = tuple(int(qubit) for qubit in qubits)
    target = int(target)
    if target not in normalized_qubits:
        raise ValueError("Hadamard target must belong to the controlled-phase graph")
    if factors.ndim != 1 or factors.dtype != state.dtype:
        raise ValueError("controlled-phase graph factors must match the state dtype")
    if factors.numel() != 2 ** len(normalized_qubits):
        raise ValueError("controlled-phase graph factors do not match the wire count")

    native_output = state if inplace else state.clone()
    qubit_tensor = torch.tensor(normalized_qubits, dtype=torch.int64)
    if fused_hadamard_controlled_phase_graph_(
        native_output,
        factors,
        qubit_tensor,
        target=target,
        n_qubits=n_qubits,
    ):
        return native_output

    state_shape = (state.shape[0],) + (2,) * int(n_qubits)
    factor_shape = [1] + [1] * int(n_qubits)
    for qubit in normalized_qubits:
        factor_shape[qubit + 1] = 2
    tensor = state.reshape(state_shape)
    low, high = tensor.unbind(dim=target + 1)
    low_factor, high_factor = factors.reshape(factor_shape).unbind(dim=target + 1)
    scale = math.sqrt(0.5)
    return torch.stack(
        ((low + high) * (scale * low_factor), (low - high) * (scale * high_factor)),
        dim=target + 1,
    ).reshape(state.shape)
