"""Local statevector numerical execution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.simulation.statevector.dense_fusion_cpu import (
    _cpu_cx_rzz_swap_fusion_enabled,
)
from flagquantum.simulation.statevector.diagonal_cpu import (
    _apply_disjoint_diagonal_regions_cpu,
)
from flagquantum.simulation.statevector.diagonal_matrix_dispatch import (
    _apply_diagonal_matrix,
)
from flagquantum.simulation.statevector.program import (
    _StatevectorCXSequenceRZZSwapStep,
    _StatevectorSwapSequenceStep,
)

from ...core.operators.schema import canonical_opcode
from ...core.runtime_config import RuntimeConfig, get_runtime_config, runtime_config
from ..gate_matrix import gate_matrix as _gate_matrix
from ..kernels.native_cpu.permutation import native_cpu_cx_rzz_swap_available
from ..kernels.native_cpu.rotation import native_cpu_hadamard_controlled_phase_available
from ._plan_cache import (
    _CXSequenceMasks,
    _StatevectorGraph,
    _StatevectorPlanCache,
    _StatevectorPreparation,
    statevector_cache_context,
    statevector_cache_key,
)
from .batching import (
    _cpu_statevector_batch_budget_for_program,
    _cpu_statevector_batch_chunk_size,
    _cpu_statevector_batch_chunk_size_for,
    _execute_statevector_batch_windows,
    _gate_parameters,
    _initial_state,
    _prepare_batched_rotation_matrices,
    _statevector_batch_input,
)
from .clifford_matching import (
    apply_native_clifford_matching,
    clifford_matching_output_reuse_enabled,
    native_clifford_matching_compile_enabled,
    native_clifford_matching_enabled,
)
from .controlled_phase import (
    _apply_controlled_phase_graph_cpu,
    _apply_hadamard_controlled_phase_graph_cpu,
    _controlled_phase_graph_factors_cpu,
)
from .cz_graph import _apply_cz_graph_cpu, _cached_cz_graph_signs, _cz_graph_signs_cpu
from .dense_fusion_cpu import _apply_cx_rzz_swap_sequence
from .execution_metrics import initial_runtime_metrics
from .fixed_layer_cpu import (
    apply_native_fixed_one_qubit_layer,
    initialize_native_product_state,
    native_fixed_layer_compile_enabled,
    native_fused_rotation_layer_compile_enabled,
    native_parameterized_layer_compile_enabled,
    native_rotation_clifford_fusion_enabled,
)
from .fusion_config import (
    _cpu_controlled_phase_decomposition_fusion_enabled,
    _cpu_controlled_phase_graph_fusion_enabled,
    _cpu_cz_graph_fusion_enabled,
    _cpu_disjoint_dense_max_wires,
    _cpu_hadamard_controlled_phase_fusion_enabled,
)
from .operations import (
    _CPU_DISJOINT_DENSE_MAX_WIRES,
    _CX_SEQUENCE_GATHER_MINIMUM_LENGTH,
    _apply_cx_permutation,
    _apply_cx_sequence_gather,
    _apply_fixed_permutation,
    _apply_matrix,
    _apply_rx_rz_loop,
    _apply_single_qubit_fixed,
    _apply_single_wire_matrix,
    _compile_statevector_program,
    _cpu_cross_wire_diagonal_fusion_enabled,
    _cpu_cx_sequence_gather_enabled,
    _cpu_disjoint_single_wire_fusion_enabled,
    _cpu_single_wire_elementwise_enabled,
    _cx_sequence_permutation_index,
    _diagonal_region,
    _environment_flag,
    _fused_constant_matrix,
    _fused_gate_matrix,
    _has_constant_fused_operands,
    _StatevectorCrossWireDiagonalStep,
    _StatevectorCXSequenceStep,
    _StatevectorDenseRegion,
    _StatevectorDisjointDenseStep,
    _StatevectorFusedGateStep,
    _StatevectorGateStep,
    _StatevectorProgramStep,
    _StatevectorRXRZLoopStep,
    _triton_parameterized_single_qubit_matrix_enabled,
    _triton_ry_rz_pair_enabled,
    _triton_single_qubit_loop_enabled,
    _triton_single_qubit_matrix_enabled,
)
from .product_state import (
    _cpu_product_state_clifford_matching_enabled,
    _cpu_product_state_deferred_swap_enabled,
    _cpu_product_state_execution_enabled,
    _cpu_product_state_fixed_clifford_enabled,
    _cpu_product_state_swap_remapping_enabled,
    execute_product_state_program,
    execute_zero_state_product_prefix,
    product_state_execution_is_beneficial,
)
from .program import (
    _native_zero_state_prefix_length,
    _preallocated_batch_assembly_beneficial,
    _StatevectorCliffordMatchingStep,
    _StatevectorControlledPhaseDecompositionStep,
    _StatevectorControlledPhaseGraphStep,
    _StatevectorCZGraphStep,
    _StatevectorHadamardControlledPhaseGraphStep,
)
from .statistics import _StatevectorExecutionStatistics

if TYPE_CHECKING:
    from ...circuit import Circuit

_CUDA_GRAPH_PAGEABLE_COPY = (
    "Cannot copy between CPU and CUDA tensors during CUDA graph capture "
    "unless the CPU tensor is pinned."
)


@dataclass
class _StatevectorWorkspace:
    """Scratch storage for one IR execution."""

    n_qubits: int
    bsz: int
    device: torch.device
    dtype: torch.dtype
    runtime_config: RuntimeConfig
    _inputs: torch.Tensor | None = None
    _initial_state_workspace: torch.Tensor | None = None
    _initial_state_batch_window_workspace: torch.Tensor | None = None
    _backend_programs: dict[tuple[object, ...], tuple[_StatevectorProgramStep, ...]] = (
        field(default_factory=dict)
    )
    _statevector_constant_parameters: dict[
        tuple[int, str, torch.dtype, int], torch.Tensor
    ] = field(default_factory=dict)
    _statevector_cx_masks: dict[
        tuple[tuple[int, ...], tuple[int, ...], str],
        _CXSequenceMasks,
    ] = field(default_factory=dict)
    _statevector_fused_matrices: dict[
        tuple[int, str, torch.dtype, int], torch.Tensor
    ] = field(default_factory=dict)
    _last_statevector_runtime: _StatevectorExecutionStatistics = field(
        default_factory=_StatevectorExecutionStatistics
    )

    def initial_state(self) -> torch.Tensor:
        return _initial_state(self)


def _cx_sequence_masks(
    circuit: Circuit | _StatevectorWorkspace,
    step: _StatevectorCXSequenceStep,
    device: torch.device,
) -> _CXSequenceMasks:
    key = (step.controls, step.targets, str(device))
    cached = circuit._statevector_cx_masks.get(key)
    if cached is None:
        controls = torch.tensor(
            [1 << (circuit.n_qubits - 1 - wire) for wire in step.controls],
            dtype=torch.int64,
            device=device,
        )
        targets = torch.tensor(
            [1 << (circuit.n_qubits - 1 - wire) for wire in step.targets],
            dtype=torch.int64,
            device=device,
        )
        cached = (controls, targets, controls.flip(0), targets.flip(0))
        circuit._statevector_cx_masks[key] = cached
    return cached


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


def _use_elementwise_single_wire(
    state: torch.Tensor,
    wires: Sequence[int],
) -> bool:
    """Whether the elementwise kernel is the one to apply this matrix with.

    Two tests, and neither is decorative. The kernel was measured on CPU only,
    and the CUDA path has its own single-qubit kernels, so the device test is
    what keeps an unmeasured device off the route; this host has no CUDA device,
    so no circuit can reach the branch it guards, and as a named predicate the
    condition is still an expression a test can evaluate on a ``meta`` tensor.
    The qubit count is the kernel's whole domain: it combines the two amplitudes
    that differ in one qubit, and it has no meaning for a gate spanning more.

    A diagonal single-qubit matrix is in the domain too. The kernel is the general
    single-qubit kernel, so a diagonal matrix is a case it handles, and on this host
    it is the faster of the two: at 20 qubits a diagonal single-qubit region takes
    1.211 ms here against 1.392 ms through ``_apply_diagonal_matrix``.
    """

    return (
        len(wires) == 1
        and state.device.type == "cpu"
        and _cpu_single_wire_elementwise_enabled()
    )


def _apply_gate_matrix(
    state: torch.Tensor,
    matrix: torch.Tensor,
    wires: Sequence[int],
    n_wires: int,
    *,
    uses_diagonal_kernel: bool,
    layout: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> torch.Tensor:
    """Apply an already-built matrix through its admitted numerical kernel.

    The diagonal flag expresses an established matrix property. The optional
    elementwise CPU route stays behind its policy because it can differ from
    bmm by an ulp; see the Statevector README for the layout and precision rules.
    """

    if _use_elementwise_single_wire(state, wires):
        return _apply_single_wire_matrix(state, matrix, wires[0], n_wires)
    apply_gate = _apply_diagonal_matrix if uses_diagonal_kernel else _apply_matrix
    return apply_gate(state, matrix, wires, n_wires, layout=layout)


def _apply_fused_gate_step(
    circuit: Circuit | _StatevectorWorkspace,
    step: _StatevectorFusedGateStep,
    state: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    rx_ry_rz_matrices: dict[int, torch.Tensor],
    rotation_matrices: dict[int, torch.Tensor],
) -> torch.Tensor:
    if (
        state.is_cuda
        and state.dtype == torch.complex64
        and _triton_ry_rz_pair_enabled((state.shape[0], state.shape[1]))
        and tuple(item.name for item in step.instructions) == ("ry", "rz")
    ):
        ry_angles = _gate_parameters(
            circuit,
            step.instructions[0],
            state,
            parameter_bindings,
        )
        rz_angles = _gate_parameters(
            circuit,
            step.instructions[1],
            state,
            parameter_bindings,
        )
        if (
            ry_angles is not None
            and rz_angles is not None
            and not state.requires_grad
            and not ry_angles.requires_grad
            and not rz_angles.requires_grad
        ):
            from .ry_rz_dispatch import _apply_cataloged_ry_rz_pair

            circuit._last_statevector_runtime["triton_ry_rz_pair_executed"] += 1
            result: torch.Tensor = _apply_cataloged_ry_rz_pair(
                state,
                ry_angles,
                rz_angles,
                wire=step.wires[0],
                n_wires=circuit.n_qubits,
            )
            return result

    constant_matrix = _fused_constant_matrix(
        step, state, parameter_bindings, circuit._statevector_fused_matrices
    )
    if (
        constant_matrix is not None
        and len(step.wires) == 1
        and state.is_cuda
        and state.dtype == torch.complex64
        and _triton_single_qubit_matrix_enabled()
    ):
        from .single_qubit_matrix_dispatch import _apply_cataloged_single_qubit_matrix

        circuit._last_statevector_runtime["triton_single_qubit_matrix_regions"] += 1
        result = _apply_cataloged_single_qubit_matrix(
            state,
            constant_matrix,
            wire=step.wires[0],
            n_wires=circuit.n_qubits,
        )
        return result

    matrix = _fused_step_matrix(
        circuit,
        step,
        state,
        parameter_bindings,
        rx_ry_rz_matrices,
        rotation_matrices,
    )
    if (
        state.is_cuda
        and state.dtype == torch.complex64
        and len(step.wires) == 1
        and _triton_single_qubit_matrix_enabled()
        and (
            not matrix.requires_grad
            or _triton_parameterized_single_qubit_matrix_enabled()
        )
    ):
        from .single_qubit_matrix_dispatch import _apply_cataloged_single_qubit_matrix

        circuit._last_statevector_runtime["triton_single_qubit_matrix_regions"] += 1
        result = _apply_cataloged_single_qubit_matrix(
            state,
            matrix,
            wire=step.wires[0],
            n_wires=circuit.n_qubits,
        )
        return result
    return _apply_gate_matrix(
        state,
        matrix,
        step.wires,
        circuit.n_qubits,
        uses_diagonal_kernel=step.diagonal,
        layout=step.layout,
    )


def _fused_step_matrix(
    circuit: Circuit | _StatevectorWorkspace,
    step: _StatevectorFusedGateStep,
    state: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    rx_ry_rz_matrices: dict[int, torch.Tensor],
    rotation_matrices: dict[int, torch.Tensor],
) -> torch.Tensor:
    matrix = rotation_matrices.get(id(step))
    if matrix is None:
        matrix = rx_ry_rz_matrices.get(id(step))
    if matrix is None:
        matrix = _fused_constant_matrix(
            step, state, parameter_bindings, circuit._statevector_fused_matrices
        )
    if matrix is None:
        matrix = _fused_gate_matrix(
            step,
            bsz=state.shape[0],
            device=state.device,
            dtype=state.dtype,
            parameter_bindings=parameter_bindings,
        )
    return matrix


def _batched_kronecker_product(
    matrices: Sequence[torch.Tensor], *, batch_size: int
) -> torch.Tensor:
    """Build a batched Kronecker product without materializing batch pairs."""

    expanded: list[torch.Tensor] = []
    for matrix in matrices:
        if matrix.ndim == 2:
            matrix = matrix.unsqueeze(0)
        if matrix.shape[0] == 1 and batch_size != 1:
            matrix = matrix.expand(batch_size, -1, -1)
        if (
            matrix.ndim != 3
            or matrix.shape[0] != batch_size
            or matrix.shape[1] != matrix.shape[2]
        ):
            raise ValueError("matrix must be square and shared or batched")
        expanded.append(matrix)
    if not expanded:
        raise ValueError("at least one dense matrix is required")
    product = expanded[0]
    for matrix in expanded[1:]:
        rows, columns = product.shape[-2:]
        matrix_rows, matrix_columns = matrix.shape[-2:]
        product = (product[:, :, None, :, None] * matrix[:, None, :, None, :]).reshape(
            batch_size,
            rows * matrix_rows,
            columns * matrix_columns,
        )
    return product


def _apply_disjoint_dense_step(
    circuit: Circuit | _StatevectorWorkspace,
    step: _StatevectorDisjointDenseStep,
    state: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    rx_ry_rz_matrices: dict[int, torch.Tensor],
    rotation_matrices: dict[int, torch.Tensor],
) -> torch.Tensor:
    matrices = tuple(
        _dense_region_matrix(
            circuit,
            region,
            state,
            parameter_bindings,
            rx_ry_rz_matrices,
            rotation_matrices,
        )
        for region in step.regions
    )
    wires = tuple(
        wire
        for region in step.regions
        for wire in (
            region.instruction.wires
            if isinstance(region, _StatevectorGateStep)
            else region.wires
        )
    )
    if (
        state.device.type == "cpu"
        and state.shape[0] >= 64
        and torch.is_grad_enabled()
        and len(wires) >= 4
        and len(wires) == len(matrices)
        and circuit.n_qubits <= 2 * len(wires)
        and (state.requires_grad or any(matrix.requires_grad for matrix in matrices))
    ):
        # Applying disjoint one-qubit matrices separately avoids the dense
        # Kronecker product and its batched matrix-gradient computation.
        for wire, matrix in zip(wires, matrices, strict=True):
            state = _apply_matrix(state, matrix, (wire,), circuit.n_qubits)
        return state
    matrix = _batched_kronecker_product(matrices, batch_size=state.shape[0])
    return _apply_matrix(state, matrix, wires, circuit.n_qubits)


def _dense_region_matrix(
    circuit: Circuit | _StatevectorWorkspace,
    region: _StatevectorDenseRegion,
    state: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    rx_ry_rz_matrices: dict[int, torch.Tensor],
    rotation_matrices: dict[int, torch.Tensor],
) -> torch.Tensor:
    if isinstance(region, _StatevectorGateStep):
        return _gate_matrix(
            region.instruction,
            bsz=state.shape[0],
            device=state.device,
            dtype=state.dtype,
            parameter_bindings=parameter_bindings,
        )
    return _fused_step_matrix(
        circuit,
        region,
        state,
        parameter_bindings,
        rx_ry_rz_matrices,
        rotation_matrices,
    )


def _apply_cx_sequence(
    circuit: Circuit | _StatevectorWorkspace,
    step: _StatevectorCXSequenceStep,
    state: torch.Tensor,
) -> torch.Tensor:
    """Apply a compiled CX sequence through the available local kernel."""

    if (
        state.device.type == "flagos"
        and state.dtype == torch.complex128
        and state.shape[-1] >= 1 << 22
    ):
        from .cx_fp64_autograd import apply_cx_sequence

        return apply_cx_sequence(state, step.controls, step.targets, circuit.n_qubits)
    if state.is_cuda and state.dtype == torch.complex64:
        from .cx_sequence_dispatch import _apply_cataloged_cx_sequence

        control_masks, target_masks, reverse_control_masks, reverse_target_masks = (
            _cx_sequence_masks(circuit, step, state.device)
        )
        return _apply_cataloged_cx_sequence(
            state,
            control_masks=control_masks,
            target_masks=target_masks,
            reverse_control_masks=reverse_control_masks,
            reverse_target_masks=reverse_target_masks,
            n_wires=circuit.n_qubits,
        )
    if (
        _cpu_cx_sequence_gather_enabled()
        and len(step.controls) >= _CX_SEQUENCE_GATHER_MINIMUM_LENGTH
    ):
        return _apply_cx_sequence_gather(
            state, step.controls, step.targets, circuit.n_qubits
        )
    for control, target in zip(step.controls, step.targets, strict=True):
        state = _apply_cx_permutation(state, (control, target), circuit.n_qubits)
    return state


def _apply_cross_wire_diagonal_step(
    circuit: Circuit | _StatevectorWorkspace,
    step: _StatevectorCrossWireDiagonalStep,
    state: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
) -> torch.Tensor:
    """Build qubit-disjoint diagonals, then broadcast their product once."""

    wire_groups: list[tuple[int, ...]] = []
    diagonals: list[torch.Tensor] = []
    for region in step.regions:
        if isinstance(region, _StatevectorGateStep):
            instruction = region.instruction
            wires = tuple(instruction.wires)
            matrix = _gate_matrix(
                instruction,
                bsz=state.shape[0],
                device=state.device,
                dtype=state.dtype,
                parameter_bindings=parameter_bindings,
            )
        else:
            wires = region.wires
            constant_matrix = _fused_constant_matrix(
                region, state, parameter_bindings, circuit._statevector_fused_matrices
            )
            if constant_matrix is None:
                matrix = _fused_gate_matrix(
                    region,
                    bsz=state.shape[0],
                    device=state.device,
                    dtype=state.dtype,
                    parameter_bindings=parameter_bindings,
                )
            else:
                matrix = constant_matrix
        wire_groups.append(wires)
        diagonals.append(torch.diagonal(matrix, dim1=-2, dim2=-1))
    return _apply_disjoint_diagonal_regions_cpu(
        state, diagonals, wire_groups, circuit.n_qubits
    )


def _execute_statevector_program(
    circuit: Circuit | _StatevectorWorkspace,
    program: Sequence[_StatevectorProgramStep],
    output: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    *,
    owns_input: bool = False,
) -> torch.Tensor:
    """Execute a compiled program for one full batch or bounded batch window."""
    output, program, owns_input = execute_zero_state_product_prefix(
        program, output, parameter_bindings, circuit.n_qubits, owns_input
    )
    batched_rx_ry_rz_matrices, batched_rotation_matrices = (
        _prepare_batched_rotation_matrices(
            circuit,
            program,
            output,
            parameter_bindings,
        )
    )
    circuit._last_statevector_runtime["batched_rx_ry_rz_regions"] = len(
        batched_rx_ry_rz_matrices
    )
    circuit._last_statevector_runtime["batched_rotation_sequence_regions"] = len(
        batched_rotation_matrices
    )
    prefix_length = (
        _native_zero_state_prefix_length(program, circuit.n_qubits) if owns_input else 0
    )
    initialized = bool(
        prefix_length
        and initialize_native_product_state(
            program[:prefix_length],
            output,
            n_qubits=circuit.n_qubits,
            matrix_builder=lambda region, state: _dense_region_matrix(
                circuit,
                region,
                state,
                parameter_bindings,
                batched_rx_ry_rz_matrices,
                batched_rotation_matrices,
            ),
        )
    )
    if initialized:
        program = program[prefix_length:]
        circuit._last_statevector_runtime["native_cpu_product_state_initialization"] = 1
    elif owns_input:
        output.zero_()
        output[:, 0] = 1
    reuse_clifford_output = clifford_matching_output_reuse_enabled(program)
    owns_output = owns_input
    clifford_scratch: torch.Tensor | None = None
    cx_rzz_swap_scratch: torch.Tensor | None = None
    for step in program:
        if isinstance(step, _StatevectorCliffordMatchingStep):
            native_output, clifford_scratch = apply_native_clifford_matching(
                step,
                output,
                n_qubits=circuit.n_qubits,
                scratch=clifford_scratch,
                reuse_output=reuse_clifford_output,
                owns_state=owns_output,
                mapping_builder=_cx_sequence_permutation_index,
            )
            if native_output is not None:
                output = native_output
                owns_output = True
                circuit._last_statevector_runtime[
                    "native_cpu_clifford_matching_regions"
                ] += 1
                continue
            for control, target in zip(step.controls, step.targets, strict=True):
                output = _apply_cx_permutation(
                    output, (control, target), circuit.n_qubits
                )
            if step.cz_edges:
                signs, wires = _cz_graph_signs_cpu(step.cz_edges, device=output.device)
                output = _apply_cz_graph_cpu(
                    output,
                    signs,
                    wires,
                    circuit.n_qubits,
                    inplace=owns_output or bool(step.controls),
                )
            owns_output = True
            continue
        if isinstance(step, _StatevectorControlledPhaseGraphStep):
            factors, wires = _controlled_phase_graph_factors(circuit, step, output)
            output = _apply_controlled_phase_graph_cpu(
                output, factors, wires, circuit.n_qubits, inplace=owns_output
            )
            owns_output = True
            continue
        if isinstance(step, _StatevectorHadamardControlledPhaseGraphStep):
            factors, wires = _controlled_phase_graph_factors(circuit, step, output)
            output = _apply_hadamard_controlled_phase_graph_cpu(
                output,
                factors,
                wires,
                step.target,
                circuit.n_qubits,
                inplace=owns_output,
            )
            owns_output = True
            continue
        if isinstance(step, _StatevectorCZGraphStep):
            signs, wires = _cached_cz_graph_signs(
                circuit._statevector_fused_matrices,
                step,
                circuit.n_qubits,
                output.device,
            )
            output = _apply_cz_graph_cpu(
                output, signs, wires, circuit.n_qubits, inplace=owns_output
            )
            continue
        if isinstance(step, _StatevectorControlledPhaseDecompositionStep):
            output = _apply_diagonal_matrix(
                output,
                _controlled_phase_decomposition_matrix(circuit, step, output),
                (step.control, step.target),
                circuit.n_qubits,
            )
            continue
        if isinstance(step, _StatevectorDisjointDenseStep):
            native_output = apply_native_fixed_one_qubit_layer(
                step,
                output,
                n_qubits=circuit.n_qubits,
                owns_state=owns_output,
                parameter_bindings=parameter_bindings,
                matrix_builder=lambda region, state: _dense_region_matrix(
                    circuit,
                    region,
                    state,
                    parameter_bindings,
                    batched_rx_ry_rz_matrices,
                    batched_rotation_matrices,
                ),
            )
            if native_output is not None:
                output = native_output
                owns_output = True
                if step.native_parameterized:
                    circuit._last_statevector_runtime[
                        "native_cpu_parameterized_one_qubit_layer_regions"
                    ] += 1
                else:
                    circuit._last_statevector_runtime[
                        "native_cpu_one_qubit_layer_regions"
                    ] += 1
                continue
            fallback_steps = (
                tuple(
                    _StatevectorDisjointDenseStep(step.regions[start : start + 4])
                    for start in range(0, len(step.regions), 4)
                )
                if (step.native_preferred or step.native_parameterized)
                and len(step.regions) > 4
                else (step,)
            )
            for fallback_step in fallback_steps:
                output = _apply_disjoint_dense_step(
                    circuit,
                    fallback_step,
                    output,
                    parameter_bindings,
                    batched_rx_ry_rz_matrices,
                    batched_rotation_matrices,
                )
            owns_output = True
            continue
        if isinstance(step, _StatevectorCrossWireDiagonalStep):
            output = _apply_cross_wire_diagonal_step(
                circuit,
                step,
                output,
                parameter_bindings,
            )
            continue
        if isinstance(step, _StatevectorCXSequenceStep):
            output = _apply_cx_sequence(circuit, step, output)
            continue
        if isinstance(step, _StatevectorCXSequenceRZZSwapStep):
            previous = output
            output = _apply_cx_rzz_swap_sequence(
                step,
                output,
                circuit.n_qubits,
                scratch=cx_rzz_swap_scratch,
            )
            if owns_output and output.data_ptr() != previous.data_ptr():
                cx_rzz_swap_scratch = previous
            owns_output = True
            continue
        if isinstance(step, _StatevectorSwapSequenceStep):
            from .swap_sequence_dispatch import _apply_swap_sequence_step

            output = _apply_swap_sequence_step(
                output,
                swaps=step.swaps,
                n_qubits=circuit.n_qubits,
            )
            owns_output = True
            continue
        if isinstance(step, _StatevectorRXRZLoopStep):
            output = _apply_rx_rz_loop(
                output,
                step,
                circuit.n_qubits,
                parameter_bindings,
            )
            continue
        if isinstance(step, _StatevectorFusedGateStep):
            output = _apply_fused_gate_step(
                circuit,
                step,
                output,
                parameter_bindings,
                batched_rx_ry_rz_matrices,
                batched_rotation_matrices,
            )
            continue
        instruction = step.instruction
        name = canonical_opcode(instruction.name)
        if name in {"ccx", "cswap"}:
            from .reversible_3q_dispatch import _try_apply_cataloged_reversible_3q

            first_qubit, second_qubit, third_qubit = instruction.wires
            dispatched = _try_apply_cataloged_reversible_3q(
                output,
                qubits=(first_qubit, second_qubit, third_qubit),
                n_qubits=circuit.n_qubits,
                opcode=name,
            )
            if dispatched is not None:
                output = dispatched
                continue
        carries_matrix = instruction.matrix is not None
        if not carries_matrix and name == "ccx" and output.device.type == "cpu":
            output = _apply_fixed_permutation(
                output,
                name,
                instruction.wires,
                circuit.n_qubits,
                inplace=owns_output,
            )
            owns_output = True
            continue
        if not carries_matrix and name in {"x", "cx", "swap"}:
            output = _apply_fixed_permutation(
                output, name, instruction.wires, circuit.n_qubits
            )
        elif not carries_matrix and name == "y":
            output = _apply_single_qubit_fixed(
                output, name, instruction.wires[0], circuit.n_qubits
            )
        else:
            if name in {"rxx", "ryy", "rzz"}:
                parameters = _gate_parameters(
                    circuit,
                    instruction,
                    output,
                    parameter_bindings,
                )
                if parameters is not None:
                    from .pauli_rotation_dispatch import (
                        _try_apply_cataloged_pauli_rotation,
                    )

                    dispatched = _try_apply_cataloged_pauli_rotation(
                        output,
                        parameters[:, 0],
                        qubits=instruction.wires,
                        n_qubits=circuit.n_qubits,
                        opcode=name,
                    )
                    if dispatched is not None:
                        output = dispatched
                        continue
            matrix = _gate_matrix(
                instruction,
                bsz=output.shape[0],
                device=output.device,
                dtype=output.dtype,
                parameter_bindings=parameter_bindings,
            )
            if name == "ry" and not carries_matrix:
                from .rotation_autograd import try_apply_ry_rotation

                rotated = try_apply_ry_rotation(
                    circuit,
                    instruction,
                    output,
                    matrix,
                    parameter_bindings,
                    carries_matrix,
                )
                if rotated is not None:
                    output = rotated
                    continue
            output = _apply_gate_matrix(
                output,
                matrix,
                instruction.wires,
                circuit.n_qubits,
                uses_diagonal_kernel=_diagonal_region((instruction,)),
                layout=step.layout,
            )
    return output


def state(circuit: Circuit, *, refresh: bool = False) -> torch.Tensor:
    """Execute one Circuit and retain its current state."""

    if circuit._state_cache is not None and not refresh:
        return circuit._state_cache
    instructions = circuit._statevector_instructions()
    output = _execute_statevector(circuit, instructions)
    circuit._state_cache = output
    return output


def _execute_statevector(
    circuit: Circuit | _StatevectorWorkspace,
    instructions: Sequence[Instruction],
) -> torch.Tensor:
    with runtime_config(circuit.runtime_config):
        binding_source = getattr(circuit, "_parameter_bindings", None)
        parameter_bindings = None if binding_source is None else binding_source.values()
        device = torch.device(circuit.device)
        enable_cpu_controlled_phase_decomposition = (
            device.type == "cpu"
            and _cpu_controlled_phase_decomposition_fusion_enabled()
        )
        enable_cpu_controlled_phase_graph = (
            enable_cpu_controlled_phase_decomposition
            and _cpu_controlled_phase_graph_fusion_enabled()
        )
        enable_cpu_hadamard_controlled_phase = bool(
            enable_cpu_controlled_phase_graph
            and _cpu_hadamard_controlled_phase_fusion_enabled()
            and native_cpu_hadamard_controlled_phase_available()
        )
        product_state_candidate = (
            _cpu_product_state_execution_enabled()
            and circuit._inputs is None
            and circuit.bsz == 1
            and device.type == "cpu"
            and circuit.n_qubits >= 16
        )
        product_swap_remapping = _cpu_product_state_swap_remapping_enabled()
        product_clifford_matching = _cpu_product_state_clifford_matching_enabled()
        product_native_clifford_matching = bool(
            product_state_candidate
            and product_clifford_matching
            and native_clifford_matching_enabled()
        )
        product_program: tuple[_StatevectorProgramStep, ...] = ()
        if product_state_candidate:
            product_program_key = (
                "cpu_product_state",
                enable_cpu_controlled_phase_decomposition,
                enable_cpu_controlled_phase_graph,
                enable_cpu_hadamard_controlled_phase,
                product_clifford_matching,
                product_native_clifford_matching,
            )
            cached_product_program = cast(
                tuple[_StatevectorProgramStep, ...] | None,
                circuit._backend_programs.get(product_program_key),
            )
            if cached_product_program is None:
                product_program = _compile_statevector_program(
                    instructions,
                    circuit.n_qubits,
                    enable_triton_loop=False,
                    enable_cpu_controlled_phase_decomposition=(
                        enable_cpu_controlled_phase_decomposition
                    ),
                    enable_cpu_controlled_phase_graph=(
                        enable_cpu_controlled_phase_graph
                    ),
                    enable_cpu_hadamard_controlled_phase=(
                        enable_cpu_hadamard_controlled_phase
                    ),
                    enable_cpu_disjoint_clifford_matching=product_clifford_matching,
                    enable_cpu_native_clifford_matching=(
                        product_native_clifford_matching
                    ),
                )
                circuit._backend_programs[product_program_key] = product_program
            else:
                product_program = cached_product_program
        if product_state_candidate and product_state_execution_is_beneficial(
            product_program,
            circuit.n_qubits,
            enable_swap_remapping=product_swap_remapping,
        ):
            product_runtime = initial_runtime_metrics(
                product_program, enable_triton_loop=False
            )
            output = execute_product_state_program(
                product_program,
                n_qubits=circuit.n_qubits,
                device=device,
                dtype=circuit.dtype,
                parameter_bindings=parameter_bindings,
                enable_swap_remapping=product_swap_remapping,
                enable_deferred_swap=_cpu_product_state_deferred_swap_enabled(),
                enable_fixed_clifford=_cpu_product_state_fixed_clifford_enabled(),
                enable_clifford_matching=product_clifford_matching,
                constant_cache=circuit._statevector_fused_matrices,
                execution_statistics=product_runtime,
            )
            circuit._last_statevector_runtime = product_runtime
            circuit._last_statevector_runtime["batched_rx_ry_rz_regions"] = 0
            circuit._last_statevector_runtime["batched_rotation_sequence_regions"] = 0
            return output
        (
            batch_size,
            initial_window_size,
            uses_bounded_zero_state,
            owns_zero_state,
            output,
        ) = _statevector_batch_input(circuit)
        enable_triton_loop = (
            _triton_single_qubit_loop_enabled()
            and output.is_cuda
            and output.dtype == torch.complex64
        )
        enable_cpu_cross_wire_diagonal = (
            output.device.type == "cpu" and _cpu_cross_wire_diagonal_fusion_enabled()
        )
        from .swap_sequence_dispatch import _swap_sequence_policy

        (
            enable_cpu_swap_sequence,
            enable_triton_swap_sequence,
            swap_sequence_fusion_bounds,
        ) = _swap_sequence_policy(output)
        enable_cpu_cz_graph = (
            output.device.type == "cpu" and _cpu_cz_graph_fusion_enabled()
        )
        enable_cpu_disjoint_single_wire = (
            output.device.type == "cpu"
            and _cpu_disjoint_single_wire_fusion_enabled()
            and not _cpu_single_wire_elementwise_enabled()
        )
        enable_cpu_native_fixed_one_qubit_layer = native_fixed_layer_compile_enabled(
            instructions,
            parameter_bindings,
            output,
            batch_size=batch_size,
        )
        enable_cpu_native_parameterized_one_qubit_layer = (
            native_parameterized_layer_compile_enabled(
                instructions,
                parameter_bindings,
                output,
                batch_size=batch_size,
            )
        )
        enable_cpu_cx_rzz_swap = bool(
            enable_cpu_native_parameterized_one_qubit_layer
            and _cpu_cx_rzz_swap_fusion_enabled()
            and native_cpu_cx_rzz_swap_available()
        )
        native_fused_rotation_layer = native_fused_rotation_layer_compile_enabled()
        native_scalar_fused_rotation_layer = bool(
            batch_size == 1 and enable_cpu_native_parameterized_one_qubit_layer
        )
        enable_cpu_native_clifford_matching = native_clifford_matching_compile_enabled(
            instructions,
            parameter_bindings,
            output,
            batch_size=batch_size,
        )
        max_cpu_two_wire_regions = (
            2 if enable_cpu_disjoint_single_wire and batch_size >= 2 else 1
        )
        max_cpu_dense_wires = (
            _cpu_disjoint_dense_max_wires(
                circuit.n_qubits,
                batch_size,
                output.dtype,
            )
            if enable_cpu_disjoint_single_wire
            else _CPU_DISJOINT_DENSE_MAX_WIRES
        )
        program_key = (
            "statevector",
            "triton_rx_rz_loop",
            enable_triton_loop,
            "cpu_cross_wire_diagonal",
            enable_cpu_cross_wire_diagonal,
            "cpu_cz_graph",
            enable_cpu_cz_graph,
            "cpu_disjoint_single_wire",
            enable_cpu_disjoint_single_wire,
            "cpu_native_fixed_one_qubit_layer",
            enable_cpu_native_fixed_one_qubit_layer,
            "cpu_native_parameterized_one_qubit_layer",
            enable_cpu_native_parameterized_one_qubit_layer,
            "cpu_native_fused_rotation_layer",
            native_fused_rotation_layer,
            "cpu_native_scalar_fused_rotation_layer",
            native_scalar_fused_rotation_layer,
            "cpu_native_clifford_matching",
            enable_cpu_native_clifford_matching,
            "cpu_native_rotation_clifford_fusion",
            native_rotation_clifford_fusion_enabled(),
            "cpu_swap_sequence",
            enable_cpu_swap_sequence,
            "triton_swap_sequence",
            enable_triton_swap_sequence,
            "swap_sequence_fusion_bounds",
            swap_sequence_fusion_bounds,
            "cpu_hadamard_controlled_phase",
            enable_cpu_hadamard_controlled_phase,
            "cpu_cx_rzz_swap",
            enable_cpu_cx_rzz_swap,
            "cpu_controlled_phase_decomposition",
            enable_cpu_controlled_phase_decomposition,
            "cpu_controlled_phase_graph",
            enable_cpu_controlled_phase_graph,
            "cpu_disjoint_dense_max_two_wire_regions",
            max_cpu_two_wire_regions,
            "cpu_disjoint_dense_max_wires",
            max_cpu_dense_wires,
        )
        program = circuit._backend_programs.get(program_key)
        if program is None:
            program = _compile_statevector_program(
                instructions,
                circuit.n_qubits,
                enable_triton_loop=enable_triton_loop,
                enable_cpu_cross_wire_diagonal=enable_cpu_cross_wire_diagonal,
                enable_cpu_cz_graph=enable_cpu_cz_graph,
                enable_cpu_disjoint_single_wire=enable_cpu_disjoint_single_wire,
                enable_cpu_native_fixed_one_qubit_layer=(
                    enable_cpu_native_fixed_one_qubit_layer
                ),
                enable_cpu_native_parameterized_one_qubit_layer=(
                    enable_cpu_native_parameterized_one_qubit_layer
                ),
                enable_cpu_native_fused_rotation_layer=native_fused_rotation_layer,
                enable_cpu_native_scalar_fused_rotation_layer=(
                    native_scalar_fused_rotation_layer
                ),
                enable_cpu_native_clifford_matching=(
                    enable_cpu_native_clifford_matching
                ),
                enable_cpu_native_rotation_clifford_fusion=native_rotation_clifford_fusion_enabled(),
                swap_fusion_bounds=swap_sequence_fusion_bounds,
                enable_cpu_hadamard_controlled_phase=(
                    enable_cpu_hadamard_controlled_phase
                ),
                enable_cpu_cx_rzz_swap=enable_cpu_cx_rzz_swap,
                enable_cpu_controlled_phase_decomposition=(
                    enable_cpu_controlled_phase_decomposition
                ),
                enable_cpu_controlled_phase_graph=enable_cpu_controlled_phase_graph,
                max_two_wire_regions=max_cpu_two_wire_regions,
                max_dense_wires=max_cpu_dense_wires,
            )
            circuit._backend_programs[program_key] = program
        circuit._last_statevector_runtime = initial_runtime_metrics(
            program, enable_triton_loop=enable_triton_loop
        )
        batch_chunk_budget = _cpu_statevector_batch_budget_for_program(program)
        batch_chunk_size = _cpu_statevector_batch_chunk_size_for(
            batch_size=batch_size,
            amplitudes=2**circuit.n_qubits,
            element_size=output.element_size(),
            device_type=output.device.type,
            budget_bytes=batch_chunk_budget,
        )
        if not uses_bounded_zero_state:
            batch_chunk_size = min(
                batch_chunk_size, _cpu_statevector_batch_chunk_size(output)
            )
        batch_chunk_count = (batch_size + batch_chunk_size - 1) // batch_chunk_size
        runtime = circuit._last_statevector_runtime
        runtime["statevector_batch_chunk_size"] = batch_chunk_size
        runtime["statevector_batch_chunk_count"] = batch_chunk_count
        runtime["statevector_batch_chunk_budget_bytes"] = batch_chunk_budget
        if batch_chunk_count == 1:
            runtime["statevector_batch_assembly"] = "single_window"
            output = _execute_statevector_program(
                circuit,
                program,
                output,
                parameter_bindings,
                owns_input=owns_zero_state,
            )
        else:
            preallocate = _preallocated_batch_assembly_beneficial(program)
            output, assembly = _execute_statevector_batch_windows(
                output,
                circuit=circuit,
                program=program,
                batch_size=batch_size,
                chunk_size=batch_chunk_size,
                bounded_zero_state=uses_bounded_zero_state,
                owns_zero_state=owns_zero_state,
                preallocate=preallocate,
                execute=lambda window, owns_input: _execute_statevector_program(
                    circuit,
                    program,
                    window,
                    parameter_bindings,
                    owns_input=owns_input,
                ),
            )
            runtime["statevector_batch_assembly"] = assembly
    return output


def _statevector_graph_program(
    workspace: _StatevectorWorkspace,
) -> tuple[_StatevectorProgramStep, ...] | None:
    if len(workspace._backend_programs) != 1:
        return None
    (steps,) = workspace._backend_programs.values()
    device_name = str(torch.cuda.current_stream(workspace.device).device)
    if steps and all(
        (
            isinstance(step, _StatevectorCXSequenceStep)
            and (step.controls, step.targets, device_name)
            in workspace._statevector_cx_masks
        )
        or (
            isinstance(step, _StatevectorFusedGateStep)
            and len(step.wires) == 1
            and _has_constant_fused_operands(step)
            and (id(step), device_name, workspace.dtype, workspace.bsz)
            in workspace._statevector_fused_matrices
        )
        for step in steps
    ):
        return steps
    return None


def _capture_statevector_graph(
    workspace: _StatevectorWorkspace,
    steps: tuple[_StatevectorProgramStep, ...],
) -> _StatevectorGraph | None:
    """Capture the program, or return None after a verified recoverable refusal."""
    # Keep capture-only allocations and scratch out of the eager workspace.
    workspace = replace(
        workspace,
        _statevector_constant_parameters={},
        _statevector_fused_matrices=workspace._statevector_fused_matrices.copy(),
        _statevector_cx_masks=workspace._statevector_cx_masks.copy(),
    )
    with torch.cuda.device(workspace.device):
        stream = torch.cuda.Stream(device=workspace.device)
        stream.wait_stream(torch.cuda.current_stream(workspace.device))
        # These inputs were allocated on the caller's stream. The graph reads
        # them on its own stream even if a later call replaces the plan entry.
        for matrix in workspace._statevector_fused_matrices.values():
            matrix.record_stream(stream)
        for masks in workspace._statevector_cx_masks.values():
            for mask in masks:
                mask.record_stream(stream)
        graph = torch.cuda.CUDAGraph()
        workspace._last_statevector_runtime = initial_runtime_metrics(
            steps, enable_triton_loop=False
        )
        failure = None
        output = None
        # Some versions of torch.cuda.graph restore their stream only after
        # capture_end succeeds. The outer stream guard restores it either way.
        with (
            runtime_config(workspace.runtime_config),
            torch.cuda.stream(stream),
        ):
            try:
                with torch.cuda.graph(
                    graph, stream=stream, capture_error_mode="thread_local"
                ):
                    try:
                        _, _, _, owns_input, initial = _statevector_batch_input(
                            workspace
                        )
                        output = _execute_statevector_program(
                            workspace, steps, initial, None, owns_input=owns_input
                        )
                    except RuntimeError as error:
                        failure = error
            except RuntimeError as cleanup_error:
                if failure is not None:
                    raise failure from cleanup_error
                raise
            if failure is not None:
                # PyTorch rejects this transfer before calling into CUDA. A
                # successful capture end and synchronization permit an eager retry.
                if not str(failure).startswith(_CUDA_GRAPH_PAGEABLE_COPY):
                    raise failure
                try:
                    still_capturing = torch.cuda.is_current_stream_capturing()
                    if not still_capturing:
                        stream.synchronize()
                except RuntimeError as health_error:
                    raise failure from health_error
                if still_capturing:
                    raise failure
                # Release the partial graph and scratch held by the traceback.
                failure.__traceback__ = None
                return None
    assert output is not None
    return _StatevectorGraph(graph, stream, output)


def run_local_statevector(
    program: CircuitIR,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    initial_state: torch.Tensor | None = None,
    cache: _StatevectorPlanCache | None = None,
) -> torch.Tensor:
    """Execute validated IR on one resolved device without Runtime policy."""

    if not isinstance(program, CircuitIR):
        raise TypeError("program must be a CircuitIR")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if (
        initial_state is None
        and batch_size == 1
        and device.type == "cpu"
        and dtype == torch.complex128
        and "construction_basis_workspace_prefix" in program.metadata
    ):
        from .basis_workspace import compact_workspace_state

        compact = compact_workspace_state(program)
        if compact is not None:
            return compact

    from ...circuit import _statevector_instructions

    if (
        cache is not None
        and cache.owned_program is not None
        and cache.owned_program is not program
    ):
        cache = None
    context = (
        statevector_cache_context(
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            initial_state=initial_state,
        )
        if cache is not None
        else None
    )
    prepared = cache.entry if cache is not None else None
    if prepared is not None and prepared.key.context != context:
        prepared = None
    capturing = False
    if context is not None and device.type == "cuda":
        with torch.cuda.device(device):
            capturing = torch.cuda.is_current_stream_capturing()
    use_graph = (
        prepared is not None
        and not prepared.graph_capture_failed
        and device.type == "cuda"
        and dtype == torch.complex64
        and batch_size == 1
        and initial_state is None
        and torch.is_inference_mode_enabled()
        and _environment_flag("FQ_CUDA_STATEVECTOR_GRAPH", default=False)
        and not torch.is_autocast_enabled("cuda")
        and not _triton_ry_rz_pair_enabled((batch_size, 2**program.n_wires))
        and _triton_single_qubit_matrix_enabled()
        and not capturing
    )
    if (
        use_graph
        and cache is not None
        and cache.owned_program is program
        and prepared is not None
        and prepared.graph is not None
    ):
        return prepared.graph.replay()

    key = (
        statevector_cache_key(program.instructions, context)
        if context is not None
        else None
    )
    if prepared is not None and prepared.key != key:
        prepared = None
        use_graph = False
    if use_graph and prepared is not None and prepared.graph is not None:
        return prepared.graph.replay()

    workspace = _StatevectorWorkspace(
        n_qubits=program.n_wires,
        bsz=batch_size,
        device=device,
        dtype=dtype,
        runtime_config=get_runtime_config().with_overrides(
            complex_dtype=str(dtype).removeprefix("torch.")
        ),
        _inputs=initial_state,
    )
    instructions = _statevector_instructions(program.instructions)
    if cache is None or key is None:
        return _execute_statevector(workspace, instructions)

    if prepared is not None:
        workspace._backend_programs = prepared.programs.copy()
        workspace._statevector_fused_matrices = prepared.constants.copy()
        workspace._statevector_cx_masks = prepared.cx_masks.copy()
    steps = _statevector_graph_program(workspace) if use_graph else None
    capture_failed = prepared is not None and prepared.graph_capture_failed
    graph = None
    if steps is not None:
        graph = _capture_statevector_graph(workspace, steps)
        capture_failed = graph is None
    output = (
        _execute_statevector(workspace, instructions)
        if graph is None
        else graph.replay()
    )
    if capturing:
        return output
    # A run can use a product program and its dense alternative. Drop prior
    # variants when execution policy changes instead of growing the cache.
    if len(workspace._backend_programs) <= 2:
        cache.entry = _StatevectorPreparation(
            key,
            workspace._backend_programs,
            workspace._statevector_fused_matrices,
            workspace._statevector_cx_masks,
            graph=graph,
            graph_capture_failed=capture_failed,
        )
    else:
        cache.entry = None
    return output


__all__ = ("run_local_statevector", "state")
