"""Private CPU statevector batch sizing and parameter-window helpers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from numbers import Number
from threading import Lock
from typing import TYPE_CHECKING, Any

import torch

from flagquantum.core.ir.circuit import Instruction

from ..gate_matrix import _parameter_batch_window
from .operations import (
    _batched_rotation_sequence_matrices,
    _batched_rx_ry_rz_matrices,
    _environment_flag,
    _gate_parameter_tensor,
    _triton_single_qubit_matrix_enabled,
)
from .program import (
    _direct_batch_assembly_beneficial,
    _has_constant_fused_operands,
    _preallocated_batch_assembly_beneficial,
    _statevector_program_has_constant_operands,
    _StatevectorControlledPhaseGraphStep,
    _StatevectorCrossWireDiagonalStep,
    _StatevectorCXSequenceStep,
    _StatevectorCZGraphStep,
    _StatevectorDisjointDenseStep,
    _StatevectorFusedGateStep,
    _StatevectorProgramStep,
)

if TYPE_CHECKING:
    from ...circuit import Circuit
    from .local import _StatevectorWorkspace


# The Apple-arm64 18-qubit/batch-32 corpus measured this budget at 1.05x-1.27x
# over one monolithic batch across all five representative workloads. This is a
# logical state budget, not a process-RSS promise; individual kernels still own
# their temporary storage.
_CPU_STATEVECTOR_BATCH_CHUNK_BUDGET_BYTES = 64 * 1024 * 1024

# The 18-qubit/batch-32 complex128 memory corpus measured 32 MiB windows as a
# lower-RSS win for preallocated CX-sequence, cross-qubit-diagonal, and
# controlled-phase-graph programs. Direct-assembly programs retain the general
# budget because smaller windows regressed their end-to-end timing.
_CPU_STATEVECTOR_BATCH_REDUCED_CHUNK_BUDGET_BYTES = 32 * 1024 * 1024


def _cpu_statevector_batch_chunking_enabled() -> bool:
    """Whether wide CPU parameter batches may execute in bounded windows."""

    return bool(_environment_flag("FQ_CPU_STATEVECTOR_BATCH_CHUNKING", default=True))


def _cpu_statevector_batch_bounded_initial_state_enabled() -> bool:
    """Whether wide zero-state batches materialize only one execution window."""

    return bool(
        _environment_flag(
            "FQ_CPU_STATEVECTOR_BATCH_BOUNDED_INITIAL_STATE", default=True
        )
    )


def _cpu_statevector_owned_zero_state_enabled() -> bool:
    """Whether execution may initialize and consume a private zero-state buffer."""

    return bool(_environment_flag("FQ_CPU_STATEVECTOR_OWNED_ZERO_STATE", default=True))


def _cpu_statevector_batch_preallocated_assembly_enabled() -> bool:
    """Whether inference windows write directly into their final result."""

    return bool(
        _environment_flag(
            "FQ_CPU_STATEVECTOR_BATCH_PREALLOCATED_ASSEMBLY", default=True
        )
    )


def _cpu_statevector_batch_direct_assembly_enabled() -> bool:
    """Whether owned final slices may also serve as execution windows."""

    return bool(
        _environment_flag("FQ_CPU_STATEVECTOR_BATCH_DIRECT_ASSEMBLY", default=True)
    )


def _cpu_statevector_batch_adaptive_budget_enabled() -> bool:
    """Whether measured program classes may use the smaller memory budget."""

    return bool(
        _environment_flag("FQ_CPU_STATEVECTOR_BATCH_ADAPTIVE_BUDGET", default=True)
    )


def _cpu_statevector_batch_budget_for_program(
    program: Sequence[_StatevectorProgramStep],
) -> int:
    """Return the measured logical-state budget for one compiled program."""

    reduced_candidate = _preallocated_batch_assembly_beneficial(program) and any(
        isinstance(
            step,
            (
                _StatevectorCXSequenceStep,
                _StatevectorControlledPhaseGraphStep,
                _StatevectorCrossWireDiagonalStep,
                _StatevectorCZGraphStep,
            ),
        )
        for step in program
    )
    if reduced_candidate and _cpu_statevector_batch_adaptive_budget_enabled():
        return min(
            _CPU_STATEVECTOR_BATCH_CHUNK_BUDGET_BYTES,
            _CPU_STATEVECTOR_BATCH_REDUCED_CHUNK_BUDGET_BYTES,
        )
    return _CPU_STATEVECTOR_BATCH_CHUNK_BUDGET_BYTES


def _execute_statevector_batch_windows(
    output: torch.Tensor,
    *,
    circuit: Circuit | _StatevectorWorkspace,
    program: Sequence[_StatevectorProgramStep],
    batch_size: int,
    chunk_size: int,
    bounded_zero_state: bool,
    owns_zero_state: bool,
    preallocate: bool,
    execute: Callable[[torch.Tensor, bool], torch.Tensor],
) -> tuple[torch.Tensor, str]:
    """Execute bounded windows and avoid retaining them before final assembly."""

    direct = bool(
        bounded_zero_state
        and preallocate
        and _direct_batch_assembly_beneficial(program, circuit.n_qubits)
        and _cpu_statevector_batch_direct_assembly_enabled()
    )
    if bounded_zero_state:
        output = _materialize_bounded_zero_state(
            circuit,
            batch_size=batch_size,
            window_size=chunk_size,
            direct=direct,
        )
    chunks: list[torch.Tensor] = []
    assembled: torch.Tensor | None = output if direct else None
    for start in range(0, batch_size, chunk_size):
        stop = min(start + chunk_size, batch_size)
        window = (
            output[start:stop]
            if direct or not bounded_zero_state
            else output[: stop - start]
        )
        with _parameter_batch_window(start, stop, batch_size):
            chunk = execute(window, direct or owns_zero_state)
        if direct:
            if chunk.data_ptr() != window.data_ptr():
                window.copy_(chunk)
            continue
        if assembled is None and not chunks:
            if (
                preallocate
                and _cpu_statevector_batch_preallocated_assembly_enabled()
                and not chunk.requires_grad
            ):
                assembled = torch.empty(
                    (batch_size, *chunk.shape[1:]),
                    dtype=chunk.dtype,
                    device=chunk.device,
                )
        if assembled is None:
            chunks.append(chunk)
        else:
            assembled[start:stop].copy_(chunk)
    if assembled is None:
        return torch.cat(chunks, dim=0), "functional_cat"
    return assembled, "direct_preallocated" if direct else "preallocated_copy"


def _cpu_statevector_batch_chunk_size_for(
    *,
    batch_size: int,
    amplitudes: int,
    element_size: int,
    device_type: str,
    budget_bytes: int | None = None,
) -> int:
    """Return the rows whose logical state fits the measured working-set budget."""

    if (
        device_type != "cpu"
        or batch_size <= 1
        or not _cpu_statevector_batch_chunking_enabled()
    ):
        return batch_size
    row_bytes = int(amplitudes) * int(element_size)
    budget = (
        _CPU_STATEVECTOR_BATCH_CHUNK_BUDGET_BYTES
        if budget_bytes is None
        else int(budget_bytes)
    )
    return min(
        batch_size,
        max(1, budget // row_bytes),
    )


def _cpu_statevector_batch_chunk_size(state: torch.Tensor) -> int:
    """Return the rows whose logical state fits the measured working-set budget."""

    return _cpu_statevector_batch_chunk_size_for(
        batch_size=int(state.shape[0]),
        amplitudes=int(state.shape[1]),
        element_size=int(state.element_size()),
        device_type=state.device.type,
    )


def _initial_state_batch_window(
    circuit: Circuit | _StatevectorWorkspace, batch_size: int
) -> torch.Tensor:
    """Return a cached zero-state window without materializing the full batch."""

    workspace = circuit._initial_state_batch_window_workspace
    expected_shape = (int(batch_size), 2**circuit.n_qubits)
    if workspace is None or tuple(workspace.shape) != expected_shape:
        workspace = torch.zeros(
            expected_shape,
            dtype=circuit.dtype,
            device=circuit.device,
        )
        workspace[:, 0] = 1
        circuit._initial_state_batch_window_workspace = workspace
    return workspace


def _statevector_batch_input(
    circuit: Circuit | _StatevectorWorkspace,
) -> tuple[int, int, bool, bool, torch.Tensor]:
    """Resolve logical batch size and the smallest safe execution input."""

    batch_size = (
        int(circuit._inputs.shape[0])
        if circuit._inputs is not None and circuit._inputs.ndim > 1
        else int(circuit.bsz)
    )
    initial_window_size = _cpu_statevector_batch_chunk_size_for(
        batch_size=batch_size,
        amplitudes=2**circuit.n_qubits,
        element_size=torch.empty((), dtype=circuit.dtype).element_size(),
        device_type=torch.device(circuit.device).type,
    )
    uses_bounded_zero_state = (
        _cpu_statevector_batch_bounded_initial_state_enabled()
        and circuit._inputs is None
        and initial_window_size < batch_size
    )
    owns_zero_state = bool(
        circuit._inputs is None
        and not uses_bounded_zero_state
        and _cpu_statevector_owned_zero_state_enabled()
    )
    if uses_bounded_zero_state:
        output = torch.empty(
            (initial_window_size, 0), dtype=circuit.dtype, device=circuit.device
        )
    elif owns_zero_state:
        output = torch.empty(
            (batch_size, 2**circuit.n_qubits),
            dtype=circuit.dtype,
            device=circuit.device,
        )
    else:
        output = circuit.initial_state()
    return (
        batch_size,
        initial_window_size,
        uses_bounded_zero_state,
        owns_zero_state,
        output,
    )


def _materialize_bounded_zero_state(
    circuit: Circuit | _StatevectorWorkspace,
    *,
    batch_size: int,
    window_size: int,
    direct: bool,
) -> torch.Tensor:
    """Create either the reusable input window or the owned final result."""

    if not direct:
        return _initial_state_batch_window(circuit, window_size)
    return torch.empty(
        (batch_size, 2**circuit.n_qubits),
        dtype=circuit.dtype,
        device=circuit.device,
    )


def _initial_state(circuit: Circuit | _StatevectorWorkspace) -> torch.Tensor:
    """Resolve or create a Circuit's local statevector input."""

    if circuit._inputs is not None:
        resolved = circuit._inputs.to(device=circuit.device, dtype=circuit.dtype)
        return resolved.reshape(1, -1) if resolved.ndim == 1 else resolved
    workspace = circuit._initial_state_workspace
    if workspace is None:
        workspace = torch.zeros(
            circuit.bsz,
            2**circuit.n_qubits,
            dtype=circuit.dtype,
            device=circuit.device,
        )
        workspace[:, 0] = 1
        circuit._initial_state_workspace = workspace
    return workspace


def _gate_parameters(
    circuit: Circuit | _StatevectorWorkspace,
    instruction: Instruction,
    state: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
) -> torch.Tensor | None:
    cacheable = parameter_bindings is None and all(
        isinstance(value, Number) for value in instruction.params.values()
    )
    if not cacheable:
        return _gate_parameter_tensor(
            instruction,
            state,
            parameter_bindings=parameter_bindings,
        )
    key = (id(instruction), str(state.device), state.dtype, int(state.shape[0]))
    cached = circuit._statevector_constant_parameters.get(key)
    if cached is None:
        cached = _gate_parameter_tensor(instruction, state, parameter_bindings=None)
        if cached is not None:
            circuit._statevector_constant_parameters[key] = cached
    return cached


def _rotation_region_angles(
    circuit: Circuit | _StatevectorWorkspace,
    steps: Sequence[_StatevectorFusedGateStep],
    state: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
) -> torch.Tensor | None:
    """Collect batched angles, or decline fusion when a parameter is unavailable."""

    packed = _bound_scalar_rotation_angles(steps, state, parameter_bindings)
    if packed is not None:
        return packed
    regions: list[torch.Tensor] = []
    for step in steps:
        parameters = tuple(
            _gate_parameters(circuit, instruction, state, parameter_bindings)
            for instruction in step.instructions
        )
        angles: list[torch.Tensor] = []
        for parameter in parameters:
            if parameter is None:
                return None
            angles.append(parameter[:, 0])
        regions.append(torch.stack(angles, dim=-1))
    return torch.stack(regions, dim=0) if regions else None


def _bound_scalar_rotation_angles(
    steps: Sequence[_StatevectorFusedGateStep],
    state: torch.Tensor,
    bindings: tuple[torch.Tensor, ...] | None,
) -> torch.Tensor | None:
    """Pack compiled scalar slots once instead of materializing each gate column."""
    if bindings is None or not steps:
        return None
    count = len(steps[0].instructions)
    if not count:
        return None
    dtype = torch.float64 if state.dtype == torch.complex128 else torch.float32
    device = state.device
    values = []
    for step in steps:
        if len(step.instructions) != count:
            return None
        for instruction in step.instructions:
            slots: tuple[int, ...] = getattr(instruction, "parameter_slots", ())
            if len(slots) != 1 or slots[0] < 0:
                return None
            value = bindings[slots[0]]
            if value.ndim != 0 or value.dtype != dtype or value.device != device:
                return None
            values.append(value)
    return (
        torch.stack(values).reshape(len(steps), 1, count).expand(-1, state.shape[0], -1)
    )


_ROTATION_PREP_PLAN_CACHE: OrderedDict[
    tuple[int, bool],
    tuple[object, tuple[Any, ...], tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...]],
] = OrderedDict()
_ROTATION_PREP_PLAN_CACHE_LOCK = Lock()
_ROTATION_PREP_PLAN_CACHE_CAPACITY = 32


def _rotation_preparation_plan(
    program: Sequence[_StatevectorProgramStep],
    uses_triton_constant_matrices: bool,
) -> tuple[tuple[Any, ...], tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...]]:
    """Cache the program structure that rotation preparation classifies."""

    key = (id(program), bool(uses_triton_constant_matrices))
    cacheable = _statevector_program_has_constant_operands(program)
    if cacheable:
        with _ROTATION_PREP_PLAN_CACHE_LOCK:
            entry = _ROTATION_PREP_PLAN_CACHE.get(key)
            if entry is not None and entry[0] is program:
                _ROTATION_PREP_PLAN_CACHE.move_to_end(key)
                return entry[1], entry[2]
    matrix_steps = tuple(
        region
        for step in program
        # Standalone Triton steps use their constant matrix before consulting
        # the batched matrices. Nested dense regions have a different consumer.
        if not (
            uses_triton_constant_matrices
            and isinstance(step, _StatevectorFusedGateStep)
            and len(step.wires) == 1
            and _has_constant_fused_operands(step)
        )
        for region in (
            step.regions
            if isinstance(
                step,
                (_StatevectorCrossWireDiagonalStep, _StatevectorDisjointDenseStep),
            )
            else (step,)
        )
    )
    fused_matrix_steps = tuple(
        (step, tuple(item.name for item in step.instructions))
        for step in matrix_steps
        if isinstance(step, _StatevectorFusedGateStep)
    )
    rx_ry_rz_steps = tuple(
        step
        for step, names in fused_matrix_steps
        if names == ("rx", "ry", "rz") and len(step.wires) == 1
    )
    rotation_patterns = {
        names
        for _, names in fused_matrix_steps
        if len(names) >= 2 and all(name in {"rx", "ry", "rz"} for name in names)
    }
    rotation_groups = tuple(
        (
            names,
            tuple(
                step for step, step_names in fused_matrix_steps if step_names == names
            ),
        )
        for names in rotation_patterns
    )
    if cacheable:
        with _ROTATION_PREP_PLAN_CACHE_LOCK:
            _ROTATION_PREP_PLAN_CACHE[key] = (
                program,
                rx_ry_rz_steps,
                rotation_groups,
            )
            _ROTATION_PREP_PLAN_CACHE.move_to_end(key)
            while len(_ROTATION_PREP_PLAN_CACHE) > _ROTATION_PREP_PLAN_CACHE_CAPACITY:
                _ROTATION_PREP_PLAN_CACHE.popitem(last=False)
    return rx_ry_rz_steps, rotation_groups


def _prepare_batched_rotation_matrices(
    circuit: Circuit | _StatevectorWorkspace,
    program: Sequence[_StatevectorProgramStep],
    state: torch.Tensor,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Build the per-step rotation matrices the local program loop reuses."""

    uses_triton_constant_matrices = (
        parameter_bindings is None
        and state.is_cuda
        and state.dtype == torch.complex64
        and _triton_single_qubit_matrix_enabled()
    )
    rx_ry_rz_steps, rotation_groups = _rotation_preparation_plan(
        program, uses_triton_constant_matrices
    )
    rx_ry_rz_matrices: dict[int, torch.Tensor] = {}
    if rx_ry_rz_steps:
        region_angles = _rotation_region_angles(
            circuit, rx_ry_rz_steps, state, parameter_bindings
        )
        if region_angles is not None:
            matrices = _batched_rx_ry_rz_matrices(region_angles).to(dtype=state.dtype)
            rx_ry_rz_matrices = {
                id(step): matrices[index] for index, step in enumerate(rx_ry_rz_steps)
            }

    rotation_matrices: dict[int, torch.Tensor] = {}
    for names, rotation_steps in rotation_groups:
        region_angles = _rotation_region_angles(
            circuit, rotation_steps, state, parameter_bindings
        )
        if region_angles is None:
            continue
        matrices = _batched_rotation_sequence_matrices(
            region_angles,
            names=names,
            dtype=state.dtype,
        )
        rotation_matrices.update(
            {id(step): matrices[index] for index, step in enumerate(rotation_steps)}
        )
    return rx_ry_rz_matrices, rotation_matrices
