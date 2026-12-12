"""Plan-owned preparation and replay for local statevectors."""

from __future__ import annotations

from dataclasses import replace
from itertools import chain
from typing import TYPE_CHECKING

import torch

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.core.runtime_config import get_runtime_config, runtime_config

from ._plan_cache import (
    _GraphReplay,
    _StatevectorCudaRuntime,
    _StatevectorPlanCache,
    _StatevectorPreparation,
    statevector_cache_context,
    statevector_cache_key,
)
from .batching import _statevector_batch_input
from .execution_metrics import initial_runtime_metrics
from .operations import (
    _environment_flag,
    _triton_ry_rz_pair_enabled,
    _triton_single_qubit_matrix_enabled,
)
from .program import (
    _has_constant_fused_operands,
    _StatevectorCXSequenceStep,
    _StatevectorFusedGateStep,
    _StatevectorProgramStep,
)

if TYPE_CHECKING:
    from .local import _StatevectorWorkspace


def _statevector_graph_program(
    workspace: _StatevectorWorkspace, cuda: _StatevectorCudaRuntime
) -> tuple[_StatevectorProgramStep, ...] | None:
    if len(workspace._backend_programs) != 1:
        return None
    (steps,) = workspace._backend_programs.values()
    device_name = str(cuda.current_stream(workspace.device).device)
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
    cuda: _StatevectorCudaRuntime,
) -> _GraphReplay | None:
    """Capture the program, or return None after a verified recoverable refusal."""
    # Keep capture-only allocations and scratch out of the eager workspace.
    workspace = replace(
        workspace,
        _statevector_constant_parameters={},
        _statevector_fused_matrices=workspace._statevector_fused_matrices.copy(),
        _statevector_cx_masks=workspace._statevector_cx_masks.copy(),
    )
    from . import local

    def execute() -> torch.Tensor:
        workspace._last_statevector_runtime = initial_runtime_metrics(
            steps, enable_triton_loop=False
        )
        with runtime_config(workspace.runtime_config):
            _, _, _, owns_input, initial = _statevector_batch_input(workspace)
            return local._execute_statevector_program(
                workspace, steps, initial, None, owns_input=owns_input
            )

    tensors = chain(
        workspace._statevector_fused_matrices.values(),
        chain.from_iterable(workspace._statevector_cx_masks.values()),
    )
    return cuda.capture(workspace.device, tensors, execute)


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
    from . import local

    if (
        cache is not None
        and cache.owned_program is not None
        and cache.owned_program is not program
    ):
        cache = None
    cuda = cache.cuda if cache is not None else None
    context = (
        statevector_cache_context(
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            initial_state=initial_state,
            cuda=cuda,
        )
        if cache is not None
        else None
    )
    prepared = cache.entry if cache is not None else None
    if prepared is not None and prepared.key.context != context:
        prepared = None
    capturing = False
    if context is not None and cuda is not None:
        capturing = cuda.is_capturing(device)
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

    workspace = local._StatevectorWorkspace(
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
        return local._execute_statevector(workspace, instructions)

    if prepared is not None:
        workspace._backend_programs = prepared.programs.copy()
        workspace._statevector_fused_matrices = prepared.constants.copy()
        workspace._statevector_cx_masks = prepared.cx_masks.copy()
    steps = (
        _statevector_graph_program(workspace, cuda)
        if use_graph and cuda is not None
        else None
    )
    capture_failed = prepared is not None and prepared.graph_capture_failed
    graph = None
    if steps is not None and cuda is not None:
        graph = _capture_statevector_graph(workspace, steps, cuda)
        capture_failed = graph is None
    output = (
        local._execute_statevector(workspace, instructions)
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
