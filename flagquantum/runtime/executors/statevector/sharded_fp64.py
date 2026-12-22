"""Use native double precision for rank-local matrices in a forward sweep."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.kernels.catalog import KernelPrecision, KernelRequest
from flagquantum.simulation.kernels.dispatch import _load_cataloged_tensor_kernel

from .kernel_dispatch import (
    KernelDecision,
    KernelDispatchEvidence,
    select_cataloged_triton_kernel,
)
from .local_gate_dispatch import (
    _streaming_shard_supported,
    _triton_local_1q_requested,
    _triton_local_cx_requested,
)

if TYPE_CHECKING:
    from .forward_sweep import _ShardedForwardSweep


def decisions(shape: tuple[int, int]) -> dict[int, KernelDecision]:
    """Resolve the two matrix launchers once for this sweep."""
    if not _streaming_shard_supported(shape):
        return {}
    routes = {}
    for width, implementation, enabled in (
        (1, "FQKI-TRITON-SV-022-B", _triton_local_1q_requested),
        (2, "FQKI-TRITON-SV-023-B", _triton_local_cx_requested),
    ):
        routes[width] = select_cataloged_triton_kernel(
            f"local_fp64_{width}q",
            request=KernelRequest(
                semantic_id=f"statevector.apply.batched_matrix_{width}q.local",
                device="cuda",
                dtype="complex128",
                precision=KernelPrecision(
                    ("complex128", "complex128"), "complex128", "float64", "float64"
                ),
                layout="flat_statevector_batched_matrix",
                direction="forward",
                addressing=("local",),
                providers=("triton",),
            ),
            implementation_id=implementation,
            requested=enabled(shape, sharded_forward=True),
            device_runtime_provider="pytorch",
            compiler_backend="cuda",
            capture_compiler_identity=True,
        )
    return routes


def apply_local(
    state: torch.Tensor,
    matrix: torch.Tensor,
    bits: tuple[int, ...],
    routes: dict[int, KernelDecision],
    evidence: KernelDispatchEvidence,
) -> torch.Tensor | None:
    """Compute a single contiguous shard without allocating basis indices."""
    decision = routes.get(len(bits))
    if decision is None or not decision.accelerated:
        return None
    width = 1 << len(bits)
    if (
        matrix.shape != (width, width)
        or matrix.device != state.device
        or matrix.dtype != state.dtype
        or len(set(bits)) != len(bits)
        or not all(0 <= bit < state.shape[1].bit_length() - 1 for bit in bits)
        or any(
            t.requires_grad or not t.is_contiguous() or t.is_conj() or t.is_neg()
            for t in (matrix, state)
        )
    ):
        return None
    launch = _load_cataloged_tensor_kernel(decision.require_implementation())
    result = launch(state, matrix.unsqueeze(0), *bits)
    evidence.record(decision)
    return result


def routes(sweep: _ShardedForwardSweep) -> dict[int, KernelDecision]:
    state = sweep.shard_state.amplitudes
    if (
        sweep.world_size <= 1
        or not sweep.local_output_in_place
        or state.device.type != "cuda"
        or torch.version.cuda is None
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
    ):
        return {}
    return decisions((state.shape[0], state.shape[1]))


def try_local(
    sweep: _ShardedForwardSweep, instruction: Instruction, matrix: torch.Tensor
) -> bool:
    if sweep._fp64_routes and (len(instruction.wires) == 1 or instruction.name == "cx"):
        state = sweep.shard_state.amplitudes
        local_bits = sweep.plan.n_qubits - len(sweep.plan.sharded_qubits)
        bits = tuple(local_bits - 1 - q for q in instruction.wires)
        updated = apply_local(
            state,
            matrix,
            bits,
            sweep._fp64_routes,
            sweep.kernel_dispatch_evidence,
        )
        if updated is not None:
            sweep.shard_state = replace(sweep.shard_state, amplitudes=updated)
            sweep.peak_scratch = max(sweep.peak_scratch, state.nbytes)
            sweep.local_count += 1
            return True
    return False
