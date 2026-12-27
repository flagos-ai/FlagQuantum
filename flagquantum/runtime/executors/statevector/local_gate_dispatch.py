"""Catalog-backed dispatch policy for the local single- and two-qubit kernels.

The plain local gates are the narrowest Triton family the statevector executor
connects, and two independent rules decide whether one is reached. The first is
a measured shape window per kernel, which a deployment can override by name.
The second is the flat local addressing contract: a shard past it must stay on
the index-based eager path, and that rule is not a window over a shape but a
bound over an element count, so a shard inside a window is still refused when it
is past the contract.

Both rules are declarations about a kernel rather than work the executor does,
so they live here beside the other families' policy modules and the forward
sweep, the reversible adjoint sweep, and their tests read them from one place.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from flagquantum.simulation.kernels.catalog import KernelRequest
from flagquantum.simulation.kernels.triton import FLAT_LOCAL_MAX_AMPLITUDES

from .kernel_dispatch import KernelDecision, select_cataloged_triton_kernel

if TYPE_CHECKING:
    from .forward_sweep import _ShardedForwardSweep

_TRITON_LOCAL_1Q_DEFAULT_SHAPES = frozenset((1, 1 << e) for e in (10, 16, 20, 24))
_TRITON_LOCAL_CX_DEFAULT_SHAPES = frozenset({(1, 1 << 24)})


def _flat_local_address_supported(amplitudes: torch.Tensor) -> bool:
    """Whether a Triton flat local-gate kernel may address this shard.

    The local kernels derive one linear element offset per amplitude pair, so a
    state past their address contract stays on the index-based eager path
    instead of faulting the CUDA context.
    """

    return int(amplitudes.numel()) <= FLAT_LOCAL_MAX_AMPLITUDES


def _streaming_shard_supported(shape: tuple[int, ...]) -> bool:
    """Whether a shard fits the streaming kernels' shape and address contract."""
    if len(shape) != 2:
        return False
    batch, count = shape
    # Both kernels use signed 32-bit offsets into interleaved real/imag parts.
    return batch == 1 and 1 << 20 <= count <= 1 << 30 and count.bit_count() == 1


def _streaming_shard(shape: tuple[int, ...]) -> bool:
    """Select batch-one shards with at least 8 MiB of complex64 amplitudes."""
    return _streaming_shard_supported(shape)


def _shard_fusion_shard(shape: tuple[int, ...]) -> bool:
    """Enable shard fusion for batch-one shards of at least 8 MiB."""
    return _streaming_shard_supported(shape)


def _prefer_separate_local_gates(width: int, decision: KernelDecision) -> bool:
    """Compare logical bytes per amplitude for independent, non-diagonal gates."""
    if not decision.accelerated or "FQ_STATEVECTOR_LOCAL_BLOCK_FUSION" in os.environ:
        return False
    # Each specialized gate reads and writes one complex64. The current
    # dense path gathers, multiplies and scatters, writing int64 indices
    # once and reading them for both gather and scatter. Ignore extra work
    # for building bases and the Kronecker matrix in this lower bound.
    separate_bytes = width * 2 * 8
    indexed_bytes = 3 * 2 * 8 + 3 * 8
    return separate_bytes < indexed_bytes


def _local_kernel_decision(sweep: _ShardedForwardSweep, *, cx: bool) -> KernelDecision:
    state = sweep.shard_state.amplitudes
    select = _triton_local_cx_decision if cx else _triton_local_1q_decision
    return select(
        runtime_supported=state.is_contiguous(),
        device_type=state.device.type,
        dtype=str(state.dtype).removeprefix("torch."),
        addressable=_flat_local_address_supported(state),
        shape=(int(state.shape[0]), int(state.shape[1])),
        sharded_forward=(
            (sweep.world_size > 1 or sweep._single_rank_tiles)
            and sweep.local_output_in_place
            and state.device.type == "cuda"
            and state.dtype == torch.complex64
        ),
    )


def _triton_local_1q_requested(
    shape: tuple[int, int], *, sharded_forward: bool = False
) -> bool:
    """Select the measured default window, while retaining an explicit override."""

    configured = os.getenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q")
    if configured is None:
        return shape in _TRITON_LOCAL_1Q_DEFAULT_SHAPES or (
            sharded_forward and _streaming_shard(shape)
        )
    return configured.strip().lower() in {"1", "true", "on", "yes"}


def _triton_local_cx_requested(
    shape: tuple[int, int], *, sharded_forward: bool = False
) -> bool:
    configured = os.getenv("FQ_STATEVECTOR_TRITON_LOCAL_CX")
    if configured is None:
        return shape in _TRITON_LOCAL_CX_DEFAULT_SHAPES or (
            sharded_forward and _streaming_shard(shape)
        )
    return configured.strip().lower() in {"1", "true", "on", "yes"}


def _triton_local_1q_decision(
    *,
    runtime_supported: bool = True,
    device_type: str,
    dtype: str,
    addressable: bool = True,
    shape: tuple[int, int],
    sharded_forward: bool = False,
) -> KernelDecision:
    return select_cataloged_triton_kernel(
        "local_1q",
        request=KernelRequest(
            semantic_id="statevector.apply.matrix_1q.local",
            device=device_type,
            dtype=dtype,
            layout="flat_statevector",
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        ),
        implementation_id="FQKI-TRITON-SV-001-A",
        requested=_triton_local_1q_requested(shape, sharded_forward=sharded_forward),
        runtime_supported=runtime_supported and addressable,
        device_runtime_provider="pytorch",
        compiler_backend="cuda",
        capture_compiler_identity=True,
    )


def _triton_local_cx_decision(
    *,
    runtime_supported: bool = True,
    device_type: str,
    dtype: str,
    addressable: bool = True,
    shape: tuple[int, int],
    sharded_forward: bool = False,
) -> KernelDecision:
    return select_cataloged_triton_kernel(
        "local_cx",
        request=KernelRequest(
            semantic_id="statevector.apply.cnot.local",
            device=device_type,
            dtype=dtype,
            layout="flat_statevector",
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        ),
        implementation_id="FQKI-TRITON-SV-002-A",
        requested=_triton_local_cx_requested(shape, sharded_forward=sharded_forward),
        runtime_supported=runtime_supported and addressable,
        device_runtime_provider="pytorch",
        compiler_backend="cuda",
        capture_compiler_identity=True,
    )


__all__ = (
    "_flat_local_address_supported",
    "_local_kernel_decision",
    "_shard_fusion_shard",
    "_triton_local_1q_decision",
    "_triton_local_1q_requested",
    "_triton_local_cx_decision",
    "_triton_local_cx_requested",
)
