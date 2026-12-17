"""Plan scratch-free rank-local permutations and bounded gather fallbacks."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from flagquantum.simulation.kernels.dispatch import _load_cataloged_tensor_kernel
from flagquantum.simulation.kernels.triton.statevector.cx_linear import involution

from .shard_layers import following_rotations
from .shard_replay import reuse_segment

if TYPE_CHECKING:
    from .forward_sweep import _ShardedForwardSweep


def inplace_length(word: tuple[tuple[int, ...], ...], *, gather: bool) -> int:
    """Prefer a whole network. Try shorter prefixes only without a gather."""
    if len(word) < 4:
        return 0
    controls, targets = zip(*word, strict=True)
    if involution(controls, targets) is not None:
        return len(word)
    if gather:
        return 0
    # A bounded number of candidates avoids quadratic work on long chains.
    for n in (32, 16, 8, 4):
        if n < len(word) and involution(controls[:n], targets[:n]) is not None:
            return n
    return 0


def try_network(
    sweep: _ShardedForwardSweep, index: int, qubits: list[tuple[int, ...]]
) -> int | None:
    if (
        sweep.auto_cx_segment
        and len(qubits) < 4
        and not reuse_segment(sweep, len(qubits))
    ):
        return None
    state = sweep.shard_state.amplitudes
    local = sweep.plan.n_qubits - len(sweep.plan.sharded_qubits)
    word = tuple(tuple(local - 1 - w for w in pair) for pair in qubits)
    gather = not sweep.auto_cx_segment or state.numel() * state.element_size() <= min(
        sweep.exchange_buffer_bytes, 512 << 20
    )
    length = inplace_length(word, gather=gather) if sweep.auto_cx_segment else 0
    decision = sweep.cx_segment_decision
    apply = _load_cataloged_tensor_kernel(decision.require_implementation())
    if length:
        controls, targets = zip(*word[:length], strict=True)
        apply(
            state,
            control_bit_positions=controls,
            target_bit_positions=targets,
            output=state,
            inplace=True,
        )
        sweep.kernel_dispatch_evidence.record(
            replace(decision, feature="local_cx_inplace")
        )
        sweep.local_count += length
        return index + length
    if not gather:
        return None
    if sweep.cx_segment_scratch is None:
        try:
            sweep.cx_segment_scratch = torch.empty_like(state)
        except torch.OutOfMemoryError:
            sweep.auto_cx_segment = False
            return None
    controls, targets = zip(*word, strict=True)
    rotations = (
        following_rotations(sweep, index + len(word)) if sweep.shard_fusion else ()
    )
    apply(
        state,
        control_bit_positions=controls,
        target_bit_positions=targets,
        output=sweep.cx_segment_scratch,
        **({"rotations": rotations} if rotations else {}),
    )
    if rotations:
        decision = replace(decision, feature="local_cx_rotation")
    sweep.kernel_dispatch_evidence.record(decision)
    sweep.shard_state = replace(sweep.shard_state, amplitudes=sweep.cx_segment_scratch)
    sweep.cx_segment_scratch = state
    sweep.peak_scratch = max(sweep.peak_scratch, state.numel() * state.element_size())
    sweep.local_count += len(word) + len(rotations)
    return index + len(word) + len(rotations)
