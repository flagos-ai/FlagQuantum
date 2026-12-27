"""Tensor operations on local amplitudes and exchanged rank sectors."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .cpu_workspace import CPUStateWorkspace
from .index_basis import _basis_indices_for_wires


def _compose_gate_matrices(matrices: Sequence[torch.Tensor]) -> torch.Tensor:
    """Compose matrices in circuit execution order with batch broadcasting."""

    if not matrices:
        raise ValueError("at least one gate matrix is required")
    combined = matrices[0]
    for matrix in matrices[1:]:
        combined = matrix @ combined
    return combined


def _apply_local_controlled_(
    amplitudes: torch.Tensor,
    qubits: Sequence[int],
    local_bits: int,
    *,
    target_matrix: torch.Tensor | None = None,
) -> int:
    """Apply a target block in the active sector. None denotes a direct CX swap."""
    control, target = qubits
    tensor = amplitudes.view((amplitudes.shape[0],) + (2,) * local_bits)
    active = tensor.select(control + 1, 1)
    axis = target + 1 - int(control < target)
    zero = active.select(axis, 0)
    one = active.select(axis, 1)
    if target_matrix is None:
        saved = zero.clone()
        zero.copy_(one)
        one.copy_(saved)
    else:
        # Form row zero before overwriting either input. Row one then
        # consumes the original zero sector directly, even for reversed qubits.
        saved = zero * target_matrix[0, 0]
        saved.addcmul_(one, target_matrix[0, 1])
        one.mul_(target_matrix[1, 1])
        one.addcmul_(zero, target_matrix[1, 0])
        zero.copy_(saved)
    return amplitudes.nbytes + saved.nbytes


def _sharded_product_factors(
    matrices: Sequence[torch.Tensor],
    *,
    rank_bits: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the initial product into two small factors for this rank."""
    local = len(matrices) - rank_bits
    split = local // 2

    def column_product(start: int, stop: int) -> torch.Tensor:
        column = matrices[start][:, 0]
        for i in range(start + 1, stop):
            column = torch.outer(column, matrices[i][:, 0]).flatten()
        return column

    # Build the shorter half first. The two small vectors stay within twice
    # their combined size even while an intermediate is still live.
    left = column_product(0, split)
    for i in range(local, len(matrices)):
        bit = (rank >> (len(matrices) - 1 - i)) & 1
        left.mul_(matrices[i][bit, 0])
    right = column_product(split, local)
    return left, right


def _initialize_sharded_product(
    amplitudes: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> int:
    """Materialize an independent shard without changing its input factors."""
    torch.outer(left, right, out=amplitudes.view(left.numel(), right.numel()))
    return amplitudes.nbytes + 2 * (left.nbytes + right.nbytes)


def _sharded_phase_table(
    amplitudes: torch.Tensor,
    gates: Sequence[tuple[torch.Tensor, tuple[int, ...]]],
    local_qubits: Sequence[int],
    *,
    n_qubits: int,
    rank_bits: int,
    rank: int,
) -> torch.Tensor:
    """Compose scalar diagonals on a compact subspace without reading the shard."""
    local = n_qubits - rank_bits
    width = len(local_qubits)
    mapping = {wire: axis for axis, wire in enumerate(local_qubits)}
    # Preserve the low rank bits in the compact address.
    mapping.update((local + i, width + i) for i in range(rank_bits))
    phases = amplitudes.new_ones((1, 1 << width))
    for matrix, qubits in gates:
        _apply_sharded_diagonal(
            phases,
            matrix.diagonal(),
            tuple(mapping[q] for q in qubits),
            n_qubits=width + rank_bits,
            rank_bits=rank_bits,
            rank=rank,
            output=phases,
        )
    return phases


def _apply_sharded_phase_block(
    amplitudes: torch.Tensor,
    gates: Sequence[tuple[torch.Tensor, tuple[int, ...]]],
    local_qubits: Sequence[int],
    *,
    n_qubits: int,
    rank_bits: int,
    rank: int,
) -> int:
    """Compose scalar diagonals on a compact subspace before one shard pass."""
    phases = _sharded_phase_table(
        amplitudes,
        gates,
        local_qubits,
        n_qubits=n_qubits,
        rank_bits=rank_bits,
        rank=rank,
    )
    _apply_sharded_diagonal(
        amplitudes,
        phases,
        local_qubits,
        n_qubits=n_qubits,
        rank_bits=rank_bits,
        rank=rank,
        output=amplitudes,
    )
    return amplitudes.nbytes + phases.nbytes


def _apply_sharded_diagonal(
    amplitudes: torch.Tensor,
    diagonal: torch.Tensor,
    qubits: Sequence[int],
    *,
    n_qubits: int,
    rank_bits: int,
    rank: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Broadcast a gate over a contiguous shard whose low address bits are fixed."""
    local = n_qubits - rank_bits
    # Gate axes are in operand order, including for reversed qubit pairs.
    factors = diagonal.view((-1,) + (2,) * len(qubits))
    for axis in reversed(range(len(qubits))):
        wire = qubits[axis]
        if wire >= local:
            bit = (rank >> (n_qubits - 1 - wire)) & 1
            factors = factors.select(axis + 1, bit)
    targets = tuple(wire + 1 for wire in qubits if wire < local)
    factors = factors.view(factors.shape + (1,) * (local - len(targets)))
    if targets:
        factors = factors.movedim(tuple(range(1, len(targets) + 1)), targets)
    shape = (amplitudes.shape[0],) + (2,) * local
    if output is None:
        return (amplitudes.view(shape) * factors).reshape_as(amplitudes)
    if output is not amplitudes:
        output.copy_(amplitudes)
    output.view(shape).mul_(factors)
    return output


def _apply_diagonal_gate_eager(
    amplitudes: torch.Tensor,
    diagonal: torch.Tensor,
    global_indices: torch.Tensor,
    wires: Sequence[int],
    *,
    n_wires: int,
    output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Apply diagonal entries to amplitudes selected by global basis indices."""

    basis = _basis_indices_for_wires(global_indices, n_wires=n_wires, wires=wires)
    factors = diagonal[basis].unsqueeze(0) if diagonal.ndim == 1 else diagonal[:, basis]
    out = torch.empty_like(amplitudes) if output is None else output
    out.copy_(amplitudes * factors)
    return out, factors.numel() * factors.element_size()


def _can_update_pair_in_place(state: torch.Tensor, matrix: torch.Tensor) -> bool:
    """Restrict exchange buffer reuse to plain tensors without AD state."""
    return (
        state.device.type in {"cpu", "cuda"}
        and state.dtype in {torch.complex64, torch.complex128}
        and matrix.ndim == 2
        and CPUStateWorkspace.accepts(state, matrix)
    )


def _combine_controlled_target_(
    remote: torch.Tensor,
    local: torch.Tensor,
    matrix: torch.Tensor,
    target_bit: int,
) -> None:
    """Reuse the completed receive buffer for the control-one output."""
    row = 2 + target_bit
    remote.mul_(matrix[row, 3 - target_bit])
    remote.addcmul_(local, matrix[row, row])


def _scale_inactive_control_(
    state: torch.Tensor, stride: int, coefficient: torch.Tensor
) -> None:
    """Apply a fused diagonal phase on control zero without sending that sector."""
    state.view(state.shape[0], -1, 2, stride)[:, :, 0, :].mul_(coefficient)


def _compose_target_tail(
    pairs: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Apply the same final target matrix to both control sectors."""
    pair = _compose_gate_matrices(pairs)
    target = _compose_gate_matrices(targets)
    return (target @ pair.reshape(2, 2, 4)).reshape(4, 4)


def _combine_target_sectors_(
    local: torch.Tensor,
    remote: torch.Tensor,
    matrix: torch.Tensor,
    *,
    rank_basis: int,
    start: int,
    stride: int,
) -> None:
    """Apply two independent target blocks after one full peer transfer."""
    # An arbitrary communication tile can cut across either sector. Process
    # partial runs at the edges and vectorize all complete pairs together.
    offset = 0
    length = local.shape[1]
    while offset < length:
        sector, inside = divmod(start + offset, stride)
        remaining = length - offset
        if inside == 0 and remaining >= 2 * stride:
            width = remaining - remaining % (2 * stride)
            shape = (local.shape[0], -1, 2, stride)
            parts = local[:, offset : offset + width].view(shape).unbind(2)
            peers = remote[:, offset : offset + width].view(shape).unbind(2)
        else:
            width = min(remaining, stride - inside)
            parts = (local[:, offset : offset + width],)
            peers = (remote[:, offset : offset + width],)
        for bit, (part, peer) in enumerate(
            zip(parts, peers, strict=True), start=sector
        ):
            row = 2 * (bit & 1) + rank_basis
            part.mul_(matrix[row, row])
            part.addcmul_(peer, matrix[row, row ^ 1])
        offset += width


def _combine_rank_pair_in_place(
    local: torch.Tensor,
    remote: torch.Tensor,
    matrix: torch.Tensor,
    *,
    rank_basis: int,
    mixed: tuple[int, bool] | None,
    destinations: tuple[torch.Tensor, torch.Tensor] | None = None,
    preserves_parity: bool = False,
) -> int:
    """Update a completed exchange. Packed inputs can write to disjoint shard views."""
    if mixed is None:
        local.mul_(matrix[rank_basis, rank_basis])
        local.addcmul_(remote, matrix[rank_basis, 1 - rank_basis])
        return 0

    # One rank bit and one local bit. Split the aligned chunk into
    # local-zero and local-one sectors, respecting the gate operand order.
    stride, rank_first = mixed
    shape = (local.shape[0], -1, 2, stride)
    zero, one = local.view(shape).unbind(2)
    peer_zero, peer_one = remote.view(shape).unbind(2)
    rank_mask, local_mask = (2, 1) if rank_first else (1, 2)
    a = rank_mask * rank_basis
    b = a + local_mask
    c = rank_mask * (1 - rank_basis)
    d = c + local_mask
    if preserves_parity:
        # RXX and RYY couple only equal-parity basis states. Each output
        # uses its own local input and the opposite sector on the peer.
        first, second = (
            (zero, one)
            if destinations is None
            else (part.view_as(zero) for part in destinations)
        )
        torch.mul(zero, matrix[a, a], out=first)
        first.addcmul_(peer_one, matrix[a, d])
        torch.mul(one, matrix[b, b], out=second)
        second.addcmul_(peer_zero, matrix[b, c])
        return 0
    if destinations is None:
        # Save the first row until the second row has read both inputs.
        first = zero * matrix[a, a]
        second = one
    else:
        first, second = (part.view_as(zero) for part in destinations)
        torch.mul(zero, matrix[a, a], out=first)
    first.addcmul_(one, matrix[a, b])
    first.addcmul_(peer_zero, matrix[a, c])
    first.addcmul_(peer_one, matrix[a, d])
    torch.mul(one, matrix[b, b], out=second)
    second.addcmul_(zero, matrix[b, a])
    second.addcmul_(peer_zero, matrix[b, c])
    second.addcmul_(peer_one, matrix[b, d])
    if destinations is not None:
        return 0
    zero.copy_(first)
    return first.nbytes


def _combine_rank_pair_gate_eager(
    local: torch.Tensor,
    remote: torch.Tensor,
    matrix: torch.Tensor,
    *,
    rank_basis: int,
) -> tuple[torch.Tensor, int]:
    """Combine one local and remote amplitude block for a sharded single-qubit gate."""

    basis_zero, basis_one = (local, remote) if rank_basis == 0 else (remote, local)
    updated = basis_zero * matrix[rank_basis, 0] + basis_one * matrix[rank_basis, 1]
    scratch_bytes = 3 * updated.numel() * updated.element_size()
    return updated, scratch_bytes


def _combine_gate_basis_blocks_eager(
    basis_inputs: Sequence[torch.Tensor],
    matrix: torch.Tensor,
    output_basis: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Combine already-located input blocks for each gate basis state."""

    def coefficients(basis: int) -> torch.Tensor:
        if matrix.ndim == 2:
            return matrix[output_basis, basis].reshape(1, -1)
        if matrix.ndim == 3:
            return matrix[:, output_basis, basis]
        raise ValueError("gate matrix must have rank 2 or 3")

    updated = basis_inputs[0] * coefficients(0)
    for basis, input_values in enumerate(basis_inputs[1:], start=1):
        updated = updated + input_values * coefficients(basis)
    return updated, 4 * updated.numel() * updated.element_size()


def _apply_gate_basis_vectors_eager(
    values: torch.Tensor,
    matrix: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Apply a gate matrix to already-grouped basis vectors."""

    updated = values @ matrix.transpose(-2, -1)
    scratch_bytes = (values.numel() + updated.numel()) * values.element_size()
    return updated, scratch_bytes
