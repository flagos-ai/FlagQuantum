"""Native Triton kernels for flat statevector gate application."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol

import torch

from . import FLAT_LOCAL_MAX_AMPLITUDES

if TYPE_CHECKING:
    from .sharding.aot import Functions


def _cdiv(n: int, block: int) -> int:
    return (n + block - 1) // block


def _require_flat_local_address(state: torch.Tensor) -> None:
    """Reject a state too large for the kernels' linear addressing contract."""

    if state.numel() > FLAT_LOCAL_MAX_AMPLITUDES:
        raise ValueError(
            "flat local statevector kernels address at most "
            f"{FLAT_LOCAL_MAX_AMPLITUDES} amplitudes, got {state.numel()}"
        )


class _GateContext(Protocol):
    n_qubits: int

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _MatrixGateContext(_GateContext, Protocol):
    qubit: int


def apply_complex64_local_1q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    *,
    bit_position: int,
    following: tuple[tuple[int, torch.Tensor], ...] = (),
    tile_bits: tuple[int, ...] = (),
    shard_functions: Functions | None = None,
    tile_tail: tuple[torch.Tensor, ...] = (),
    tile_omitted: int = 0,
    layer_dense: tuple[tuple[int, ...], torch.Tensor] | None = None,
    layer_word: tuple[tuple[int, ...], ...] = (),
    layer_matrices: tuple[torch.Tensor, ...] = (),
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply an arbitrary 2x2 matrix without materializing basis indices."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
    ):
        raise ValueError("Triton local 1q requires contiguous CUDA complex64 [B, N]")
    if tile_bits:
        if (
            output is not state
            or layer_word
            or following
            or bit_position != tile_bits[0]
        ):
            raise ValueError("factor tiles require in-place local output")
        from .sharding.tile import launch_tile

        launch_tile(
            state,
            tile_bits,
            (matrix, *tile_tail),
            shard_functions,
            omitted=tile_omitted,
        )
        return state
    if matrix.shape != (2, 2):
        raise ValueError("Triton local 1q requires a 2x2 matrix")
    if not 0 <= bit_position < (state.shape[1].bit_length() - 1):
        raise ValueError("bit_position is outside the local state address")
    if layer_word:
        if output is not state or following or layer_word[0] != (bit_position,):
            raise ValueError(
                "layer word requires in-place output and matching first bit"
            )
        if layer_dense is not None:
            from .sharding.aot import launch_word

            if launch_word(state, *layer_dense, shard_functions):
                return state
        from .sharding.rotation import apply_layer_word

        return apply_layer_word(state, layer_word, (matrix, *layer_matrices))
    if following:
        if output is not state:
            raise ValueError("fused local rotations require in-place output")
        from .sharding.rotation import rotate_shard

        return rotate_shard(state, ((bit_position, matrix), *following))
    matrix = matrix.to(device=state.device, dtype=state.dtype).contiguous()
    output = torch.empty_like(state) if output is None else output
    if (
        output.shape != state.shape
        or output.dtype != state.dtype
        or output.device != state.device
    ):
        raise ValueError("Triton local 1q output must match the input state")
    # Exact aliasing is safe: each program loads both amplitudes in its
    # disjoint pair before writing either output.
    pair_count = state.shape[1] // 2
    block_pairs = 256
    grid = (_cdiv(pair_count * state.shape[0], block_pairs),)
    from .sharding.aot import launch

    if output is state and launch(
        "shard-single", (state, matrix), (state.numel(), int(bit_position)), grid[0]
    ):
        return output
    from .gate_jit import _complex64_local_1q_kernel

    _complex64_local_1q_kernel[grid](
        torch.view_as_real(state),
        torch.view_as_real(matrix),
        torch.view_as_real(output),
        pair_count,
        state.shape[0],
        state.stride(0),
        int(bit_position),
        BLOCK_PAIRS=block_pairs,
        num_warps=8,
        num_stages=2,
    )
    return output


def apply_complex64_local_2q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    *,
    first_bit_position: int,
    second_bit_position: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply an arbitrary 4x4 matrix without permuting the statevector."""

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
    ):
        raise ValueError("Triton local 2q requires contiguous CUDA complex64 [B, N]")
    state_size = state.shape[1]
    if state_size < 4 or state_size & (state_size - 1):
        raise ValueError("Triton local 2q requires a power-of-two state dimension")
    local_bits = state_size.bit_length() - 1
    first_bit_position = int(first_bit_position)
    second_bit_position = int(second_bit_position)
    if (
        first_bit_position == second_bit_position
        or not 0 <= first_bit_position < local_bits
        or not 0 <= second_bit_position < local_bits
    ):
        raise ValueError("Triton local 2q requires two distinct local bit positions")
    if matrix.shape != (4, 4):
        raise ValueError("Triton local 2q requires a 4x4 matrix")
    matrix = matrix.to(device=state.device, dtype=state.dtype).contiguous()
    output = torch.empty_like(state) if output is None else output
    if (
        output.shape != state.shape
        or output.dtype != state.dtype
        or output.device != state.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            "Triton local 2q output must be contiguous and match the input"
        )
    # Exact aliasing is safe: one program owns each disjoint four-amplitude
    # group and loads the complete group before writing any result.
    group_count = state_size // 4
    block_groups = 128
    grid = (_cdiv(group_count * state.shape[0], block_groups),)
    from .gate_jit import _complex64_local_2q_kernel

    _complex64_local_2q_kernel[grid](
        torch.view_as_real(state),
        torch.view_as_real(matrix),
        torch.view_as_real(output),
        group_count,
        state.shape[0],
        state.stride(0),
        first_bit_position,
        second_bit_position,
        BLOCK_GROUPS=block_groups,
        num_warps=8,
        num_stages=2,
    )
    return output


def apply_complex64_transpose_1q_inplace(
    state: torch.Tensor,
    received: torch.Tensor,
    matrix: torch.Tensor,
    *,
    bit_position: int,
    exchanged_bit_value: int,
) -> torch.Tensor:
    """Fuse a received half-shard transpose with its immediately following 1q gate."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
        or received.device != state.device
        or received.dtype != state.dtype
        or received.numel() * 2 != state.numel()
    ):
        raise ValueError("fused transpose 1q requires matching CUDA complex64 buffers")
    if matrix.shape != (2, 2) or exchanged_bit_value not in {0, 1}:
        raise ValueError("fused transpose 1q requires a 2x2 matrix and bit value")
    local_bits = state.shape[1].bit_length() - 1
    if not 0 <= bit_position < local_bits:
        raise ValueError("bit_position is outside the local state address")
    matrix = matrix.to(device=state.device, dtype=state.dtype).contiguous()
    pair_count = state.shape[1] // 2
    block_pairs = 256
    from .sharding.aot import launch

    if launch(
        "shard-transpose",
        (state, received, matrix),
        (state.numel(), int(bit_position), int(exchanged_bit_value)),
        _cdiv(pair_count, block_pairs),
    ):
        return state
    from .gate_jit import _complex64_transpose_1q_kernel

    _complex64_transpose_1q_kernel[(_cdiv(pair_count * state.shape[0], block_pairs),)](
        torch.view_as_real(state),
        torch.view_as_real(received.contiguous()),
        torch.view_as_real(matrix),
        pair_count,
        state.shape[0],
        state.stride(0),
        int(bit_position),
        int(exchanged_bit_value),
        BLOCK_PAIRS=block_pairs,
        num_warps=8,
        num_stages=2,
    )
    return state


def pack_complex64_control_one(
    state: torch.Tensor,
    *,
    bit_position: int,
    compressed_start: int,
    compressed_end: int,
) -> torch.Tensor:
    """Pack the control-one subspace without materializing address indices."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
    ):
        raise ValueError("Triton CX pack requires contiguous CUDA complex64 [B, N]")
    chunk_count = compressed_end - compressed_start
    if chunk_count <= 0 or not 0 <= bit_position < state.shape[1].bit_length() - 1:
        raise ValueError("invalid Triton CX pack range or bit position")
    packed = torch.empty(
        (state.shape[0], chunk_count), dtype=state.dtype, device=state.device
    )
    block = 256
    from .gate_jit import _complex64_control_one_pack_kernel

    _complex64_control_one_pack_kernel[(_cdiv(chunk_count * state.shape[0], block),)](
        torch.view_as_real(state),
        torch.view_as_real(packed),
        chunk_count,
        state.shape[0],
        state.stride(0),
        int(bit_position),
        int(compressed_start),
        BLOCK=block,
        num_warps=8,
        num_stages=2,
    )
    return packed


def unpack_complex64_control_one(
    packed: torch.Tensor,
    output: torch.Tensor,
    *,
    bit_position: int,
    compressed_start: int,
) -> None:
    """Scatter a packed control-one subspace without address-index tensors."""

    _require_flat_local_address(output)

    if (
        packed.device.type != "cuda"
        or packed.dtype != torch.complex64
        or packed.ndim != 2
        or not packed.is_contiguous()
        or output.device != packed.device
        or output.dtype != packed.dtype
        or output.ndim != 2
        or not output.is_contiguous()
        or output.shape[0] != packed.shape[0]
    ):
        raise ValueError("Triton CX unpack requires matching CUDA complex64 tensors")
    chunk_count = packed.shape[1]
    block = 256
    from .gate_jit import _complex64_control_one_unpack_kernel

    _complex64_control_one_unpack_kernel[
        (_cdiv(chunk_count * packed.shape[0], block),)
    ](
        torch.view_as_real(packed),
        torch.view_as_real(output),
        chunk_count,
        packed.shape[0],
        output.stride(0),
        int(bit_position),
        int(compressed_start),
        BLOCK=block,
        num_warps=8,
        num_stages=2,
    )


def apply_complex64_local_cx_inplace(
    state: torch.Tensor,
    *,
    control_bit_position: int,
    target_bit_position: int,
) -> torch.Tensor:
    """Apply a local CNOT as an in-place conditional amplitude permutation."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
    ):
        raise ValueError("Triton local CX requires contiguous CUDA complex64 [B, N]")
    local_bits = state.shape[1].bit_length() - 1
    if (
        not 0 <= control_bit_position < local_bits
        or not 0 <= target_bit_position < local_bits
        or control_bit_position == target_bit_position
    ):
        raise ValueError("control and target must be distinct local address bits")
    pair_count = state.shape[1] // 2
    block_pairs = 256
    grid = (_cdiv(pair_count * state.shape[0], block_pairs),)
    from .sharding.aot import launch

    if launch(
        "shard-cx",
        (state,),
        (state.numel(), int(control_bit_position), int(target_bit_position)),
        grid[0],
    ):
        return state
    from .gate_jit import _complex64_local_cx_kernel

    _complex64_local_cx_kernel[grid](
        torch.view_as_real(state),
        pair_count,
        state.shape[0],
        state.stride(0),
        int(control_bit_position),
        int(target_bit_position),
        BLOCK_PAIRS=block_pairs,
        num_warps=8,
        num_stages=2,
    )
    return state


@lru_cache(maxsize=256)
def _local_cx_segment_positions(
    device_index: int,
    control_bit_positions: tuple[int, ...],
    target_bit_positions: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache immutable device metadata for a compiled CNOT sequence."""

    device = torch.device("cuda", device_index)
    return (
        torch.tensor(control_bit_positions, dtype=torch.int32, device=device),
        torch.tensor(target_bit_positions, dtype=torch.int32, device=device),
    )


def apply_complex64_local_cx_segment(
    state: torch.Tensor,
    *,
    control_bit_positions: tuple[int, ...],
    target_bit_positions: tuple[int, ...],
    output: torch.Tensor,
    rotations: tuple[tuple[int, torch.Tensor], ...] = (),
    inplace: bool = False,
) -> torch.Tensor:
    """Apply a CX sequence, optionally exchanging proven disjoint pairs."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
        or output.shape != state.shape
        or output.dtype != state.dtype
        or output.device != state.device
        or not output.is_contiguous()
        or (not inplace and output.data_ptr() == state.data_ptr())
    ):
        raise ValueError("compiled CX segment requires distinct complex64 CUDA buffers")
    if not control_bit_positions or len(control_bit_positions) != len(
        target_bit_positions
    ):
        raise ValueError("compiled CX segment requires paired control/target bits")
    local_bits = state.shape[1].bit_length() - 1
    if any(
        control == target
        or not 0 <= control < local_bits
        or not 0 <= target < local_bits
        for control, target in zip(
            control_bit_positions, target_bit_positions, strict=True
        )
    ):
        raise ValueError("compiled CX segment requires distinct local address bits")
    device_index = state.device.index
    if device_index is None:
        raise ValueError("compiled CX segment requires an indexed CUDA device")
    if inplace:
        from .cx_linear import involution
        from .sharding.aot import launch

        proof = involution(control_bit_positions, target_bit_positions)
        if (
            proof is None
            or output is not state
            or rotations
            or state.shape[0] != 1
            or local_bits > 30
            or local_bits < 9
            or state.numel() != 1 << local_bits
        ):
            raise ValueError(
                "in-place CX requires a single power-of-two shard and an involution"
            )
        parity, flip = proof
        if flip:
            grid = state.numel() // 512
            if not launch("shard-parity", (state,), (parity, flip), grid):
                from .sharding.involution import _parity

                _parity[(grid,)](state.view(torch.uint64), parity, flip)
        else:
            controls, targets = _local_cx_segment_positions(
                device_index, control_bit_positions, target_bit_positions
            )
            grid = state.numel() // 256
            length = len(control_bit_positions)
            if not launch(
                "shard-involution", (state, controls, targets), (length,), grid
            ):
                from .sharding.involution import _involution

                _involution[(grid,)](
                    state.view(torch.uint64), controls, targets, length
                )
        return state
    controls, targets = _local_cx_segment_positions(
        device_index,
        control_bit_positions,
        target_bit_positions,
    )
    total_count = state.numel()
    block = 256
    if rotations:
        from .sharding.rotation import rotate_shard

        return rotate_shard(
            state,
            rotations,
            permutation=(
                controls,
                targets,
                control_bit_positions,
                target_bit_positions,
                output,
            ),
        )
    from .sharding.aot import launch

    if launch(
        "shard-network",
        (state, output, controls, targets),
        (len(control_bit_positions),),
        total_count // block,
    ):
        return output
    from .gate_jit import _complex64_local_cx_segment_kernel

    _complex64_local_cx_segment_kernel[(_cdiv(total_count, block),)](
        torch.view_as_real(state),
        torch.view_as_real(output),
        controls,
        targets,
        state.shape[1],
        total_count,
        SEGMENT_LENGTH=len(control_bit_positions),
        BLOCK=block,
        num_warps=8,
        num_stages=2,
    )
    return output


def ry_rz_pair(
    state: torch.Tensor,
    ry_angles: torch.Tensor,
    rz_angles: torch.Tensor,
    *,
    qubit: int,
    n_qubits: int,
) -> torch.Tensor:
    """Apply one RY then RZ pair with a single flat-state CUDA kernel."""

    _require_flat_local_address(state)

    if not state.is_cuda or state.dtype != torch.complex64:
        raise ValueError("ry_rz_pair requires a CUDA complex64 state")
    if ry_angles.shape != rz_angles.shape or ry_angles.shape != (state.shape[0], 1):
        raise ValueError("RY/RZ angles must have shape [batch, 1]")
    if not state.is_contiguous():
        state = state.contiguous()
    ry_angles = ry_angles.contiguous()
    rz_angles = rz_angles.contiguous()
    output_parts = torch.empty(
        *state.shape, 2, dtype=torch.float32, device=state.device
    )
    pairs_per_batch = 2 ** (n_qubits - 1)
    pair_count = state.shape[0] * pairs_per_batch
    block_size = 256
    from .gate_jit import _ry_rz_pair_kernel

    _ry_rz_pair_kernel[(_cdiv(pair_count, block_size),)](
        torch.view_as_real(state),
        ry_angles,
        rz_angles,
        output_parts,
        pair_count,
        pairs_per_batch=pairs_per_batch,
        amplitudes_per_batch=2**n_qubits,
        target_mask=1 << (n_qubits - 1 - qubit),
        angle_batch_stride=ry_angles.stride(0),
        block_size=block_size,
        num_warps=8,
        num_stages=2,
    )
    return torch.view_as_complex(output_parts)


def _launch_cx_sequence(
    state: torch.Tensor,
    control_masks: torch.Tensor,
    target_masks: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    _require_flat_local_address(state)
    if not state.is_contiguous():
        state = state.contiguous()
    output_parts = torch.empty(
        *state.shape, 2, dtype=torch.float32, device=state.device
    )
    element_count = state.numel()
    block_size = 256
    from .gate_jit import _cx_sequence_kernel

    _cx_sequence_kernel[(_cdiv(element_count, block_size),)](
        torch.view_as_real(state),
        output_parts,
        control_masks,
        target_masks,
        element_count,
        amplitudes_per_batch=2**n_qubits,
        sequence_length=control_masks.numel(),
        block_size=block_size,
        num_warps=8,
        num_stages=2,
    )
    return torch.view_as_complex(output_parts)


def _launch_single_qubit_matrix(
    state: torch.Tensor, matrix: torch.Tensor, qubit: int, n_qubits: int
) -> torch.Tensor:
    _require_flat_local_address(state)
    if not state.is_contiguous():
        state = state.contiguous()
    matrix = matrix.contiguous()
    output_parts = torch.empty(
        *state.shape, 2, dtype=torch.float32, device=state.device
    )
    pairs_per_batch = 2 ** (n_qubits - 1)
    pair_count = state.shape[0] * pairs_per_batch
    block_size = 256
    from .gate_jit import _single_qubit_matrix_kernel

    _single_qubit_matrix_kernel[(_cdiv(pair_count, block_size),)](
        torch.view_as_real(state),
        torch.view_as_real(matrix),
        output_parts,
        pair_count,
        pairs_per_batch=pairs_per_batch,
        amplitudes_per_batch=2**n_qubits,
        target_mask=1 << (n_qubits - 1 - qubit),
        matrix_batch_stride=0 if matrix.ndim == 2 else matrix.stride(0),
        block_size=block_size,
        num_warps=8,
        num_stages=2,
    )
    return torch.view_as_complex(output_parts)


def _launch_single_qubit_matrix_backward(
    state: torch.Tensor,
    gradient: torch.Tensor,
    matrix: torch.Tensor,
    qubit: int,
    n_qubits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gradient = gradient.contiguous()
    _require_flat_local_address(gradient)
    adjoint = matrix.conj().transpose(-2, -1).contiguous()
    state_gradient_parts = torch.empty(
        *state.shape, 2, dtype=torch.float32, device=state.device
    )
    pairs_per_batch = 2 ** (n_qubits - 1)
    block_size = 1024
    blocks_per_batch = _cdiv(pairs_per_batch, block_size)
    partial_parts = torch.zeros(
        state.shape[0],
        2,
        2,
        2,
        dtype=torch.float32,
        device=state.device,
    )
    from .gate_jit import _single_qubit_matrix_backward_kernel

    _single_qubit_matrix_backward_kernel[(blocks_per_batch, state.shape[0])](
        torch.view_as_real(state),
        torch.view_as_real(gradient),
        torch.view_as_real(adjoint),
        state_gradient_parts,
        partial_parts,
        pairs_per_batch=pairs_per_batch,
        amplitudes_per_batch=2**n_qubits,
        target_mask=1 << (n_qubits - 1 - qubit),
        matrix_batch_stride=0 if matrix.ndim == 2 else matrix.stride(0),
        block_size=block_size,
        num_warps=8,
        num_stages=2,
    )
    matrix_gradient = torch.view_as_complex(partial_parts)
    if matrix.ndim == 2:
        matrix_gradient = matrix_gradient.sum(dim=0)
    return torch.view_as_complex(state_gradient_parts), matrix_gradient


class _SingleQubitMatrix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _MatrixGateContext,
        state: torch.Tensor,
        matrix: torch.Tensor,
        qubit: int,
        n_qubits: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(state, matrix)
        ctx.qubit = int(qubit)
        ctx.n_qubits = int(n_qubits)
        return _launch_single_qubit_matrix(state, matrix, ctx.qubit, ctx.n_qubits)

    @staticmethod
    def backward(
        ctx: _MatrixGateContext, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        state, matrix = ctx.saved_tensors
        gradient = gradient.resolve_conj().resolve_neg()
        state_gradient, matrix_gradient = _launch_single_qubit_matrix_backward(
            state,
            gradient,
            matrix,
            ctx.qubit,
            ctx.n_qubits,
        )
        return state_gradient, matrix_gradient, None, None


def single_qubit_matrix(
    state: torch.Tensor, matrix: torch.Tensor, *, qubit: int, n_qubits: int
) -> torch.Tensor:
    """Apply a 2x2 matrix with a differentiable flat-state CUDA kernel."""

    if not state.is_cuda or state.dtype != torch.complex64:
        raise ValueError("single_qubit_matrix requires a CUDA complex64 state")
    if matrix.shape not in {(2, 2), (state.shape[0], 2, 2)}:
        raise ValueError("matrix must have shape [2, 2] or [batch, 2, 2]")
    apply: Callable[[torch.Tensor, torch.Tensor, int, int], object] = (
        _SingleQubitMatrix.apply
    )
    result = apply(state, matrix, qubit, n_qubits)
    if not isinstance(result, torch.Tensor):
        raise TypeError("Single-qubit matrix autograd must return a tensor")
    return result


class _CXSequence(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _GateContext,
        state: torch.Tensor,
        control_masks: torch.Tensor,
        target_masks: torch.Tensor,
        reverse_control_masks: torch.Tensor,
        reverse_target_masks: torch.Tensor,
        n_qubits: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(reverse_control_masks, reverse_target_masks)
        ctx.n_qubits = int(n_qubits)
        return _launch_cx_sequence(state, control_masks, target_masks, ctx.n_qubits)

    @staticmethod
    def backward(
        ctx: _GateContext, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None, None]:
        gradient = gradient.resolve_conj().resolve_neg()
        reverse_control_masks, reverse_target_masks = ctx.saved_tensors
        return (
            _launch_cx_sequence(
                gradient,
                reverse_control_masks,
                reverse_target_masks,
                ctx.n_qubits,
            ),
            None,
            None,
            None,
            None,
            None,
        )


def cx_sequence(
    state: torch.Tensor,
    *,
    control_masks: torch.Tensor,
    target_masks: torch.Tensor,
    reverse_control_masks: torch.Tensor,
    reverse_target_masks: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    """Apply a sequence of CNOT gates with one flat-state CUDA kernel."""

    if not state.is_cuda or state.dtype != torch.complex64:
        raise ValueError("cx_sequence requires a CUDA complex64 state")
    if control_masks.shape != target_masks.shape or control_masks.numel() < 2:
        raise ValueError("cx_sequence requires at least two matched gates")
    apply: Callable[..., object] = _CXSequence.apply
    result = apply(
        state,
        control_masks,
        target_masks,
        reverse_control_masks,
        reverse_target_masks,
        n_qubits,
    )
    if not isinstance(result, torch.Tensor):
        raise TypeError("CX sequence autograd must return a tensor")
    return result


__all__ = [
    "apply_complex64_local_1q",
    "apply_complex64_local_2q",
    "apply_complex64_local_cx_inplace",
    "apply_complex64_local_cx_segment",
    "apply_complex64_transpose_1q_inplace",
    "cx_sequence",
    "pack_complex64_control_one",
    "ry_rz_pair",
    "single_qubit_matrix",
    "unpack_complex64_control_one",
]
