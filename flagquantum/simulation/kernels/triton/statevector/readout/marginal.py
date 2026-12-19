"""Forward and backward kernels for marginal probabilities."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit
from . import _supported, _validate


class _MarginalProbabilityContext(Protocol):
    ordered_positions_packed: int
    sorted_positions_packed: int
    selected_count: int
    amplitude_count: int

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


@jit
def _statevector_marginal_probability_partial_kernel(
    state_parts: tl.tensor,
    partials: tl.tensor,
    amplitude_count: tl.tensor,
    complement_count: tl.tensor,
    outcome_count: tl.tensor,
    chunk_count: tl.tensor,
    ordered_positions_packed: tl.tensor,
    sorted_positions_packed: tl.tensor,
    selected_count: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    program = tl.program_id(0)
    programs_per_batch = outcome_count * chunk_count
    batch = program // programs_per_batch
    local_program = program % programs_per_batch
    outcome = local_program // chunk_count
    chunk = local_program % chunk_count
    complement = chunk * block_size + tl.arange(0, block_size)
    valid = complement < complement_count

    basis = complement
    for slot in range(selected_count):
        position = (sorted_positions_packed >> (5 * slot)) & 31
        lower_mask = (1 << position) - 1
        basis = (basis & lower_mask) | ((basis >> position) << (position + 1))
    for slot in range(selected_count):
        position = (ordered_positions_packed >> (5 * slot)) & 31
        outcome_bit = (outcome >> (selected_count - slot - 1)) & 1
        basis = basis | (outcome_bit << position)

    offsets = batch.to(tl.int64) * amplitude_count + basis
    real = tl.load(state_parts + 2 * offsets, mask=valid, other=0.0)
    imag = tl.load(state_parts + 2 * offsets + 1, mask=valid, other=0.0)
    partial = tl.sum(real * real + imag * imag, axis=0)
    tl.store(partials + program, partial)


@jit
def _statevector_marginal_probability_backward_kernel(
    state_parts: tl.tensor,
    marginal_gradient: tl.tensor,
    state_gradient_parts: tl.tensor,
    amplitude_count: tl.tensor,
    element_count: tl.tensor,
    outcome_count: tl.tensor,
    ordered_positions_packed: tl.tensor,
    selected_count: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = offsets < element_count
    batch = offsets // amplitude_count
    basis = offsets % amplitude_count
    outcome = tl.zeros((block_size,), dtype=tl.int32)
    for slot in range(selected_count):
        position = (ordered_positions_packed >> (5 * slot)) & 31
        outcome_bit = (basis >> position) & 1
        outcome = outcome | (outcome_bit << (selected_count - slot - 1))

    real = tl.load(state_parts + 2 * offsets, mask=valid, other=0.0)
    imag = tl.load(state_parts + 2 * offsets + 1, mask=valid, other=0.0)
    gradient = 2.0 * tl.load(
        marginal_gradient + batch * outcome_count + outcome,
        mask=valid,
        other=0.0,
    )
    tl.store(state_gradient_parts + 2 * offsets, gradient * real, mask=valid)
    tl.store(state_gradient_parts + 2 * offsets + 1, gradient * imag, mask=valid)


def _marginal_reference(
    state: torch.Tensor,
    qubits: tuple[int, ...],
    n_qubits: int,
) -> torch.Tensor:
    probabilities = torch.abs(state) ** 2
    shaped = probabilities.reshape((probabilities.shape[0],) + (2,) * n_qubits)
    selected = set(qubits)
    unselected_axes = tuple(
        wire + 1 for wire in range(n_qubits) if wire not in selected
    )
    marginal = shaped.sum(dim=unselected_axes) if unselected_axes else shaped
    current_order = tuple(sorted(qubits))
    if qubits != current_order:
        permutation = (0,) + tuple(current_order.index(qubit) + 1 for qubit in qubits)
        marginal = marginal.permute(permutation)
    return marginal.reshape(state.shape[0], 1 << len(qubits))


def _normalize_marginal_qubits(
    qubits: Sequence[int],
    *,
    n_qubits: int,
) -> tuple[int, ...]:
    normalized: list[int] = []
    for index, qubit in enumerate(qubits):
        if isinstance(qubit, bool) or not isinstance(qubit, int):
            raise TypeError(f"Marginal qubit {index} must be an integer")
        if qubit < 0 or qubit >= n_qubits:
            raise ValueError(f"Marginal qubit {index} is outside the statevector")
        normalized.append(qubit)
    if len(set(normalized)) != len(normalized):
        raise ValueError("Marginal qubits must be unique")
    return tuple(normalized)


def _validate_marginal_state(state: torch.Tensor) -> int:
    _validate(state)
    amplitudes = int(state.shape[1])
    n_qubits = amplitudes.bit_length() - 1
    if 2**n_qubits != amplitudes:
        raise ValueError(
            "Marginal probabilities require a power-of-two amplitude count"
        )
    return n_qubits


def _pack_positions(positions: Sequence[int]) -> int:
    packed = 0
    for slot, position in enumerate(positions):
        packed |= position << (5 * slot)
    return packed


def _marginal_supported(
    state: torch.Tensor,
    *,
    n_qubits: int,
    selected_count: int,
) -> bool:
    return bool(
        _supported(state)
        and n_qubits <= 30
        and selected_count <= 8
        and int(state.shape[1]) >= 1 << 16
        and state.numel() >= 1 << 20
    )


def _launch_marginal_forward(
    state: torch.Tensor,
    ordered_positions_packed: int,
    sorted_positions_packed: int,
    selected_count: int,
) -> torch.Tensor:
    batch, amplitude_count = (int(value) for value in state.shape)
    outcome_count = 1 << selected_count
    complement_count = amplitude_count // outcome_count
    block_size = 1024
    chunk_count = triton.cdiv(complement_count, block_size)
    partials = torch.empty(
        (batch, outcome_count, chunk_count),
        device=state.device,
        dtype=torch.float32,
    )
    grid = batch * outcome_count * chunk_count
    _statevector_marginal_probability_partial_kernel[(grid,)](
        torch.view_as_real(state),
        partials,
        amplitude_count,
        complement_count,
        outcome_count,
        chunk_count,
        ordered_positions_packed,
        sorted_positions_packed,
        selected_count=selected_count,
        block_size=block_size,
        num_warps=8,
        num_stages=2,
    )
    if chunk_count == 1:
        return partials.squeeze(2)
    return partials.sum(dim=2)


def _launch_marginal_backward(
    state: torch.Tensor,
    marginal_gradient: torch.Tensor,
    ordered_positions_packed: int,
    selected_count: int,
) -> torch.Tensor:
    marginal_gradient = marginal_gradient.contiguous()
    state_gradient = torch.empty_like(state)
    amplitude_count = int(state.shape[1])
    element_count = state.numel()
    outcome_count = 1 << selected_count
    block_size = 256
    _statevector_marginal_probability_backward_kernel[
        (triton.cdiv(element_count, block_size),)
    ](
        torch.view_as_real(state),
        marginal_gradient,
        torch.view_as_real(state_gradient),
        amplitude_count,
        element_count,
        outcome_count,
        ordered_positions_packed,
        selected_count=selected_count,
        block_size=block_size,
        num_warps=4,
        num_stages=2,
    )
    return state_gradient


class _StatevectorMarginalProbabilities(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _MarginalProbabilityContext,
        state: torch.Tensor,
        ordered_positions_packed: int,
        sorted_positions_packed: int,
        selected_count: int,
    ) -> torch.Tensor:
        ctx.ordered_positions_packed = ordered_positions_packed
        ctx.sorted_positions_packed = sorted_positions_packed
        ctx.selected_count = selected_count
        ctx.amplitude_count = int(state.shape[1])
        ctx.save_for_backward(state)
        return _launch_marginal_forward(
            state,
            ordered_positions_packed,
            sorted_positions_packed,
            selected_count,
        )

    @staticmethod
    def backward(
        ctx: _MarginalProbabilityContext,
        marginal_gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        (state,) = ctx.saved_tensors
        return (
            _launch_marginal_backward(
                state,
                marginal_gradient,
                ctx.ordered_positions_packed,
                ctx.selected_count,
            ),
            None,
            None,
            None,
        )


def statevector_marginal_probabilities(
    state: torch.Tensor,
    qubits: Sequence[int],
) -> torch.Tensor:
    """Return the joint marginal probability tensor for selected qubits.

    Qubit zero addresses the most-significant statevector bit, and output bits
    follow the exact order supplied in ``qubits``. The CUDA complex64 path fuses
    magnitude generation, basis projection, and complement reduction. Inputs
    outside its bounded support matrix retain an exact differentiable PyTorch
    implementation.
    """

    n_qubits = _validate_marginal_state(state)
    normalized_qubits = _normalize_marginal_qubits(qubits, n_qubits=n_qubits)
    if not _marginal_supported(
        state,
        n_qubits=n_qubits,
        selected_count=len(normalized_qubits),
    ):
        return _marginal_reference(state, normalized_qubits, n_qubits)
    ordered_positions = tuple(n_qubits - qubit - 1 for qubit in normalized_qubits)
    ordered_positions_packed = _pack_positions(ordered_positions)
    sorted_positions_packed = _pack_positions(tuple(sorted(ordered_positions)))
    apply: Callable[[torch.Tensor, int, int, int], object] = (
        _StatevectorMarginalProbabilities.apply
    )
    result = apply(
        state,
        ordered_positions_packed,
        sorted_positions_packed,
        len(normalized_qubits),
    )
    if not isinstance(result, torch.Tensor):
        raise TypeError(
            "Statevector marginal probability autograd must return a tensor"
        )
    return result


__all__ = ["statevector_marginal_probabilities"]
