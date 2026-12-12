"""Storage and shape contracts for flat statevector forward kernels."""

from __future__ import annotations

import torch

from . import FLAT_LOCAL_MAX_AMPLITUDES

# The second launch-grid dimension selects the batch row.
MAX_GRID_BATCH = 65535


def is_supported_tensor(
    tensor: torch.Tensor,
    dtype: torch.dtype = torch.complex64,
    *,
    device_type: str = "cuda",
) -> bool:
    return (
        tensor.device.type == device_type
        and tensor.dtype == dtype
        and tensor.layout == torch.strided
        and tensor.is_contiguous()
        and not tensor.is_conj()
        and not tensor.is_neg()
        and not (torch.is_grad_enabled() and tensor.requires_grad)
    )


def is_supported_state(
    state: torch.Tensor,
    bits: tuple[int, ...],
    dtype: torch.dtype = torch.complex64,
    *,
    device_type: str = "cuda",
) -> bool:
    if state.ndim != 2 or not is_supported_tensor(
        state, dtype, device_type=device_type
    ):
        return False
    batch, size = state.shape
    return (
        batch <= MAX_GRID_BATCH
        and state.numel() <= FLAT_LOCAL_MAX_AMPLITUDES
        and size >= (1 << len(bits))
        and size & (size - 1) == 0
        and len(set(bits)) == len(bits)
        and all(0 <= bit < size.bit_length() - 1 for bit in bits)
    )


def validate_inplace_state(
    state: torch.Tensor,
    bits: tuple[int, ...],
    dtype: torch.dtype = torch.complex64,
) -> tuple[int, int]:
    if not is_supported_state(state, bits, dtype):
        raise ValueError(
            f"expected a contiguous CUDA {dtype} state (B, N), a supported batch "
            "and power-of-two N, distinct valid target bits, and no autograd"
        )
    return state.shape[1], state.shape[0]


def is_supported_matrix(
    state: torch.Tensor,
    matrix: torch.Tensor,
    bits: tuple[int, ...],
    dtype: torch.dtype = torch.complex64,
    *,
    device_type: str = "cuda",
) -> bool:
    width = 1 << len(bits)
    return (
        is_supported_state(state, bits, dtype, device_type=device_type)
        and is_supported_tensor(matrix, dtype, device_type=device_type)
        and matrix.device == state.device
        and matrix.shape == (state.shape[0], width, width)
    )


def validate_matrix_inputs(
    state: torch.Tensor,
    matrix: torch.Tensor,
    bits: tuple[int, ...],
    dtype: torch.dtype = torch.complex64,
    *,
    device_type: str = "cuda",
) -> tuple[int, int]:
    if not is_supported_matrix(state, matrix, bits, dtype, device_type=device_type):
        raise ValueError(
            f"expected a supported state and one contiguous {dtype} matrix per "
            f"state row on the same {device_type} device, with no autograd"
        )
    return state.shape[1], state.shape[0]
