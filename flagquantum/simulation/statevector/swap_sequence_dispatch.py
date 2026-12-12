"""Catalog authorization and rollout policy for bounded local SWAP sequences."""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import lru_cache

import torch

from flagquantum.simulation.kernels.catalog import (
    KernelImplementation,
    KernelMatchResult,
    KernelRequest,
    match_kernel_implementations,
)
from flagquantum.simulation.kernels.dispatch import (
    _find_cataloged_operand_kernel,
    _load_cataloged_tensor_kernel,
    _require_cataloged_kernel,
)

from .dense_fusion_cpu import (
    _apply_swap_sequence,
    _cpu_swap_sequence_fusion_enabled,
)

_IMPLEMENTATION_ID = "FQKI-TRITON-SV-014-A"
_EVIDENCED_STATE_SHAPES = frozenset(
    {
        (1, 1 << 16),
        (1, 1 << 20),
        (1, 1 << 24),
        (4, 1 << 20),
    }
)


def _swap_sequence_dispatch_enabled() -> bool:
    """Return whether the measured SV-014 public route is enabled."""

    return os.getenv("FQ_TRITON_SWAP_SEQUENCE", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def _swap_sequence_shape_supported(
    state_shape: Sequence[int],
    *,
    swaps: Sequence[tuple[int, int]],
    n_qubits: int,
) -> bool:
    """Return whether structural inputs stay inside the measured rollout window."""

    state_shape = tuple(int(item) for item in state_shape)
    swaps = tuple((int(first), int(second)) for first, second in swaps)
    n_qubits = int(n_qubits)
    if len(state_shape) != 2 or n_qubits < 2:
        return False
    _, amplitudes = state_shape
    return bool(
        state_shape in _EVIDENCED_STATE_SHAPES
        and amplitudes == 1 << n_qubits
        and 4 <= len(swaps) <= 8
        and all(
            first != second and 0 <= first < n_qubits and 0 <= second < n_qubits
            for first, second in swaps
        )
    )


def _swap_sequence_kernel_implementation(
    state: torch.Tensor,
    *,
    swaps: Sequence[tuple[int, int]],
    n_qubits: int,
) -> KernelImplementation | None:
    """Return the authorized launcher record for an eligible request."""

    if not (
        _swap_sequence_dispatch_enabled()
        and _swap_sequence_shape_supported(
            state.shape,
            swaps=swaps,
            n_qubits=n_qubits,
        )
        and state.is_contiguous()
        and not state.is_conj()
        and not state.is_neg()
        and not state.requires_grad
    ):
        return None
    return _find_cataloged_operand_kernel(
        (state,), _swap_sequence_kernel_match, _IMPLEMENTATION_ID
    )


def _swap_sequence_kernel_enabled(
    state: torch.Tensor,
    *,
    swaps: Sequence[tuple[int, int]],
    n_qubits: int,
) -> bool:
    """Report eligibility without importing a launcher."""
    return (
        _swap_sequence_kernel_implementation(state, swaps=swaps, n_qubits=n_qubits)
        is not None
    )


@lru_cache(maxsize=32)
def _swap_sequence_kernel_match(*, device_type: str, dtype: str) -> KernelMatchResult:
    """Match the SWAP-sequence kernel against its catalog contract."""

    return match_kernel_implementations(
        KernelRequest(
            semantic_id="statevector.apply.swap_sequence.local",
            device=device_type,
            dtype=dtype,
            layout="flat_statevector",
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        )
    )


@lru_cache(maxsize=None)
def _require_swap_sequence_kernel(
    *, device_type: str, dtype: str
) -> KernelImplementation:
    """Return the connected SV-014 implementation or fail closed."""

    return _require_cataloged_kernel(
        _swap_sequence_kernel_match(device_type=device_type, dtype=dtype),
        implementation_id=_IMPLEMENTATION_ID,
        description="bounded local SWAP-sequence kernel",
    )


def _apply_cataloged_swap_sequence(
    state: torch.Tensor,
    *,
    swaps: tuple[tuple[int, int], ...],
    implementation: KernelImplementation | None = None,
) -> torch.Tensor:
    """Execute cataloged SV-014 after exact authorization."""

    if implementation is None:
        implementation = _require_swap_sequence_kernel(
            device_type=state.device.type,
            dtype=str(state.dtype).removeprefix("torch."),
        )
    apply_complex64_local_swap_sequence = _load_cataloged_tensor_kernel(implementation)

    return apply_complex64_local_swap_sequence(state, swaps=swaps)


def _try_apply_cataloged_swap_sequence(
    state: torch.Tensor,
    *,
    swaps: tuple[tuple[int, int], ...],
    n_qubits: int,
) -> torch.Tensor | None:
    """Route an evidenced SWAP sequence, or preserve the reference path."""

    implementation = _swap_sequence_kernel_implementation(
        state,
        swaps=swaps,
        n_qubits=n_qubits,
    )
    if implementation is None:
        return None
    return _apply_cataloged_swap_sequence(
        state, swaps=swaps, implementation=implementation
    )


def _apply_swap_sequence_step(
    state: torch.Tensor,
    *,
    swaps: tuple[tuple[int, int], ...],
    n_qubits: int,
) -> torch.Tensor:
    """Execute the authorized SV-014 route, or the established reference path."""

    dispatched = _try_apply_cataloged_swap_sequence(
        state,
        swaps=swaps,
        n_qubits=n_qubits,
    )
    if dispatched is not None:
        return dispatched
    return _apply_swap_sequence(state, swaps, n_qubits)


def _swap_sequence_policy(
    state: torch.Tensor,
) -> tuple[bool, bool, tuple[int, int | None] | None]:
    """Return the CPU flag, the Triton rollout flag, and the compile window.

    The compile window is ``None`` when neither route forms a fused step,
    ``(2, None)`` while CPU fusion is enabled, and the measured ``(4, 8)``
    window while the Triton rollout is enabled.
    """

    enable_cpu_fusion = bool(
        state.device.type == "cpu" and _cpu_swap_sequence_fusion_enabled()
    )
    enable_triton_dispatch = bool(
        _swap_sequence_dispatch_enabled()
        and _find_cataloged_operand_kernel(
            (state,), _swap_sequence_kernel_match, _IMPLEMENTATION_ID
        )
        is not None
    )
    if enable_cpu_fusion:
        return True, enable_triton_dispatch, (2, None)
    return (
        False,
        enable_triton_dispatch,
        (4, 8) if enable_triton_dispatch else None,
    )


__all__ = (
    "_apply_cataloged_swap_sequence",
    "_apply_swap_sequence_step",
    "_require_swap_sequence_kernel",
    "_swap_sequence_dispatch_enabled",
    "_swap_sequence_kernel_enabled",
    "_swap_sequence_kernel_match",
    "_swap_sequence_policy",
    "_swap_sequence_shape_supported",
    "_try_apply_cataloged_swap_sequence",
)
