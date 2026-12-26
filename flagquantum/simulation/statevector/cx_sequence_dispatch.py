"""Catalog authorization for the fused local CNOT sequence kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from flagquantum.simulation.kernels.catalog import (
    KernelImplementation,
    KernelMatchResult,
    KernelRequest,
    match_kernel_implementations,
)
from flagquantum.simulation.kernels.dispatch import (
    _load_cataloged_tensor_kernel,
    _require_cataloged_kernel,
)

if TYPE_CHECKING:
    from ._plan_cache import _CXSequenceMasks

_IMPLEMENTATION_ID = "FQKI-TRITON-SV-003-B"


def _cx_sequence_kernel_match(*, device_type: str, dtype: str) -> KernelMatchResult:
    """Match the fused CNOT sequence against its exact catalog contract."""

    return match_kernel_implementations(
        KernelRequest(
            semantic_id="statevector.apply.cnot_sequence.local",
            device=device_type,
            dtype=dtype,
            layout="flat_statevector",
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        )
    )


def _require_cx_sequence_kernel(
    *, device_type: str, dtype: str
) -> KernelImplementation:
    """Return the connected implementation or fail closed on catalog drift."""

    return _require_cataloged_kernel(
        _cx_sequence_kernel_match(device_type=device_type, dtype=dtype),
        implementation_id=_IMPLEMENTATION_ID,
        description="fused CNOT sequence kernel",
    )


def _build_cx_sequence_masks(
    controls: tuple[int, ...],
    targets: tuple[int, ...],
    *,
    n_qubits: int,
    device: torch.device,
    non_blocking: bool = False,
) -> _CXSequenceMasks:
    """Transfer the forward and inverse CNOT masks together."""

    control_masks = [1 << (n_qubits - 1 - qubit) for qubit in controls]
    target_masks = [1 << (n_qubits - 1 - qubit) for qubit in targets]
    masks = torch.tensor(
        (control_masks, target_masks, control_masks[::-1], target_masks[::-1]),
        dtype=torch.int64,
        pin_memory=non_blocking,
    ).to(device, non_blocking=non_blocking)
    return masks[0], masks[1], masks[2], masks[3]


def _cx_sequence_masks(
    circuit: Any,
    step: Any,
    device: torch.device,
) -> _CXSequenceMasks:
    key = (step.controls, step.targets, str(device))
    cached: _CXSequenceMasks | None = circuit._statevector_cx_masks.get(key)
    if cached is None:
        cached = _build_cx_sequence_masks(
            step.controls, step.targets, n_qubits=circuit.n_qubits, device=device
        )
        circuit._statevector_cx_masks[key] = cached
    return cached


def _apply_cataloged_cx_sequence(
    state: torch.Tensor,
    *,
    control_masks: torch.Tensor,
    target_masks: torch.Tensor,
    reverse_control_masks: torch.Tensor,
    reverse_target_masks: torch.Tensor,
    n_wires: int,
) -> torch.Tensor:
    """Execute the fused sequence after exact catalog authorization."""

    implementation = _require_cx_sequence_kernel(
        device_type=state.device.type,
        dtype=str(state.dtype).removeprefix("torch."),
    )
    cx_sequence = _load_cataloged_tensor_kernel(implementation)

    return cx_sequence(
        state,
        control_masks=control_masks,
        target_masks=target_masks,
        reverse_control_masks=reverse_control_masks,
        reverse_target_masks=reverse_target_masks,
        n_qubits=n_wires,
    )


__all__ = (
    "_apply_cataloged_cx_sequence",
    "_cx_sequence_kernel_match",
    "_require_cx_sequence_kernel",
)
