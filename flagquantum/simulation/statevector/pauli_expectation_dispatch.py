"""Catalog authorization for statevector Pauli-product expectation dispatch."""

from __future__ import annotations

import os
from functools import lru_cache, partial

import torch

from flagquantum.simulation.kernels.catalog import (
    KernelImplementation,
    KernelMatchResult,
    KernelRequest,
    match_kernel_implementations,
)
from flagquantum.simulation.kernels.catalog.schema import KernelDirection
from flagquantum.simulation.kernels.dispatch import (
    _find_cataloged_operand_kernel,
    _load_cataloged_tensor_kernel,
    _require_cataloged_kernel,
)

_IMPLEMENTATION_ID = "FQKI-TRITON-MEAS-002-A"
_DISPATCH_AMPLITUDES_PER_STATE = 1 << 24
_DISPATCH_BATCH = 1
_DISPATCH_OPERATORS = ((0, "X"), (12, "Y"), (23, "Z"))


def _statevector_pauli_expectation_dispatch_enabled() -> bool:
    """Return whether the measured MEAS-002 statevector route is enabled."""

    return os.getenv(
        "FQ_TRITON_STATEVECTOR_PAULI_EXPECTATION",
        "1",
    ).strip().lower() not in {"0", "false", "off", "no"}


def _statevector_pauli_expectation_kernel_implementation(
    state: torch.Tensor,
    operators: tuple[tuple[int, str], ...],
) -> KernelImplementation | None:
    """Return the authorized launcher record for an eligible request."""

    if (
        tuple(state.shape)
        != (
            _DISPATCH_BATCH,
            _DISPATCH_AMPLITUDES_PER_STATE,
        )
        or operators != _DISPATCH_OPERATORS
        or not _statevector_pauli_expectation_dispatch_enabled()
    ):
        return None
    if not (state.is_contiguous() and not state.is_conj() and not state.is_neg()):
        return None
    return _find_cataloged_operand_kernel(
        (state,),
        partial(
            _statevector_pauli_expectation_kernel_match,
            direction="backward" if state.requires_grad else "forward",
        ),
        _IMPLEMENTATION_ID,
    )


def _statevector_pauli_expectation_kernel_enabled(
    state: torch.Tensor,
    operators: tuple[tuple[int, str], ...],
) -> bool:
    """Report eligibility without importing a launcher."""
    return (
        _statevector_pauli_expectation_kernel_implementation(state, operators)
        is not None
    )


@lru_cache(maxsize=32)
def _statevector_pauli_expectation_kernel_match(
    *, device_type: str, dtype: str, direction: KernelDirection
) -> KernelMatchResult:
    """Match one statevector Pauli expectation against the catalog contract."""

    if direction not in {"forward", "backward"}:
        raise ValueError(
            "statevector Pauli expectation direction must be forward or backward"
        )
    return match_kernel_implementations(
        KernelRequest(
            semantic_id="measurement.expectation.pauli_product.statevector",
            device=device_type,
            dtype=dtype,
            layout="flat_statevector",
            direction=direction,
            addressing=("local",),
            providers=("triton",),
        )
    )


@lru_cache(maxsize=None)
def _require_statevector_pauli_expectation_kernel(
    *, device_type: str, dtype: str, direction: KernelDirection
) -> KernelImplementation:
    """Return the connected MEAS-002 implementation or fail closed."""

    return _require_cataloged_kernel(
        _statevector_pauli_expectation_kernel_match(
            device_type=device_type,
            dtype=dtype,
            direction=direction,
        ),
        implementation_id=_IMPLEMENTATION_ID,
        description="statevector Pauli-product expectation kernel",
    )


def _apply_cataloged_statevector_pauli_expectation(
    state: torch.Tensor,
    operators: tuple[tuple[int, str], ...],
    *,
    implementation: KernelImplementation | None = None,
) -> torch.Tensor:
    """Execute MEAS-002 after exact catalog authorization."""

    if implementation is None:
        implementation = _require_statevector_pauli_expectation_kernel(
            device_type=state.device.type,
            dtype=str(state.dtype).removeprefix("torch."),
            direction="backward" if state.requires_grad else "forward",
        )
    statevector_pauli_expectation = _load_cataloged_tensor_kernel(implementation)

    return statevector_pauli_expectation(state, operators)


def _try_apply_cataloged_statevector_pauli_expectation(
    state: torch.Tensor,
    operators: tuple[tuple[int, str], ...],
) -> torch.Tensor | None:
    """Route an evidenced Pauli request or preserve the reference path."""

    implementation = _statevector_pauli_expectation_kernel_implementation(
        state, operators
    )
    if implementation is None:
        return None
    return _apply_cataloged_statevector_pauli_expectation(
        state, operators, implementation=implementation
    )


__all__ = (
    "_apply_cataloged_statevector_pauli_expectation",
    "_require_statevector_pauli_expectation_kernel",
    "_statevector_pauli_expectation_dispatch_enabled",
    "_statevector_pauli_expectation_kernel_enabled",
    "_statevector_pauli_expectation_kernel_match",
    "_try_apply_cataloged_statevector_pauli_expectation",
)
