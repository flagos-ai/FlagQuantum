"""Catalog dispatch for experimental local statevector kernels."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import lru_cache
from importlib import import_module

import torch

from ..kernels.catalog import (
    KernelImplementation,
    KernelPrecision,
    KernelRequest,
    match_kernel_implementations,
)
from ..kernels.dispatch import (
    _load_cataloged_tensor_kernel,
    _opt_in_environment_flag,
    _require_cataloged_kernel,
)
from ..kernels.provenance import triton_compiler_provenance
from ..kernels.triton.statevector._forward_inputs import (
    is_supported_matrix,
    is_supported_state,
)

_LOGGER = logging.getLogger(__name__)
_ASCEND_WHEEL = "0.7.0+ascend3.5"
_VARIANT_FLAG = "FQ_STATEVECTOR_FLAGTREE_VARIANTS"
_MATRIX_IMPLEMENTATIONS = {
    (1, torch.complex64): (
        "statevector.apply.batched_matrix_1q.local",
        "FQKI-TRITON-SV-022-A",
    ),
    (2, torch.complex64): (
        "statevector.apply.batched_matrix_2q.local",
        "FQKI-TRITON-SV-023-A",
    ),
    (1, torch.complex128): (
        "statevector.apply.batched_matrix_1q.local",
        "FQKI-TRITON-SV-022-B",
    ),
    (2, torch.complex128): (
        "statevector.apply.batched_matrix_2q.local",
        "FQKI-TRITON-SV-023-B",
    ),
}
_PERMUTATION_IMPLEMENTATIONS = {
    "cx": ("statevector.apply.cnot.local", "FQKI-TRITON-SV-002-B"),
    "swap": ("statevector.apply.swap.local", "FQKI-TRITON-SV-021-A"),
}


def _variants_enabled() -> bool:
    if not _opt_in_environment_flag(_VARIANT_FLAG):
        return False
    owner, _, integration, status = triton_compiler_provenance()
    return (owner, integration, status) == ("flagtree", "flagtree", "resolved")


def _matches_ascend(device: torch.device) -> bool:
    expected = ("flagtree", _ASCEND_WHEEL, "flagtree", "resolved")
    if triton_compiler_provenance() != expected or device.index is None:
        _LOGGER.debug(
            "Ascend statevector requires FlagTree %s and an explicit device index",
            _ASCEND_WHEEL,
        )
        return False
    try:
        acl = import_module("torch_fl.accelerator.ascend.acl_stream")
        supports_blocking_copies = getattr(
            acl, "supports_selected_stream_blocking_copies", None
        )
        if supports_blocking_copies is None or not supports_blocking_copies():
            _LOGGER.debug(
                "FlagTree Ascend requires Torch-FL with selected-stream blocking copies"
            )
            return False
        with torch.accelerator.device_index(device.index):
            active = import_module("triton").runtime.driver.active
            target = active.get_current_target()
            arch = "".join(
                character
                for character in str(target.arch).casefold()
                if character.isalnum()
            )
            matches = (
                target.backend in {"ascend", "npu"}
                and arch.startswith("ascend")
                and active.get_current_device() == device.index
            )
            if matches:
                # Torch-FL uses its own ACL stream even outside a stream context.
                stream = acl.current_acl_raw_stream(device.index)
                if stream and active.get_current_stream(device.index) == stream:
                    return True
                _LOGGER.debug("FlagTree Ascend ACL stream mismatch for %s", device)
                return False
    except (ImportError, AttributeError, OSError, RuntimeError, SystemError) as exc:
        _LOGGER.debug("FlagTree Ascend target probe failed: %s", exc)
        return False
    _LOGGER.debug("FlagTree Ascend target mismatch for %s: %s", device, target)
    return False


@lru_cache(maxsize=None)
def _require_forward_variant(
    semantic: str,
    implementation_id: str,
    layout: str,
    dtype: str,
    precision: KernelPrecision | None = None,
    *,
    device_type: str = "cuda",
) -> KernelImplementation:
    match = match_kernel_implementations(
        KernelRequest(
            semantic_id=semantic,
            device=device_type,
            dtype=dtype,
            precision=precision,
            layout=layout,
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        )
    )
    return _require_cataloged_kernel(
        match, implementation_id=implementation_id, description=semantic
    )


def _try_apply_batched_matrix(
    state: torch.Tensor,
    matrix: torch.Tensor,
    qubits: Sequence[int],
    n_qubits: int,
) -> torch.Tensor | None:
    variant = _MATRIX_IMPLEMENTATIONS.get((len(qubits), state.dtype))
    if variant is None:
        return None
    is_flagos = state.device.type == "flagos"
    if is_flagos:
        if state.dtype != torch.complex64:
            return None
    elif not _variants_enabled():
        return None
    bits = tuple(n_qubits - 1 - qubit for qubit in qubits)
    if state.dtype == torch.complex128 and torch.version.cuda is None:
        return None
    device_type = "flagos" if is_flagos else "cuda"
    if (
        not is_supported_matrix(
            state, matrix, bits, state.dtype, device_type=device_type
        )
        or state.shape[1] != 1 << n_qubits
    ):
        return None
    if is_flagos and not _matches_ascend(state.device):
        return None
    dtype = str(state.dtype).removeprefix("torch.")
    arithmetic = "float64" if state.dtype == torch.complex128 else "float32"
    precision = KernelPrecision((dtype, dtype), dtype, arithmetic, arithmetic)
    implementation = _require_forward_variant(
        *variant,
        "flat_statevector_batched_matrix",
        dtype,
        precision,
        device_type=device_type,
    )
    launcher = _load_cataloged_tensor_kernel(implementation)
    result = launcher(state, matrix, *bits)
    if is_flagos:
        _LOGGER.debug(
            "FlagTree Ascend launched the %dq statevector kernel on %s",
            len(qubits),
            state.device,
        )
    return result


def _try_apply_packed_permutation(
    state: torch.Tensor,
    name: str,
    qubits: Sequence[int],
    n_qubits: int,
) -> torch.Tensor | None:
    variant = _PERMUTATION_IMPLEMENTATIONS.get(name)
    if variant is None or len(qubits) != 2 or not _variants_enabled():
        return None
    bits = tuple(n_qubits - 1 - qubit for qubit in qubits)
    if state.dtype not in (torch.complex64, torch.complex128):
        return None
    if (
        not is_supported_state(state, bits, state.dtype)
        or state.shape[1] != 1 << n_qubits
    ):
        return None
    implementation = _require_forward_variant(
        *variant, "flat_statevector", str(state.dtype).removeprefix("torch.")
    )
    launcher = _load_cataloged_tensor_kernel(implementation)
    return launcher(state.clone(), *bits)
