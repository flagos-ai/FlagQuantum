"""Opt-in catalog dispatch for experimental local statevector kernels."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import torch

from ..kernels.catalog import (
    KernelImplementation,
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

_VARIANT_FLAG = "FQ_STATEVECTOR_FLAGTREE_VARIANTS"
_MATRIX_IMPLEMENTATIONS = {
    1: ("statevector.apply.batched_matrix_1q.local", "FQKI-TRITON-SV-022-A"),
    2: ("statevector.apply.batched_matrix_2q.local", "FQKI-TRITON-SV-023-A"),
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


@lru_cache(maxsize=None)
def _require_forward_variant(
    semantic: str, implementation_id: str, layout: str
) -> KernelImplementation:
    match = match_kernel_implementations(
        KernelRequest(
            semantic_id=semantic,
            device="cuda",
            dtype="complex64",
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
    variant = _MATRIX_IMPLEMENTATIONS.get(len(qubits))
    if variant is None or not _variants_enabled():
        return None
    bits = tuple(n_qubits - 1 - qubit for qubit in qubits)
    if not is_supported_matrix(state, matrix, bits) or state.shape[1] != 1 << n_qubits:
        return None
    implementation = _require_forward_variant(
        *variant, "flat_statevector_batched_matrix"
    )
    launcher = _load_cataloged_tensor_kernel(implementation)
    return launcher(state, matrix, *bits)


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
    if not is_supported_state(state, bits) or state.shape[1] != 1 << n_qubits:
        return None
    implementation = _require_forward_variant(*variant, "flat_statevector")
    launcher = _load_cataloged_tensor_kernel(implementation)
    return launcher(state.clone(), *bits)
