"""Private Triton kernels used by FlagQuantum simulation backends.

Backend routing and CPU fallbacks remain in :mod:`flagquantum.simulation`;
this package owns CUDA kernel implementations and their launch wrappers.

Each kernel is loaded only when it is requested, so importing this package
never imports Triton. The names are re-exported under ``TYPE_CHECKING`` so a
checker sees each launch wrapper's real signature instead of ``Any``; that
block is never executed, and the module-level ``__getattr__`` below still
performs the lazy load at runtime.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

#: Largest amplitude count the flat local-gate kernels have been shown to address.
#:
#: The statevector gate kernels turn amplitude indices into one linear element
#: offset and add it to a ``float32`` view of the state. Measured on an
#: A800-SXM4-80GB, ``apply_complex64_local_cx_inplace`` returns the correct
#: permutation at 2**31 and 2**32 amplitudes and dies with an illegal memory
#: access at 2**33, which leaves the CUDA context unusable for the rest of the
#: process. Launch wrappers refuse a larger state, and runtime dispatch keeps that
#: shape on the index-based eager path, where the same run reports an ordinary
#: out-of-memory error instead of an unrecoverable fault.
FLAT_LOCAL_MAX_AMPLITUDES = 1 << 32

if TYPE_CHECKING:
    from .complex_bmm import (
        fused_complex_bmm,
        fused_complex_layout_bmm,
    )
    from .hva_forward_tangent import (
        heisenberg_hva_forward_tangents,
    )
    from .mps_one_site import fused_mps_one_site
    from .mps_two_site import fused_mps_two_site
    from .single_qubit_loop import (
        repeated_rx_rz,
        repeated_rx_rz_tangents,
    )
    from .statevector_gates import (
        cx_sequence,
        ry_rz_pair,
        single_qubit_matrix,
    )
    from .statevector_measurement import (
        statevector_marginal_probabilities,
        statevector_pauli_expectation,
        statevector_probabilities,
    )
    from .two_qubit_pauli_tangent import (
        repeated_rxx_ryy_rzz_tangents,
    )


def __getattr__(name: str) -> Any:
    """Load an accelerator kernel only when that kernel is requested."""
    if name in ("fused_complex_bmm", "fused_complex_layout_bmm"):
        module = import_module("flagquantum.simulation.kernels.triton.complex_bmm")
    elif name == "fused_mps_one_site":
        module = import_module("flagquantum.simulation.kernels.triton.mps_one_site")
    elif name == "fused_mps_two_site":
        module = import_module("flagquantum.simulation.kernels.triton.mps_two_site")
    elif name == "heisenberg_hva_forward_tangents":
        module = import_module(
            "flagquantum.simulation.kernels.triton.hva_forward_tangent"
        )
    elif name in ("cx_sequence", "ry_rz_pair", "single_qubit_matrix"):
        module = import_module(
            "flagquantum.simulation.kernels.triton.statevector_gates"
        )
    elif name in ("repeated_rx_rz", "repeated_rx_rz_tangents"):
        module = import_module(
            "flagquantum.simulation.kernels.triton.single_qubit_loop"
        )
    elif name in (
        "statevector_marginal_probabilities",
        "statevector_pauli_expectation",
        "statevector_probabilities",
    ):
        module = import_module(
            "flagquantum.simulation.kernels.triton.statevector_measurement"
        )
    elif name == "repeated_rxx_ryy_rzz_tangents":
        module = import_module(
            "flagquantum.simulation.kernels.triton.two_qubit_pauli_tangent"
        )
    else:
        try:
            raise KeyError(name)
        except KeyError as exc:
            raise AttributeError(name) from exc
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "FLAT_LOCAL_MAX_AMPLITUDES",
    "fused_complex_bmm",
    "fused_complex_layout_bmm",
    "fused_mps_one_site",
    "fused_mps_two_site",
    "heisenberg_hva_forward_tangents",
    "cx_sequence",
    "repeated_rx_rz",
    "repeated_rx_rz_tangents",
    "ry_rz_pair",
    "single_qubit_matrix",
    "statevector_marginal_probabilities",
    "statevector_pauli_expectation",
    "statevector_probabilities",
    "repeated_rxx_ryy_rzz_tangents",
]
