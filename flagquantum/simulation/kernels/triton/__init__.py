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

from .statevector import FLAT_LOCAL_MAX_AMPLITUDES

if TYPE_CHECKING:
    from .mps.one_site import fused_mps_one_site
    from .mps.two_site import fused_mps_two_site
    from .numerics.complex_bmm import (
        fused_complex_bmm,
        fused_complex_layout_bmm,
    )
    from .statevector.gates import (
        cx_sequence,
        ry_rz_pair,
        single_qubit_matrix,
    )
    from .statevector.hva_forward_tangent import (
        heisenberg_hva_forward_tangents,
    )
    from .statevector.measurement import statevector_probabilities
    from .statevector.readout.marginal import statevector_marginal_probabilities
    from .statevector.readout.pauli import statevector_pauli_expectation
    from .statevector.single_qubit_loop import (
        repeated_rx_rz,
        repeated_rx_rz_tangents,
    )
    from .statevector.two_qubit_pauli_tangent import (
        repeated_rxx_ryy_rzz_tangents,
    )


def __getattr__(name: str) -> Any:
    """Load an accelerator kernel only when that kernel is requested."""
    if name in ("fused_complex_bmm", "fused_complex_layout_bmm"):
        module = import_module(".numerics.complex_bmm", __name__)
    elif name == "fused_mps_one_site":
        module = import_module(".mps.one_site", __name__)
    elif name == "fused_mps_two_site":
        module = import_module(".mps.two_site", __name__)
    elif name == "heisenberg_hva_forward_tangents":
        module = import_module(".statevector.hva_forward_tangent", __name__)
    elif name in ("cx_sequence", "ry_rz_pair", "single_qubit_matrix"):
        module = import_module(".statevector.gates", __name__)
    elif name in ("repeated_rx_rz", "repeated_rx_rz_tangents"):
        module = import_module(".statevector.single_qubit_loop", __name__)
    elif name == "statevector_marginal_probabilities":
        module = import_module(".statevector.readout.marginal", __name__)
    elif name == "statevector_pauli_expectation":
        module = import_module(".statevector.readout.pauli", __name__)
    elif name == "statevector_probabilities":
        module = import_module(".statevector.measurement", __name__)
    elif name == "repeated_rxx_ryy_rzz_tangents":
        module = import_module(".statevector.two_qubit_pauli_tangent", __name__)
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
