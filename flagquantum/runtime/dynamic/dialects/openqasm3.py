"""Standard OpenQASM 3 dynamic dialect implementation."""

from typing import Any

from flagquantum.core.artifacts._dynamic_openqasm3 import _dynamic_qasm3_lines
from flagquantum.dynamic import DynamicCircuit

from .._conditions import (
    classical_width as _classical_width,
)


def export_dynamic_qasm3(circuit: DynamicCircuit) -> str:
    """Export the supported dynamic subset to OpenQASM 3."""

    if not isinstance(circuit, DynamicCircuit):
        raise TypeError("dynamic QASM export requires DynamicCircuit")
    lines = _dynamic_qasm3_lines(
        circuit._instructions,
        n_qubits=circuit.n_qubits,
        classical_width=_classical_width(circuit),
    )
    return "\n".join(lines) + "\n"


def export_dynamic_qasm3_for_backend(circuit: DynamicCircuit, backend: Any) -> str:
    """Export using the backend-declared dynamic OpenQASM dialect."""

    dialect = getattr(backend, "dynamic_dialect", None) or "openqasm3"
    if dialect == "openqasm3":
        return export_dynamic_qasm3(circuit)
    if dialect == "braket_iqm":
        from .braket_iqm import (
            export_braket_iqm_dynamic_qasm3,
            iqm_qubit_groups,
        )

        return export_braket_iqm_dynamic_qasm3(
            circuit,
            qubit_groups=iqm_qubit_groups(backend),
        )
    raise ValueError(f"unsupported_dynamic_dialect:{dialect}")


__all__ = ("export_dynamic_qasm3", "export_dynamic_qasm3_for_backend")
