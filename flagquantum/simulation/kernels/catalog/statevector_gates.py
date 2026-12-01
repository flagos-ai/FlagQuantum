"""Explicit gate routes for the single-precision, gate-by-gate statevector executor."""

from typing import NamedTuple


class GateKernel(NamedTuple):
    variant: str
    module: str


# The number identifies the mathematical operation; the letter identifies its
# implementation. Phase and U1 share a semantic and a numerical kernel.
GATE_KERNELS = {
    "i": GateKernel("017-A", "permutation.exchange"),
    "x": GateKernel("018-A", "permutation.exchange"),
    "cx": GateKernel("002-B", "permutation.cx"),
    "ccx": GateKernel("019-A", "permutation.exchange"),
    "cswap": GateKernel("020-A", "permutation.exchange"),
    "swap": GateKernel("021-A", "permutation.swap"),
    "z": GateKernel("022-A", "diagonal.z"),
    "s": GateKernel("023-A", "diagonal.s"),
    "sdg": GateKernel("024-A", "diagonal.sdg"),
    "t": GateKernel("025-A", "diagonal.t"),
    "tdg": GateKernel("026-A", "diagonal.tdg"),
    "cz": GateKernel("027-A", "diagonal.cz"),
    "rz": GateKernel("028-A", "diagonal.rz"),
    "crz": GateKernel("029-A", "diagonal.crz"),
    "rzz": GateKernel("030-A", "diagonal.rzz"),
    "phase": GateKernel("031-A", "diagonal.phase"),
    "u1": GateKernel("031-B", "diagonal.phase"),
    "cphase": GateKernel("032-A", "diagonal.cphase"),
    "h": GateKernel("016-A", "single_target"),
    "y": GateKernel("033-A", "single_target"),
    "cy": GateKernel("034-A", "single_target"),
    "sx": GateKernel("035-A", "single_target"),
    "sxdg": GateKernel("036-A", "single_target"),
    "rx": GateKernel("037-A", "single_target"),
    "ry": GateKernel("090-B", "single_target"),
    "crx": GateKernel("038-A", "single_target"),
    "cry": GateKernel("039-A", "single_target"),
    "u2": GateKernel("040-A", "single_target"),
    "u3": GateKernel("041-A", "single_target"),
    "rxx": GateKernel("042-A", "pauli_rotation"),
    "ryy": GateKernel("043-A", "pauli_rotation"),
}


def gate_semantic_id(gate: str) -> str:
    name = {"h": "hadamard", "cx": "cnot", "u1": "phase"}.get(gate, gate)
    return f"statevector.apply.{name}.local"
