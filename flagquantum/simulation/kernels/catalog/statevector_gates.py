"""Explicit gate routes for the single-precision, gate-by-gate statevector executor."""

from typing import NamedTuple


class GateKernel(NamedTuple):
    variant: str
    module: str


# The number identifies the mathematical operation; the letter identifies its
# implementation. Phase and U1 share a semantic and a numerical kernel.
GATE_KERNELS = {
    # One qubit gates
    "h": GateKernel("016-A", "one_qubit.single_target"),
    "i": GateKernel("017-A", "one_qubit.i_x"),
    "phase": GateKernel("031-A", "one_qubit.phase"),
    "rx": GateKernel("037-A", "one_qubit.single_target"),
    "ry": GateKernel("090-B", "one_qubit.single_target"),
    "rz": GateKernel("028-A", "one_qubit.rz"),
    "s": GateKernel("023-A", "one_qubit.s"),
    "sdg": GateKernel("024-A", "one_qubit.sdg"),
    "sx": GateKernel("035-A", "one_qubit.single_target"),
    "sxdg": GateKernel("036-A", "one_qubit.single_target"),
    "t": GateKernel("025-A", "one_qubit.t"),
    "tdg": GateKernel("026-A", "one_qubit.tdg"),
    "u1": GateKernel("031-B", "one_qubit.phase"),
    "u2": GateKernel("040-A", "one_qubit.single_target"),
    "u3": GateKernel("041-A", "one_qubit.single_target"),
    "x": GateKernel("018-A", "one_qubit.i_x"),
    "y": GateKernel("033-A", "one_qubit.single_target"),
    "z": GateKernel("022-A", "one_qubit.z"),
    # Two qubit gates
    "ch": GateKernel("044-A", "two_qubit.controlled"),
    "cphase": GateKernel("032-A", "two_qubit.cphase"),
    "crx": GateKernel("038-A", "two_qubit.controlled"),
    "cry": GateKernel("039-A", "two_qubit.controlled"),
    "crz": GateKernel("029-A", "two_qubit.crz"),
    "csx": GateKernel("045-A", "two_qubit.controlled"),
    "csxdg": GateKernel("046-A", "two_qubit.controlled"),
    "cx": GateKernel("002-B", "two_qubit.cx"),
    "cy": GateKernel("034-A", "two_qubit.controlled"),
    "cz": GateKernel("027-A", "two_qubit.cz"),
    "dcx": GateKernel("049-A", "two_qubit.dcx"),
    "ecr": GateKernel("050-A", "two_qubit.ecr"),
    "iswap": GateKernel("047-A", "two_qubit.iswap"),
    "iswapdg": GateKernel("048-A", "two_qubit.iswap"),
    "rxx": GateKernel("042-A", "two_qubit.rxx_ryy"),
    "ryy": GateKernel("043-A", "two_qubit.rxx_ryy"),
    "rzz": GateKernel("030-A", "two_qubit.rzz"),
    "swap": GateKernel("021-A", "two_qubit.swap"),
    # Three qubit gates
    "ccx": GateKernel("019-A", "three_qubit.ccx_cswap"),
    "cswap": GateKernel("020-A", "three_qubit.ccx_cswap"),
}


def gate_semantic_id(gate: str) -> str:
    name = {"h": "hadamard", "cx": "cnot", "u1": "phase"}.get(gate, gate)
    return f"statevector.apply.{name}.local"
