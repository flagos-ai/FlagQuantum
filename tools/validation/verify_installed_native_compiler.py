"""Verify that the installed wheel uses the native compiler without SDKs."""

from __future__ import annotations

from importlib.util import find_spec

import torch

import flagquantum as fq
from flagquantum.compiler import CouplingMap
from flagquantum.compiler.construction.dynamic import (
    conditional_instruction,
    measurement_instruction,
)
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.runtime.options import ExecutionOptions


def main() -> None:
    assert find_spec("qiskit") is None and find_spec("cirq") is None
    assert find_spec("flagquantum.compiler._rust") is not None
    assert find_spec("flagquantum.compiler._upstream_compiler") is not None

    topology = CouplingMap.line(3)
    target = {"coupling_map": topology, "basis_gates": ("rx", "rz", "cz")}
    static = fq.Circuit(3).h(0).cx(0, 2).to_ir()
    static_compiled = fq.compile(static, target=target)
    assert "native_topology_compilation" in static_compiled.metadata
    assert all(
        topology.has_edge(*op.wires) for op in static_compiled if len(op.wires) == 2
    )

    source = CircuitIR(
        3,
        (
            Instruction("x", (2,)),
            Instruction("x", (1,)),
            measurement_instruction(1, classical_bit=0),
            conditional_instruction("cx", (2, 0), conditions={0: 1}),
            measurement_instruction(0, classical_bit=1),
        ),
        dtype="complex128",
    )
    compiled = fq.compile(source, target=target)
    assert "native_topology_compilation" in compiled.metadata
    assert all(topology.has_edge(*op.wires) for op in compiled if len(op.wires) == 2)
    options = ExecutionOptions(seed=19)
    expected = fq.run(source, options=options, shots=16)
    actual = fq.run(CircuitIR.from_json(compiled.to_json()), options=options, shots=16)
    torch.testing.assert_close(
        actual.measurements[1].value, expected.measurements[1].value
    )
    print(
        "Installed native compiler routed, serialized, and executed SDK-free feedback."
    )


if __name__ == "__main__":
    main()
