"""Route and execute native single-bit feedback with branch-local SWAPs."""

import pytest
import torch
from flagquantum.compute.remote.package import (
    CloudBackendProfile,
    validate_deployment_package,
)
from flagquantum.dynamic import DynamicCircuit
from flagquantum.experimental.dynamic import run_dynamic

from flagquantum.compiler import CouplingMap, route_to_topology
from flagquantum.runtime.dynamic.deployment import create_dynamic_deployment_package
from flagquantum.runtime.dynamic.dialects.openqasm3 import export_dynamic_qasm3
from flagquantum.runtime.dynamic.routing import route_dynamic_circuit

pytestmark = pytest.mark.integration


def test_dynamic_sabre_keeps_both_branch_layouts_and_classical_destinations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._rust")
    monkeypatch.setenv("FQ_RUST_DYNAMIC_PIPELINE", "sabre")
    coupling = CouplingMap.line(5)
    source = DynamicCircuit(5, dtype=torch.complex128)
    source.x(0)
    source.cx(0, 2)
    source.h(1)
    source.measure(1, classical_bit=3)
    source.conditional("cx", (0, 4), classical_bit=3, equals=1)
    source.conditional("x", 3, classical_bit=3, equals=0)
    source.measure(4, classical_bit=0)
    source.measure(3, classical_bit=2)
    source.measure(2, classical_bit=1)

    routed = route_dynamic_circuit(source, coupling)
    ir = routed.to_ir()
    routing = ir.metadata["routing"]
    assert routing["mapping_restored"]
    assert routing["pre_restore_logical_to_physical"] != tuple(range(5))
    assert routing["final_logical_to_physical"] == tuple(range(5))
    assert routing["conditional_routing_semantics"] == "guarded_swap_sandwich"
    branch_swaps = [
        op
        for op in ir.instructions
        if op.metadata.get("routing_phase") in {"branch_forward", "branch_restore"}
    ]
    assert branch_swaps and all(
        op.metadata["conditions"] == ((3, 1),) for op in branch_swaps
    )
    assert all(
        coupling.has_edge(*op.wires) for op in ir.instructions if len(op.wires) == 2
    )
    actual = run_dynamic(routed, shots=64, seed=19)
    expected = run_dynamic(source, shots=64, seed=19)
    assert set(actual.classical_bits[:, 3].tolist()) == {0, 1}
    assert torch.equal(actual.classical_bits, expected.classical_bits)
    assert torch.equal(actual.samples, expected.samples)
    qasm = export_dynamic_qasm3(routed)
    assert sum("if (c[3] == true) { swap" in line for line in qasm.splitlines()) == len(
        branch_swaps
    )
    assert "if (c[3] == false) { x" in qasm
    assert all(f"c[{bit}] = measure" in qasm for bit in range(4))
    backend = CloudBackendProfile(
        provider="test",
        name="dynamic-qpu",
        n_qubits=5,
        supports_openqasm=True,
        supports_dynamic_circuits=True,
        coupling_map=coupling,
        basis_gates=("h", "x", "cx", "swap"),
        max_classical_bits=4,
    )
    package = create_dynamic_deployment_package(routed, backend=backend, shots=64)
    assert validate_deployment_package(package) is package
    assert package.metadata["routing_reused"] is True
    assert package.qasm == qasm


def test_dynamic_sabre_preserves_readers_across_a_classical_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._rust")
    monkeypatch.setenv("FQ_RUST_DYNAMIC_PIPELINE", "sabre")
    source = DynamicCircuit(5)
    source.x(3)
    source.measure(3, classical_bit=2)
    source.conditional("x", 0, classical_bit=2, equals=1)
    source.conditional("x", 4, classical_bit=2, equals=1)
    source.measure(1, classical_bit=2)
    source.conditional("cx", (4, 2), classical_bit=2, equals=0)
    ir = route_to_topology(source.to_ir(), CouplingMap.line(5), strategy="sabre")
    routed = DynamicCircuit.from_ir(ir)
    result = run_dynamic(routed, shots=4, seed=19)
    assert result.samples.tolist() == [[1, 0, 1, 1, 1]] * 4
    assert result.classical_bits[:, 2].tolist() == [0] * 4
    placed = [
        op.metadata["source_instruction_index"]
        for op in routed.to_ir().instructions
        if "layout_mapped" in op.metadata
    ]
    assert placed.index(1) < min(placed.index(2), placed.index(3))
    assert max(placed.index(2), placed.index(3)) < placed.index(4) < placed.index(5)


def test_dynamic_sabre_moves_both_operands_and_restores_their_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._rust")
    monkeypatch.setenv("FQ_RUST_DYNAMIC_PIPELINE", "sabre")
    source = DynamicCircuit(6)
    source.x(5)
    source.x(2)
    source.measure(2, classical_bit=0)
    source.conditional("cx", (5, 0), classical_bit=0)
    routed = route_dynamic_circuit(source, CouplingMap.line(6))
    program = routed.to_ir()
    forward = tuple(
        op.wires
        for op in program
        if op.metadata.get("routing_phase") == "branch_forward"
    )
    assert len(forward) == 4
    assert set(forward[0]).isdisjoint(forward[1])
    assert next(op for op in program if op.name == "cx").wires == (3, 2)
    result = run_dynamic(routed, shots=3, seed=19)
    assert result.samples.tolist() == [[1, 0, 1, 0, 0, 1]] * 3


def test_dynamic_sabre_routes_multiple_guarded_gates_in_one_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._rust")
    coupling = CouplingMap.line(6)
    source = DynamicCircuit(6, dtype=torch.complex128)
    source.x(5)
    source.h(2)
    source.measure(2, classical_bit=3)
    source.conditional("cx", (5, 0), classical_bit=3)
    source.conditional("x", 5, classical_bit=3)
    source.conditional("cx", (0, 5), classical_bit=3)
    source.conditional("x", 3, classical_bit=3, equals=0)
    source.measure(1, classical_bit=3)
    source.conditional("x", 4, classical_bit=3, equals=0)
    source.measure(0, classical_bit=0)
    source.measure(3, classical_bit=1)

    monkeypatch.delenv("FQ_RUST_DYNAMIC_PIPELINE", raising=False)
    legacy = route_dynamic_circuit(source, coupling).to_ir()
    monkeypatch.setenv("FQ_RUST_DYNAMIC_PIPELINE", "sabre")
    routed = route_dynamic_circuit(source, coupling)
    program = routed.to_ir()
    assert legacy.metadata["routing"]["inserted_swap_count"] == 16
    assert program.metadata["routing"]["inserted_swap_count"] == 8
    guarded = tuple(
        op for op in program if op.metadata.get("routing_branch_anchor") == 3
    )
    assert len(guarded) == 11
    assert all(op.metadata["conditions"] == ((3, 1),) for op in guarded)
    assert [
        op.metadata["source_instruction_index"] for op in guarded if op.name != "swap"
    ] == [3, 4, 5]
    expected = run_dynamic(source, shots=64, seed=19)
    actual = run_dynamic(routed, shots=64, seed=19)
    assert set(actual.classical_bits[:, 0].tolist()) == {0, 1}
    assert torch.equal(expected.samples, actual.samples)
    assert torch.equal(expected.classical_bits, actual.classical_bits)

    backend = CloudBackendProfile(
        provider="test",
        name="dynamic-qpu",
        n_qubits=6,
        supports_openqasm=True,
        supports_dynamic_circuits=True,
        coupling_map=coupling,
        basis_gates=("h", "x", "cx", "swap"),
        max_classical_bits=4,
    )
    package = create_dynamic_deployment_package(routed, backend=backend, shots=64)
    assert validate_deployment_package(package) is package
    assert package.metadata["routing_reused"]
    assert package.qasm.count("if (c[3] == true) {") == 1
    branch = package.qasm.split("if (c[3] == true) {\n", 1)[1].split("\n}", 1)[0]
    assert len(branch.splitlines()) == 11
    assert "measure " not in branch
