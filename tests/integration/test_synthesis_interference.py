"""Phase-sensitive sparse comparisons and bounded route selection."""

from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from benchmarks.synthesis.interference import build
from examples.synthesis.functions.grover_operator.main import build_program
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.statevector.sparse_interference import sparse_state

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("angle", [0.0, 0.73, -1.25])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_coherent_parity_interference(angle, precision) -> None:
    program = build(2, 2, angle).to_device("cpu", precision=precision)
    result = fq.run(program)
    ref = result.statevector().reshape(-1)
    indices, values = sparse_state(
        tuple(g for layer in result.plan.layers for g in layer.instructions),
        program.circuit.n_wires,
        ref.device,
        ref.dtype,
        65536,
    )
    full = torch.zeros_like(ref)
    full[indices] = values
    torch.testing.assert_close(
        full, ref, atol=1e-6 if precision == "complex64" else 1e-10, rtol=0
    )
    names = ("y", "result", "x")
    observed = program.auto_probabilities(registers=names)
    assert observed.diagnostics["execution_path"] == "sparse"
    assert dict(observed) == pytest.approx(
        dict(program.probabilities(result, registers=names)), abs=1e-6
    )


def test_sparse_readout_validates_once_per_call() -> None:
    from flagquantum.runtime import execution_plan_contract as contract

    program = build(2, 2, 0.73)
    with patch.object(
        contract, "_inspect_plan_payload", wraps=contract._inspect_plan_payload
    ) as inspect:
        automatic = program.auto_probabilities()
        assert inspect.call_count == 1
        explicit = program.sparse_probabilities()
        assert inspect.call_count == 2
    assert dict(automatic) == pytest.approx(dict(explicit))


def test_grover_dense_and_forced_sparse() -> None:
    program = build_program()
    names = ("x", "y")
    dense = program.auto_probabilities(registers=names)
    assert dense.diagnostics["execution_path"] == "statevector"
    sparse = program.auto_probabilities(registers=names, max_dense_bytes=1)
    assert sparse.diagnostics["execution_path"] == "sparse"
    assert dict(sparse) == pytest.approx(dict(dense), abs=1e-10)


def test_support_overflow_never_retries_dense() -> None:
    program = build(6, 7, 0.73)
    with patch("flagquantum._api.run", side_effect=AssertionError):
        with pytest.raises(ValueError, match="max_support"):
            program.auto_probabilities(max_support=8)
        observed = program.auto_probabilities(registers=("x", "y", "result"))
        assert observed.diagnostics["execution_path"] == "sparse"
        assert len(observed) == 4096
        assert observed.diagnostics["probability_mass"] == pytest.approx(1.0)


def test_exact_destructive_interference_and_live_limit() -> None:
    steps = (Instruction("h", (0,)), Instruction("z", (0,)), Instruction("h", (0,)))
    indices, values = sparse_state(steps, 50, torch.device("cpu"), torch.complex128, 2)
    assert indices.tolist() == [1 << 49]
    assert values.item() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="max_support"):
        sparse_state(steps, 50, torch.device("cpu"), torch.complex128, 1)


def test_unsupported_budget_rejection() -> None:
    from benchmarks.synthesis.devices import polynomial
    from flagquantum import synth

    p = synth.synthesize(
        polynomial,
        inputs={"x": synth.UInt(2), "y": synth.UInt(2)},
        input_state=synth.InputState.basis(x=1, y=2),
    )
    with (
        patch("flagquantum._api.run", side_effect=AssertionError),
        pytest.raises(ValueError, match="budget"),
    ):
        p.auto_probabilities(max_dense_bytes=1)


@pytest.mark.parametrize("seed", [3, 17, 41])
def test_static_gate_mix_against_dense(seed: int) -> None:
    from random import Random

    rng = Random(seed)
    circuit = fq.Circuit(5, dtype=torch.complex128)
    for wire in range(5):
        circuit.h(wire)
    for gate in (
        "z",
        "s",
        "sdg",
        "t",
        "tdg",
        "phase",
        "rz",
        "cz",
        "cphase",
        "rzz",
        "rx",
        "ry",
        "u3",
    ):
        a, b = rng.sample(range(5), 2)
        wires = (a, b) if gate in ("cz", "cphase", "rzz") else (a,)
        params = {}
        if gate in ("phase", "rz", "cphase", "rzz", "rx", "ry", "u3"):
            params["theta"] = rng.uniform(-3, 3)
        if gate == "u3":
            params.update(phi=0.43, lbd=-0.9)
        circuit.gate(gate, wires, **params)
        circuit.h(a).cx(a, b)
    idx, amp = sparse_state(
        circuit.to_ir().instructions, 5, torch.device("cpu"), torch.complex128, 32
    )
    ref = circuit.state().reshape(-1)
    observed = torch.zeros_like(ref)
    observed[idx] = amp
    torch.testing.assert_close(observed, ref, atol=1e-11, rtol=0)
