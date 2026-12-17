"""Bounded direct readout and automatic dense selection."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from benchmarks.synthesis.devices import polynomial
from flagquantum import synth

pytestmark = pytest.mark.integration
SUPPORT = "flagquantum.simulation.statevector.reversible_support"


def build(x: int, y: int, *, uniform: bool = True) -> synth.Program:
    return synth.synthesize(
        polynomial,
        inputs={"x": synth.UInt(x), "y": synth.UInt(y)},
        input_state=(
            synth.InputState.uniform() if uniform else synth.InputState.basis(x=1, y=0)
        ),
    )


def test_sparse_matches_dense_and_aggregates_collisions() -> None:
    program = build(2, 2)
    ref = fq.run(program)
    for names in (("result",), ("y", "result", "x"), ("y",)):
        sparse = program.sparse_probabilities(registers=names)
        assert dict(sparse) == pytest.approx(
            dict(program.probabilities(ref, registers=names))
        )
        assert sparse.diagnostics["probability_mass"] == 1
    assert len(program.sparse_probabilities(registers=("y",), max_keys=4)) == 4
    with pytest.raises(ValueError, match="max_keys"):
        program.sparse_probabilities(registers=("y",), max_keys=3)


def test_limits_and_layout_are_checked_before_execution() -> None:
    program = build(2, 2)
    with patch("torch.arange", side_effect=AssertionError):
        with pytest.raises(ValueError, match="max_support"):
            program.sparse_probabilities(max_support=15)
        with pytest.raises(ValueError, match="positive"):
            program.sparse_probabilities(max_keys=True)
        with pytest.raises(ValueError, match="distinct"):
            program.sparse_probabilities(registers=("x", "x"))
        with pytest.raises(ValueError, match="logical registers"):
            replace(program, registers={}).sparse_probabilities()


def test_fifty_qubits_no_dense_execution() -> None:
    program = build(6, 7)
    assert program.circuit.n_wires == 50
    with (
        patch(
            "flagquantum.simulation.statevector.local._execute_statevector",
            side_effect=AssertionError,
        ),
        patch(SUPPORT + ".uniform_permutation_state", side_effect=AssertionError),
    ):
        observed = program.sparse_probabilities(registers=("x", "y", "result"))
    assert dict(observed) == {
        (x, y, x * x + y): 1 / 8192 for x in range(64) for y in range(128)
    }
    assert observed.diagnostics["scanned_amplitudes"] == 8192


def test_unsupported_does_not_run_dense() -> None:
    program = build(2, 2, uniform=False)
    with (
        patch(
            "flagquantum.simulation.statevector.local._execute_statevector",
            side_effect=AssertionError,
        ),
        pytest.raises(ValueError, match="uniform H prefix"),
    ):
        program.sparse_probabilities()


def test_automatic_dense_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    program = build(3, 1).to_device("cpu", precision="complex64")
    assert program.circuit.n_wires == 22
    monkeypatch.delenv("FLAGQUANTUM_UNIFORM_PERMUTATION", raising=False)
    with patch(
        "flagquantum.simulation.statevector.local._statevector_batch_input",
        side_effect=AssertionError,
    ):
        observed = fq.run(program)
    monkeypatch.setenv("FLAGQUANTUM_UNIFORM_PERMUTATION", "0")
    with patch(SUPPORT + ".uniform_permutation_state", side_effect=AssertionError):
        original = fq.run(program)
    torch.testing.assert_close(
        observed.statevector(), original.statevector(), atol=1e-6, rtol=0
    )
