"""Compare the uniform permutation fast path against independent dense execution."""

from random import Random
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from benchmarks.synthesis.devices import polynomial
from flagquantum import synth
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.statevector.reversible_support import (
    uniform_permutation_state,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_random_reversible_networks(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FLAGQUANTUM_UNIFORM_PERMUTATION", raising=False)
    rng = Random(824)
    for width in range(4, 9):
        circuit = fq.Circuit(width, dtype=dtype, device="cpu")
        for wire in rng.sample(range(width), width - 2):
            circuit.h(wire)
        for _ in range(40):
            a, b, c = rng.sample(range(width), 3)
            circuit.x(a).cx(a, b).ccx(a, b, c)
        state = uniform_permutation_state(
            circuit.to_ir().instructions, width, torch.device("cpu"), dtype
        )
        assert state is not None
        torch.testing.assert_close(state.reshape(-1), circuit.state().reshape(-1))


@pytest.mark.parametrize(
    "other",
    [
        Instruction("h", (0,)),
        Instruction("z", (1,)),
        Instruction("cx", (1, 3)),
        Instruction("x", (1,), metadata={"condition": 1}),
        Instruction("x", (1,), matrix=torch.eye(2)),
    ],
)
def test_unsupported_steps_decline(other: Instruction) -> None:
    steps = (Instruction("h", (0,)), Instruction("cx", (0, 1)), other)
    assert (
        uniform_permutation_state(steps, 3, torch.device("cpu"), torch.complex64)
        is None
    )


def test_opt_in_preserves_plan_and_full_state(monkeypatch: pytest.MonkeyPatch) -> None:
    program = synth.synthesize(
        polynomial,
        inputs={"x": synth.UInt(2), "y": synth.UInt(2)},
        input_state=synth.InputState.uniform(),
    )
    monkeypatch.delenv("FLAGQUANTUM_UNIFORM_PERMUTATION", raising=False)
    ref = fq.run(program)
    monkeypatch.setenv("FLAGQUANTUM_UNIFORM_PERMUTATION", "1")
    with patch(
        "flagquantum.simulation.statevector.local._statevector_batch_input",
        side_effect=AssertionError,
    ):
        actual = fq.run(program)
    assert actual.plan.identity == ref.plan.identity
    torch.testing.assert_close(actual.statevector(), ref.statevector())
    assert dict(program.probabilities(actual)) == pytest.approx(
        dict(program.probabilities(ref))
    )
