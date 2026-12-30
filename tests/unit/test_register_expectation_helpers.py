"""Expectation helpers must read the state a register circuit actually executed."""

import pytest
import torch

import flagquantum as fq

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (0, [[-1.0, 1.0]]),
        (1, [[1.0, -1.0]]),
    ],
)
def test_expectation_z_reads_the_state_of_a_register_circuit(
    target: int, expected: list[list[float]]
) -> None:
    register = fq.Register(2)
    circuit = fq.Circuit(register).x(target)

    torch.testing.assert_close(
        circuit.expectation_z(), torch.tensor(expected, dtype=torch.float32)
    )
    torch.testing.assert_close(
        circuit.expectation_z(target),
        torch.tensor([[expected[0][target]]], dtype=torch.float32),
    )


def test_expectation_ps_reads_the_state_of_a_register_circuit() -> None:
    register = fq.Register(2)
    circuit = fq.Circuit(register).h(0).x(1)

    torch.testing.assert_close(
        circuit.expectation_ps(x=(0,), z=(1,)),
        torch.tensor([-1.0], dtype=torch.float32),
    )
    torch.testing.assert_close(
        circuit.expectation_ps(z=(0, 1)),
        torch.tensor([0.0], dtype=torch.float32),
    )
