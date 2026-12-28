"""Keep the offline guide tied to an executable two-output training problem."""

import pytest
import torch

import flagquantum as fq
from examples.training.first_quantum_model import circuit, train_model

pytestmark = pytest.mark.unit


def test_two_observable_columns_follow_the_declared_order() -> None:
    inputs = torch.tensor([[-0.6], [0.1], [0.8]])
    weights = torch.tensor([0.2, 0.7])
    result = fq.run(
        circuit(weights, inputs),
        outputs=[fq.expectation(fq.Z(0)), fq.expectation(fq.Z(1))],
    )
    signal = torch.cos(inputs[:, 0] + weights[0])
    torch.testing.assert_close(result.expectation(0).reshape(-1), signal)
    torch.testing.assert_close(
        result.expectation(1).reshape(-1), signal * weights[1].cos()
    )


def test_offline_example_reproducibly_updates_both_weights() -> None:
    curve, gradient, delta = train_model()
    assert curve.shape == (41,)
    assert torch.isfinite(curve).all()
    assert curve[-1] < curve[0] * 1e-4
    assert (gradient.abs() > 1e-5).all()
    assert (delta.abs() > 1e-3).all()
    torch.testing.assert_close(curve, train_model()[0])
