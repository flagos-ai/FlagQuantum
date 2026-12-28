"""One optimization step and agreement of the two pooling conventions."""

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.quantum_ml.convolution import quantum_convolution

pytestmark = pytest.mark.unit


def test_four_features_share_weights_and_train():
    x = torch.tensor([0.1, 0.4, -0.3, 0.25])
    w = torch.full((2, 3), 0.21, requires_grad=True)

    def loss():
        c = quantum_convolution(x, w)
        assert sum(op.name == "rzz" for op in c.to_ir().instructions) == 3
        return fq.run(c, outputs=fq.expectation(fq.X(0))).expectation().square().sum()

    before = loss()
    before.backward()
    assert w.grad.shape == (2, 3)
    with torch.no_grad():
        w.sub_(0.05 * w.grad)
    assert loss() < before


def test_feedback_and_unitary_keep_the_same_active_qubit():
    x = torch.tensor([0.0, 0.0, 0.0, torch.pi])
    w = torch.zeros(2, 3)
    c = quantum_convolution(x, w)
    assert fq.run(
        c, outputs=fq.expectation(fq.Z(0))
    ).expectation().item() == pytest.approx(-1)
    feedback = quantum_convolution(x, w, pooling="feedback")
    result = fq.run(feedback, options=fq.ExecutionOptions(shots=32, seed=7))
    assert result.require_samples()[:, 0].tolist() == [1] * 32
    with pytest.raises(ValueError, match="detached"):
        quantum_convolution(x, w.requires_grad_(), pooling="feedback")


def test_module_capture_with_unitary_pooling() -> None:
    def build(parameters, inputs):
        return quantum_convolution(inputs, parameters.reshape(2, 3))

    model = fq.Module(build, 6, init=torch.full((6,), 0.3))
    model(torch.tensor([0.1, 0.3, -0.2, 0.4])).sum().backward()
    assert next(model.parameters()).grad.norm() > 0
