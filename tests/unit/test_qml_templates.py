"""Check ordered template circuits against hand-written gates and gradients."""

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.quantum_ml import templates as t

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("style", ["basic", "strong"])
@pytest.mark.parametrize("order", [(1,), (2, 0), (3, 0, 2, 1)])
def test_matches_explicit_circuit_and_gradient(order, style):
    width = len(order)
    weights = t.initial_weights(2, width, seed=11, style=style, dtype=torch.float64)
    actual = fq.Circuit(max(order) + 1, dtype="complex128").h(order[0])
    reference = fq.Circuit(max(order) + 1, dtype="complex128").h(order[0])
    t.append_entangling_layers(
        actual, weights, order, style=style, axis="Y" if style == "basic" else None
    )
    for layer, angles in enumerate(weights):
        for q, a in zip(order, angles, strict=True):
            if style == "basic":
                reference.ry(q, a)
            else:
                reference.rz(q, a[0]).ry(q, a[1]).rz(q, a[2])
        if width == 2:
            reference.cx(2, 0)
            if style == "strong":
                reference.cx(0, 2)
        if width == 4:
            if style == "strong" and layer == 1:
                reference.cx(3, 2).cx(0, 1).cx(2, 3).cx(1, 0)
            else:
                reference.cx(3, 0).cx(0, 2).cx(2, 1).cx(1, 3)
    a, b = (fq.run(c).to_statevector() for c in (actual, reference))
    torch.testing.assert_close(a, b)
    gradients = [torch.autograd.grad(x.real.sum(), weights)[0] for x in (a, b)]
    torch.testing.assert_close(*gradients)


def test_local_rng_and_custom_offsets():
    before = torch.random.get_rng_state()
    a = t.initial_weights(1, 3, seed=5)
    assert a.is_leaf and a.requires_grad
    torch.testing.assert_close(a, t.initial_weights(1, 3, seed=5))
    assert torch.equal(before, torch.random.get_rng_state())
    c = fq.Circuit(3).x(0)
    t.append_entangling_layers(c, torch.zeros_like(a), [0, 1, 2], distances=[2])
    r = fq.Circuit(3).x(0).cx(0, 2).cx(1, 0).cx(2, 1)
    torch.testing.assert_close(fq.run(c).to_statevector(), fq.run(r).to_statevector())


@pytest.mark.parametrize(
    "qubits,kwargs",
    [
        ([0, 0], {}),
        ([1, 2], {}),
        ([0], {}),
        ([0, 1], {"axis": "invalid"}),
        ([0, 1], {"distances": [1, 0]}),
        ([0, 1], {"style": "strong"}),
    ],
)
def test_validation_precedes_mutation(qubits, kwargs):
    c = fq.Circuit(2)
    with pytest.raises(ValueError):
        t.append_entangling_layers(c, torch.ones(2, 2), qubits, **kwargs)
    torch.testing.assert_close(
        fq.run(c).to_statevector(), fq.run(fq.Circuit(2)).to_statevector()
    )


def test_existing_builders_remain_available():
    with pytest.raises(ValueError):
        t.amplitude_encode([0.0, 0.0])
    assert t.angular_encode([0.2, 0.4], qubits=[2, 0]).n_qubits == 3
    count = t.hardware_efficient_parameter_count(2, 1)
    c = t.hardware_efficient_ansatz(2, 1, torch.zeros(count))
    torch.testing.assert_close(
        fq.run(c).to_statevector(), fq.run(fq.Circuit(2)).to_statevector()
    )


@pytest.mark.parametrize("style", ["basic", "strong"])
def test_module_can_capture_and_train_entanglers(style):
    shape = t.entangling_shape(2, 2, style=style)

    def build(weights, inputs):
        program = fq.Circuit(2).ry(0, inputs[0])
        t.append_entangling_layers(program, weights.reshape(shape), [0, 1], style=style)
        return program

    weights = t.initial_weights(2, 2, seed=4, style=style).detach().flatten()
    model = fq.Module(build, weights.numel(), init=weights)
    loss = model(torch.tensor([0.4])).sum()
    loss.backward()
    assert next(model.parameters()).grad.norm() > 0
