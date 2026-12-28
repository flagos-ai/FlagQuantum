"""Check coherent feedback and exact conditioning against analytic expressions."""

import pytest
import torch

from flagquantum.algorithms.dynamic_measurements import conditional_probabilities
from flagquantum.dynamic import DynamicCircuit

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("axis", ["rx", "ry", "rz"])
@pytest.mark.parametrize("bit", [0, 1])
def test_feedback_derivatives(axis, bit):
    x, y = torch.tensor([0.7, -0.4], dtype=torch.float64, requires_grad=True).unbind()
    c = DynamicCircuit(2, dtype="complex128").ry(0, x).measure(0, classical_bit=3)
    if axis == "rz":
        c.h(1)
    c.conditional(axis, 1, classical_bit=3, equals=bit, params={"theta": y})
    if axis == "rz":
        c.h(1)
    p, success = conditional_probabilities(c, {3: bit})
    target = p[:, 1::2].sum()
    torch.testing.assert_close(target, (y / 2).sin().square())
    torch.testing.assert_close(
        success.sum(), ((x / 2).sin() if bit else (x / 2).cos()).square()
    )
    dx, dy = torch.autograd.grad(target, (x, y), retain_graph=True)
    torch.testing.assert_close(dx, torch.zeros_like(x))
    torch.testing.assert_close(dy, y.sin() / 2)
    torch.testing.assert_close(
        torch.autograd.grad(success.sum(), x)[0], (2 * bit - 1) * x.sin() / 2
    )


def test_partial_records_and_reversed_order():
    c = (
        DynamicCircuit(3)
        .x(1)
        .measure(0, classical_bit=4)
        .measure(1, classical_bit=2)
        .h(2)
        .measure(2, classical_bit=1)
    )
    p, success = conditional_probabilities(c, {2: 1, 4: 0})
    torch.testing.assert_close(p[0, 2:4], torch.full((2,), 0.5))
    assert success.item() == pytest.approx(1)


@pytest.mark.parametrize("condition", [{0: 1}, {1: 0}, {0: 2}, {}])
def test_impossible_or_invalid_records(condition):
    with pytest.raises(ValueError):
        conditional_probabilities(DynamicCircuit(1).measure(0), condition)
