"""Check trajectory filtering and coherent records independently."""

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.dynamic_measurements import defer_measurements, postselect
from flagquantum.dynamic import DynamicCircuit

pytestmark = pytest.mark.unit


def _run(c):
    return fq.run(c, options=fq.ExecutionOptions(shots=128, seed=7))


def test_register_selection_keeps_alignment_after_reset():
    c = DynamicCircuit(2).h(0).cx(0, 1).measure(0, classical_bit=2)
    c.conditional("x", 1, classical_bit=2).reset(0).measure(0, classical_bit=0)
    r = _run(c)
    s = postselect(r, {2: 1, 0: 0})
    assert 0 < s.accepted < s.total_shots == 128
    assert s.registers[:, 2].all()
    assert not s.probabilities().any()
    assert s.accepted + postselect(r, {2: 0}).accepted == 128
    with pytest.raises(ValueError, match="undefined"):
        postselect(r, {1: 0})
    empty = postselect(r, {0: 1})
    assert empty.accepted == 0
    with pytest.raises(ValueError, match="no accepted"):
        empty.probabilities()


def test_feedback_joint_distribution_matches_trajectories():
    c = DynamicCircuit(3).x(0).measure(0, classical_bit=3).measure(1, classical_bit=2)
    c.conditional("x", 2, conditions={3: 1, 2: 0})
    static, bits = defer_measurements(c)
    assert bits == {3: 3, 2: 4}
    assert _run(c).require_samples().tolist() == [[1, 0, 1]] * 128
    p = fq.run(static, outputs=fq.probabilities()).probabilities
    assert p[0, 0b10110].item() == pytest.approx(1)


def test_entangled_feedback_and_unconditional_derivative():
    theta = torch.tensor(0.72, dtype=torch.float64, requires_grad=True)
    c = (
        DynamicCircuit(2, dtype="complex128")
        .ry(0, theta)
        .measure(0)
        .conditional("x", 1, classical_bit=0)
    )
    static, _ = defer_measurements(c)
    p = fq.run(static, outputs=fq.probabilities()).probabilities
    torch.testing.assert_close(p[0, 7], (theta / 2).sin().square())
    torch.testing.assert_close(p[0, 0], (theta / 2).cos().square())
    z = fq.run(static, outputs=fq.expectation(fq.Z(1))).expectation()
    z.sum().backward()
    torch.testing.assert_close(theta.grad, -theta.sin())


@pytest.mark.parametrize("kind", ["reset", "overwrite", "gate"])
def test_refuses_unsupported_instruction_with_position(kind):
    c = DynamicCircuit(2).measure(0)
    if kind == "reset":
        c.reset(0)
    elif kind == "overwrite":
        c.measure(1, classical_bit=0)
    else:
        c.conditional("z", 1, classical_bit=0)
    with pytest.raises(ValueError, match="instruction 1"):
        defer_measurements(c)
