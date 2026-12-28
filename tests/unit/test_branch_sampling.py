"""Compare depth-first sampling with native dynamic trajectories."""

import pytest
import torch

from flagquantum.dynamic import DynamicCircuit
from flagquantum.runtime.dynamic.execution import run_dynamic
from flagquantum.simulation.statevector.branch_sampling import sample_branches

pytestmark = pytest.mark.unit


def test_feedback_reset_and_sparse_register():
    c = DynamicCircuit(2).h(0).cx(0, 1).measure(0, classical_bit=2)
    c.conditional("x", 1, classical_bit=2).reset(0)
    result = sample_branches(c, shots=4096, seed=13)
    assert not result.samples.any()
    assert (result.classical_bits[:, :2] == -1).all()
    assert result.populated_leaves == 2 and result.gate_applications == 4
    assert result.peak_pending_states == 2
    assert result.classical_bits[:, 2].float().mean().item() == pytest.approx(
        0.5, abs=0.04
    )
    assert torch.equal(
        result.classical_bits, sample_branches(c, shots=4096, seed=13).classical_bits
    )


@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("shots", [128, 1024])
def test_against_trajectory_histogram(depth, shots):
    c = DynamicCircuit(2)
    for _ in range(depth):
        c.h(0).measure(0).conditional("x", 1, classical_bit=0)
    result = sample_branches(c, shots=shots, seed=18)
    reference = run_dynamic(c, shots=shots, seed=22, strategy="trajectory")

    def frequencies(samples):
        return torch.bincount(samples @ torch.tensor([2, 1]), minlength=4) / shots

    assert torch.equal(result.samples[:, 0], result.classical_bits[:, 0])
    assert result.populated_leaves <= 2**depth
    assert result.peak_pending_states <= depth + 1
    assert (
        frequencies(result.samples) - frequencies(reference.samples.reshape(-1, 2))
    ).abs().max() < 4 / shots**0.5


def test_refuses_trainable_trajectory():
    with pytest.raises(ValueError, match="detached"):
        sample_branches(
            DynamicCircuit(1).ry(0, torch.tensor(0.3, requires_grad=True)),
            shots=2,
            seed=1,
        )
