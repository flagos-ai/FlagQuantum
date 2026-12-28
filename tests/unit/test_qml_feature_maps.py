"""Batched features preserve both input gradients and shared layer gradients."""

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.quantum_ml.feature_maps import (
    data_reuploading,
    iqp_embedding,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", ["iqp", "reupload"])
def test_batch_against_rows(mode):
    x = torch.tensor(
        [[0.2, -0.4], [0.7, 0.51], [-0.3, 0.91]],
        dtype=torch.float64,
        requires_grad=True,
    )
    w = torch.linspace(0.1, 0.8, 8, dtype=x.dtype).reshape(2, 2, 2).requires_grad_()

    def run(features):
        c = (
            iqp_embedding(features, qubits=[2, 0], pairs=[(0, 2)], repeats=2)
            if mode == "iqp"
            else data_reuploading(features, w, qubits=[2, 0])
        )
        return fq.run(c, outputs=fq.expectation(fq.X(2))).expectation().reshape(-1)

    batch = run(x)
    rows = torch.cat([run(row) for row in x])
    torch.testing.assert_close(batch, rows)
    args = (x, w) if mode == "reupload" else (x,)
    actual = torch.autograd.grad(batch.sum(), args)
    expected = torch.autograd.grad(rows.sum(), args)
    for a, b in zip(actual, expected, strict=True):
        assert a.norm() > 1e-6
        torch.testing.assert_close(a, b)


def test_iqp_matches_diagonal_phases():
    x = torch.tensor([0.2, -0.7], dtype=torch.float64)
    signs = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=x.dtype)
    phase = signs @ x + signs.prod(dim=1) * x.prod()
    state = fq.run(iqp_embedding(x)).to_statevector().flatten()
    torch.testing.assert_close(state, torch.exp(-0.5j * phase) / 2)


@pytest.mark.parametrize("pairs", [[(0, 0)], [(0, 1), (1, 0)], [(1, 2)]])
def test_invalid_edges(pairs):
    with pytest.raises(ValueError, match="pair"):
        iqp_embedding(torch.ones(2), pairs=pairs)


def test_invalid_weight_width():
    with pytest.raises(ValueError, match="weights"):
        data_reuploading(torch.ones(3), torch.ones(1, 2, 2))


def test_module_capture_with_batched_reuploading() -> None:
    def build(parameters, inputs):
        return data_reuploading(inputs, parameters.reshape(2, 2, 2))

    model = fq.Module(build, 8, init=torch.full((8,), 0.3))
    model(torch.tensor([[0.1, 0.3], [-0.2, 0.4]])).sum().backward()
    assert next(model.parameters()).grad.norm() > 0
