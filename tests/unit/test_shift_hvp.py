"""Independent mixed derivatives and evaluation counts for Hessian actions."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import ValidationError
from flagquantum.gradients import parameter_shift_hessian, parameter_shift_hvp

pytestmark = pytest.mark.unit


def _build(p):
    a, b = p.flatten()
    return fq.Circuit(2, dtype="complex128").ry(0, a).ry(1, b).cx(0, 1)


def _loss(c):
    return fq.run(c, outputs=fq.expectation(fq.Z(1))).expectation()


def test_hvp_matches_nonzero_mixed_derivatives():
    point = torch.tensor([[0.43, -0.52]], dtype=torch.float64, requires_grad=True)
    direction = torch.tensor([[0.3, 0.7]], dtype=torch.float64)
    diag = -point.cos().prod()
    mixed = point.sin().prod()
    reference = torch.stack([diag, mixed, mixed, diag]).reshape(2, 2)
    dense = parameter_shift_hessian(_build, point, _loss).reshape(2, 2)
    torch.testing.assert_close(dense, reference)
    hvp = parameter_shift_hvp(_build, point, _loss, direction)
    assert hvp.shape == point.shape and not hvp.requires_grad
    torch.testing.assert_close(hvp.flatten(), reference @ direction.flatten())


@pytest.mark.parametrize(
    "direction,calls", [([0.0, 0.0], 0), ([1.0, 0.0], 7), ([1.0, 2.0], 14)]
)
def test_zero_columns_skip_loss_evaluations(direction, calls):
    observed = []

    def evaluate(c):
        observed.append(c)
        return _loss(c)

    parameter_shift_hvp(_build, torch.ones(2), evaluate, torch.tensor(direction))
    assert len(observed) == calls


@pytest.mark.parametrize("bad", [torch.ones(1), torch.tensor([0.0, float("nan")])])
def test_invalid_direction(bad):
    with pytest.raises(ValidationError, match="direction"):
        parameter_shift_hvp(_build, torch.ones(2), _loss, bad)
