"""Validate explicit adjoint evidence and derivatives against a native forward graph."""

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.adjoint import adjoint_gradient

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_angle_and_weighted_terms(dtype):
    a, b = fq.Parameter("a"), fq.Parameter("b")
    c = fq.Circuit(
        2, dtype=torch.complex128 if dtype == torch.float64 else torch.complex64
    )
    c.rx(0, a).ry(1, b).rz(0, b).cx(0, 1).ry(0, 2 * a)
    x = torch.tensor([0.31, -0.47], dtype=dtype, requires_grad=True)
    op = 0.4 * fq.Z(0) + 0.7 * (fq.Z(0) @ fq.Z(1)) + 1.2 * fq.I()
    result = adjoint_gradient(c, x, op)
    assert result.parameter_names == c.parameter_names
    assert x.grad is None
    assert result.evidence["gradient_method"] == "statevector_adjoint"
    assert result.evidence["backward_status"] == "completed"
    assert result.evidence["peak_backward_scratch_bytes"] >= 0
    assert result.evidence["backward_rematerialized_gate_count"] == 0
    ref = c.bind_parameters(dict(zip(c.parameter_names, x, strict=True)))
    value = fq.run(ref, outputs=fq.expectation(op)).expectation().sum()
    torch.testing.assert_close(result.value, value)
    torch.testing.assert_close(result.gradient, torch.autograd.grad(value, x)[0])


def test_no_silent_fallback():
    c = fq.Circuit(2).ry(0, fq.Parameter("x"))
    x = torch.tensor([0.1])
    with pytest.raises(ValueError, match="ZZ"):
        adjoint_gradient(c, x, fq.X(0))
    with pytest.raises(ValueError, match="instruction 1"):
        adjoint_gradient(c.h(0), x, fq.Z(0))
