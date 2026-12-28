"""Verify analytic gradient routing independently of callable losses."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "gate,observable,reason",
    [(False, fq.Z(0), None), (True, fq.Z(0), "instruction"), (False, fq.X(0), "ZZ")],
)
def test_analytic_route(gate, observable, reason):
    c = fq.Circuit(1).ry(0, fq.Parameter("a"))
    if gate:
        c.h(0)
    x = torch.tensor([0.27])
    r = fq.gradient(c, x, observable)
    ref = fq.gradient(c, x, observable, method="autograd")
    torch.testing.assert_close(r.gradient, ref.gradient)
    if reason:
        assert r.method == "autograd" and reason in r.fallback_reason
        with pytest.raises(CapabilityError, match=reason):
            fq.gradient(c, x, observable, method="adjoint")
    else:
        assert r.method == "adjoint" and r.fallback_reason is None
        assert r.evidence["backward_status"] == "completed"
        torch.testing.assert_close(r.gradient, -x.sin())


@pytest.mark.parametrize("key", ["shots", "noise_model"])
def test_no_sampling_or_noise_options(key):
    c = fq.Circuit(1).ry(0, fq.Parameter("a"))
    with pytest.raises(TypeError, match=key):
        fq.gradient(c, torch.tensor([0.2]), fq.Z(0), method="adjoint", **{key: 1})
