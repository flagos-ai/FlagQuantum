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


@pytest.mark.parametrize("method", ["auto", "adjoint", "autograd"])
def test_invalid_analytic_inputs(method):
    from flagquantum.errors import ValidationError

    c = fq.Circuit(1).ry(0, fq.Parameter("a"))
    for x in (torch.tensor([float("nan")]), torch.ones(2), torch.ones(1).double()):
        with pytest.raises(ValidationError):
            fq.gradient(c, x, fq.Z(0), method=method)
    for options in ({"step": 0.1}, {"directions": 2}, {"generator": torch.Generator()}):
        with pytest.raises(ValidationError):
            fq.gradient(c, torch.ones(1), fq.Z(0), method=method, **options)
    with pytest.raises(ValidationError):
        fq.gradient(c, torch.ones(1), method=method)


def test_shared_name_evidence_and_compatibility():
    from flagquantum.gradients import GradientResult

    a = fq.Parameter("a")
    c = fq.Circuit(1).ry(0, a).ry(0, a)
    x = torch.tensor([0.27], requires_grad=True)
    r = fq.gradient(c, x, fq.Z(0), method="adjoint")
    torch.testing.assert_close(r.gradient, -2 * (2 * x).sin())
    assert not r.gradient.requires_grad and r.exact and r.step is None
    r.evidence["checkpoint_policy"]["strategy"] = "edited"
    fresh = fq.gradient(c, x, fq.Z(0))
    assert fresh.evidence["checkpoint_policy"]["strategy"] == "reversible_adjoint"
    old = GradientResult(x, "autograd", True, None)
    result = fq.gradient(lambda v: v.sin().sum(), x)
    for item in (old, result):
        assert item.fallback_reason is None and item.evidence is None


def test_sweep_failure_is_not_retried(monkeypatch):
    from flagquantum.algorithms import adjoint

    def fail(*args):
        raise RuntimeError("sweep failed")

    monkeypatch.setattr(adjoint, "adjoint_gradient", fail)
    c = fq.Circuit(1).ry(0, fq.Parameter("a"))
    with pytest.raises(RuntimeError, match="sweep failed"):
        fq.gradient(c, torch.ones(1), fq.Z(0))
    assert (
        fq.gradient(c, torch.ones(1), fq.Z(0), method="autograd").method == "autograd"
    )
