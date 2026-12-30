"""Mixed-circuit selection and numerical truncation checks."""

import math

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.experimental.simulation import QuditOptions

pytestmark = pytest.mark.integration


def adaptive(**kwargs):
    return QuditOptions(method="mps", allow_approximate=True, **kwargs)


def pair(x=0.1):
    return (
        fq.Circuit(dimensions=(3, 3)).givens(0, levels=(0, 2), theta=x).sum_gate(0, 1)
    )


def test_auto_exact_and_replay():
    c = pair()
    opts = QuditOptions(allow_approximate=True, max_bond=1)
    plan = c.plan(options=opts)
    result = fq.run(plan)
    assert result.runtime["method"] == "statevector"
    assert result.runtime["exact_estimates"] == plan.summary()["exact_estimates"]
    torch.testing.assert_close(result.state, c.run().state)
    assert QuditOptions.from_dict(opts.to_dict()) == opts


def test_schmidt_bound_and_replay():
    opts = adaptive(max_bond=1, max_trace_distance=0.11)
    c = pair()
    plan = c.plan(options=opts)
    assert plan.summary()["bond_limit"] == 1
    for result in (c.run(options=opts), fq.run(plan)):
        assert result.runtime["truncated"]
        assert result.accuracy.value == pytest.approx(math.sin(0.1))
        assert result.accuracy.passed
        assert result.state.norm().item() == pytest.approx(1.0)
    with pytest.raises(CapabilityError, match="trace distance"):
        c.run(options=adaptive(max_bond=1, max_trace_distance=0.01))
    recovered = c.run(options=adaptive(max_trace_distance=0.01))
    assert recovered.runtime["max_bond"] == 2
    torch.testing.assert_close(recovered.state, c.run().state)


def test_routed_batch():
    angles = torch.tensor([0.04, 0.09], dtype=torch.float64)
    c = fq.Circuit(dimensions=(3, 2, 3, 3), bsz=2)
    c.givens(0, levels=(0, 2), theta=angles).sum_gate(0, 3)
    c.givens(2, levels=(0, 1), theta=angles).sum_gate(2, 0)
    ref = c.run().state
    result = c.run(options=adaptive(max_bond=1))
    assert result.runtime["routing_swaps"] > 0
    assert result.runtime["truncation_count"] == 2
    bounds = torch.tensor(result.runtime["trace_distance_bounds"], dtype=torch.float64)
    torch.testing.assert_close(bounds, 2 * angles.sin())
    overlap = (ref.conj() * result.state).sum(1).abs()
    assert ((1 - overlap.square()).sqrt() <= bounds + 1e-10).all()


def test_memory_fallback():
    c = fq.Circuit(dimensions=(3,) * 8)
    for _ in range(3):
        for i in range(7):
            c.sum_gate(i, i + 1)
    out = fq.expectation(fq.Sz(0))
    with pytest.raises(CapabilityError):
        c.plan(
            options=fq.ExecutionOptions(method="auto", memory_limit_bytes=50000),
            outputs=out,
        )
    opts = QuditOptions(memory_limit_bytes=50000, allow_approximate=True)
    plan = c.plan(options=opts, outputs=out)
    result = fq.run(plan)
    assert result.runtime["selection"] == "adaptive_mps"
    assert result.runtime["estimated_bytes"] <= 50000
    assert result.runtime["max_bond"] == 1
    assert result.accuracy.value == 0
    assert result.state is None
    with pytest.raises(CapabilityError):
        c.plan(
            options=QuditOptions(memory_limit_bytes=1, allow_approximate=True),
            outputs=out,
        )


def test_local_exact():
    c = fq.Circuit(dimensions=(3,) * 48).fourier(0)
    for i in range(47):
        c.sum_gate(i, i + 1)
    opts = fq.ExecutionOptions(method="auto", memory_limit_bytes=16 << 20)
    out = fq.expectation(fq.Sz(0) * fq.Sz(47))
    result = c.run(options=opts, outputs=out)
    assert result.runtime["method"] == "mps"
    assert result.state is None
    assert result.value.item() == pytest.approx(2 / 3)
    noisy = c.dephasing(0, 0.2).run(options=opts, outputs=out)
    assert noisy.runtime["method"] == "tensor_network"
    assert noisy.value.item() == pytest.approx(2 / 3)


def test_fail_closed():
    for kwargs in (
        {"max_bond": 0},
        {"max_trace_distance": float("nan")},
        {"max_trace_distance": 1.01},
    ):
        with pytest.raises(ValidationError):
            adaptive(**kwargs)
    with pytest.raises(ValidationError):
        QuditOptions(max_bond=2)
    with pytest.raises(CapabilityError):
        fq.Circuit(2).run(options=adaptive(max_bond=1))
    with pytest.raises(CapabilityError, match="gradients"):
        pair(torch.tensor(0.1, requires_grad=True)).run(options=adaptive(max_bond=1))


def test_initial_state_and_canonical_environments():
    # Nontrivial exterior bonds on both sides of an interior gate.
    rng = torch.Generator().manual_seed(37)
    x = torch.randn(1, 36, dtype=torch.complex128, generator=rng)
    x[0, 0] += 15
    c = fq.Circuit(dimensions=(2, 3, 3, 2), inputs=x / x.norm())
    c.sum_gate(1, 2).h(3).cphase(3, 0, 0.3).sum_gate(2, 1)
    ref = c.run().state
    for cap in (2, 6):
        result = c.run(options=adaptive(max_bond=cap))
        distance = (
            (1 - (ref.conj() * result.state).sum().abs().square()).clamp_min(0).sqrt()
        )
        assert distance <= result.accuracy.value + 1e-7
        assert result.state.norm().item() == pytest.approx(1.0)
        if cap == 6:
            torch.testing.assert_close(result.state, ref)
        else:
            assert 0 < result.accuracy.value < 1


def test_adaptive_seeded_plan():
    opts = adaptive(max_trace_distance=0.21, shots=32, seed=73)
    c = pair()
    plan = fq.ExecutionPlan.from_json(c.plan(options=opts).to_json())
    direct = c.run(options=opts)
    assert direct.runtime["max_bond"] == 1
    assert torch.equal(fq.run(plan).samples, direct.samples)
