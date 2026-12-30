"""Dense references and non-materializing mixed network regressions."""

from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ExecutionError
from flagquantum.simulation.qudit import QuditCircuit

pytestmark = pytest.mark.integration
METHODS = ("mps", "tensor_network")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_ordered_batch_and_gradients(method: str, device: str) -> None:
    r, q = fq.Register(2, dim=3), fq.Register(1)
    x = torch.tensor(
        [0.23, 0.62], dtype=torch.float64, device=device, requires_grad=True
    )
    c = fq.Circuit(q, r, bsz=2, device=device)
    c.ry(0, x).givens(1, levels=(0, 2), theta=x).fourier(2).sum_gate(2, 1)
    c.rxy(1, levels=(1, 2), theta=0.2, phi=x).cphase(2, 0, x).swap(1, 2)
    c.controlled_unitary(2, 0, control_level=2, matrix=torch.eye(2).flip(0))
    c.unitary(1, 0, matrix=torch.eye(6).roll(1, 0)).clock(1).shift(2)
    h = fq.Sx(2) * fq.Sy(1) + fq.Z(0) + fq.Observable.number(2)
    out = [
        fq.expectation(h),
        fq.expectation(fq.Sz(1)),
        fq.probabilities((2, 0)),
        fq.density_matrix((0, 2)),
        fq.vn_entropy(r),
    ]
    ref = c.run(outputs=out)
    opts = fq.ExecutionOptions(method=method)
    y = c.run(options=opts, outputs=out)
    assert y.state is None and not y.runtime["dense_state_materialized"]
    for i in range(len(out)):
        torch.testing.assert_close(y.measurement(i).value, ref.measurement(i).value)
    torch.testing.assert_close(
        torch.autograd.grad(y.value.sum(), x, retain_graph=True)[0],
        torch.autograd.grad(ref.value.sum(), x)[0],
    )
    torch.testing.assert_close(c.run(options=opts).statevector(), ref.statevector())
    p = c.plan(options=opts, outputs=out)
    assert p.state_mode == method
    if method == "mps":
        assert p.summary()["routing_swaps"] > 0
    replay = fq.run(fq.ExecutionPlan.from_json(p.to_json()))
    torch.testing.assert_close(replay.value, y.value)
    assert not replay.value.requires_grad


@pytest.mark.parametrize("method", METHODS)
def test_large_chain_no_dense_allocation(method: str) -> None:
    atoms = fq.Register(64, dim=3)
    c = fq.Circuit(atoms).fourier(0)
    for i in range(63):
        c.sum_gate(i, i + 1)
    requests = [
        fq.expectation(fq.Sz(0) * fq.Sz(63)),
        fq.vn_entropy(32, log_base=3),
        fq.probabilities((63, 0)),
    ]
    opts = fq.ExecutionOptions(method=method, memory_limit_bytes=16 << 20)
    with patch.object(
        QuditCircuit, "execute", side_effect=AssertionError("dense fallback")
    ):
        plan = c.plan(outputs=requests, options=opts)
        y = fq.run(plan)
    assert y.value.item() == pytest.approx(2 / 3)
    assert y.vn_entropy.item() == pytest.approx(1.0)
    assert y.probabilities[0].tolist() == pytest.approx(
        [1 / 3, 0, 0, 0, 1 / 3, 0, 0, 0, 1 / 3]
    )
    assert plan.summary()["estimated_bytes"] <= 16 << 20
    with pytest.raises(ExecutionError):
        y.statevector()
    with pytest.raises(CapabilityError):
        c.plan(options=opts)
    with pytest.raises(CapabilityError):
        c.plan(
            options=fq.ExecutionOptions(method=method, memory_limit_bytes=64),
            outputs=requests,
        )
    if method == "mps":
        assert y.runtime["max_bond"] == 3
        counts = c.run(
            options=fq.ExecutionOptions(method=method, shots=96, seed=9),
            outputs=fq.counts(),
        ).counts[0]
        assert set(counts) == {0, (3**64 - 1) // 2, 3**64 - 1}


@pytest.mark.parametrize("method", METHODS)
def test_conditional_samples_and_mixed_radix_counts(method: str) -> None:
    c = fq.Circuit(dimensions=(3, 2, 3), bsz=2).fourier(0).sum_gate(0, 2).x(1)
    outputs = [fq.samples(), fq.counts((2, 1))]
    opts = fq.ExecutionOptions(method=method, shots=60, seed=86)
    result = c.run(options=opts, outputs=outputs)
    assert torch.equal(
        result.samples, fq.run(c.plan(options=opts, outputs=outputs)).samples
    )
    assert (result.samples[:, :, 0] == result.samples[:, :, 2]).all()
    for row, counts in zip(result.samples, result.counts, strict=True):
        assert counts == {2 * i + 1: int((row[:, 2] == i).sum()) for i in range(3)}


@pytest.mark.parametrize("method", METHODS)
def test_initial_state_and_dense_observable(method: str) -> None:
    x = torch.arange(1, 13, dtype=torch.float64).reshape(2, 6)
    psi = (x / x.norm(dim=1, keepdim=True)).to(torch.complex128).requires_grad_()
    c = fq.Circuit(dimensions=(3, 2), bsz=2, inputs=psi).phase(0, 0.37).h(1)
    opts = fq.ExecutionOptions(method=method, target="state")
    a = torch.eye(6, dtype=torch.complex128).roll(1, 0) * 1j
    out = fq.expectation(a + a.mH)
    ref = c.run(outputs=out)
    y = c.run(options=opts, outputs=out)
    torch.testing.assert_close(y.statevector(), ref.statevector())
    torch.testing.assert_close(y.value, ref.value)
    torch.testing.assert_close(
        torch.autograd.grad(y.value.sum(), psi)[0],
        torch.autograd.grad(ref.value.sum(), psi)[0],
    )


def test_noisy_network_against_density_matrix() -> None:
    g = torch.tensor([0.15, 0.64], dtype=torch.float64, requires_grad=True)
    c = fq.Circuit(dimensions=(3, 3), bsz=2).fourier(0).sum_gate(0, 1)
    c.amplitude_damping(1, g, levels=(2, 1)).depolarizing(0, 0.13).phase(
        1, 0.2
    ).dephasing(1, 0.1)
    c.kraus(1, operators=[torch.eye(3).roll(1, 0)])
    out = [
        fq.expectation(fq.Sz(1)),
        fq.density_matrix(),
        fq.vn_entropy(0),
        fq.probabilities((1, 0)),
    ]
    ref = c.run(outputs=out)
    opts = fq.ExecutionOptions(method="tensor_network")
    with patch(
        "flagquantum.simulation.qudit_density.evolve",
        side_effect=AssertionError("density fallback"),
    ):
        y = c.run(options=opts, outputs=out)
        replay = fq.run(c.plan(options=opts))
    torch.testing.assert_close(replay.density_matrix, ref.density_matrix)
    for i in range(len(out)):
        torch.testing.assert_close(y.measurement(i).value, ref.measurement(i).value)
    torch.testing.assert_close(
        torch.autograd.grad(y.value.sum(), g)[0],
        torch.autograd.grad(ref.value.sum(), g)[0],
    )
    with pytest.raises(CapabilityError, match="pure"):
        c.plan(options=fq.ExecutionOptions(method="mps"), outputs=out)


@pytest.mark.parametrize("method", METHODS)
def test_network_training(method: str) -> None:
    atoms = fq.Register(2, dim=3)

    def build(w: torch.Tensor) -> fq.Circuit:
        return fq.Circuit(atoms).givens(0, theta=w[0], levels=(0, 2)).sum_gate(*atoms)

    policy = fq.RuntimePolicy(
        options=fq.ExecutionOptions(method=method), observable="hamiltonian"
    )
    m = fq.Module(
        build,
        1,
        init=torch.tensor([0.25]),
        dtype=torch.float64,
        policy=policy,
        hamiltonian=fq.Sz(atoms[1]),
    )
    losses = fq.train(
        m,
        optimizer=torch.optim.SGD(m.parameters(), lr=0.1),
        objective=lambda y: y.mean(),
        steps=4,
    ).losses
    assert losses[-1] < losses[0]
