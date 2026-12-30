"""Reference checks for exact noise on heterogeneous product spaces."""

import math

import pytest
import torch

import flagquantum as fq
from flagquantum.core.noise import NoiseModel, ReadoutError
from flagquantum.core.operators.channels import KrausChannel, bit_flip_channel
from flagquantum.errors import CapabilityError, ExecutionError

pytestmark = pytest.mark.integration
DT = torch.complex128


def damping(gamma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    eye = torch.eye(3, dtype=DT, device=gamma.device)
    return (
        eye + ((1 - gamma).sqrt() - 1) * eye[2].diag(),
        gamma.sqrt() * eye[0, :, None] * eye[2, None, :],
    )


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
def test_density_unitary_against_pure(device: str) -> None:
    x = torch.tensor(
        [0.21, 0.76], device=device, dtype=torch.float64, requires_grad=True
    )
    c = fq.Circuit(dimensions=(3, 2, 3), bsz=2, device=device)
    c.fourier(0).ry(1, x).clock(0).phase(0, x).givens(2, theta=x, levels=(0, 2))
    c.sum_gate(0, 2).cphase(0, 1, x).swap(0, 2).rz(0, x, levels=(0, 2))
    c.rxy(2, levels=(0, 1), theta=x, phi=0.3).controlled_unitary(
        0, 1, matrix=torch.eye(2).flip(0)
    )
    out = [
        fq.density_matrix(),
        fq.density_matrix((2, 1)),
        fq.vn_entropy((1, 0)),
        fq.probabilities((2, 0)),
        fq.expectation(fq.Sy(0) @ fq.X(1) + fq.Sz(2)),
        fq.expectation(torch.eye(18)),
    ]
    ref = c.run(outputs=out)
    noisy = c.run(options=fq.ExecutionOptions(method="density_matrix"), outputs=out)
    for i in range(len(out)):
        torch.testing.assert_close(noisy.measurement(i).value, ref.measurement(i).value)
    torch.testing.assert_close(
        torch.autograd.grad(noisy.value.sum(), x)[0],
        torch.autograd.grad(ref.value.sum(), x)[0],
    )
    assert noisy.state is None
    with pytest.raises(ExecutionError):
        noisy.statevector()


def test_damping_gradient_and_frozen_plan() -> None:
    r = fq.Register(2, dim=3)
    g = torch.tensor([0.15, 0.7], dtype=torch.float64, requires_grad=True)
    c = (
        fq.Circuit(r, bsz=2)
        .fourier(r[0])
        .sum_gate(*r)
        .amplitude_damping(r[0], g, levels=(2, 0))
    )
    out = [
        fq.expectation(fq.Sz(r[0])),
        fq.density_matrix(),
        fq.vn_entropy(r[1], log_base=3),
    ]
    result = c.run(outputs=out)
    torch.testing.assert_close(result.value, 2 * g / 3)
    torch.testing.assert_close(result.vn_entropy, torch.ones_like(g))
    result.value.sum().backward()
    torch.testing.assert_close(g.grad, torch.full_like(g, 2 / 3))
    assert torch.linalg.eigvalsh(result.density_matrix).min() > -1e-10
    plan = c.plan(outputs=out)
    assert plan.state_mode == "density_matrix" and plan.state_bytes == 2 * 81 * 16
    assert plan.summary()["depth"] == 3
    restored = fq.Circuit.from_ir(fq.CircuitIR.from_json(c.to_ir().to_json()))
    torch.testing.assert_close(restored.density_matrix(), result.density_matrix)
    with torch.no_grad():
        g.fill_(0.5)
    replay = fq.run(fq.ExecutionPlan.from_json(plan.to_json()))
    torch.testing.assert_close(replay.value, result.value.detach())
    assert not replay.value.requires_grad
    with pytest.raises(CapabilityError):
        c.state()
    with pytest.raises(CapabilityError):
        c.plan(options=fq.ExecutionOptions(method="statevector"))


def test_generic_kraus_and_noise_model() -> None:
    g = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)
    ops = damping(g)
    c = fq.Circuit(dimensions=(2, 3)).h(0).fourier(1)
    channel = KrausChannel("relax", ops, dimensions=(3,))
    model = NoiseModel().add("fourier", channel, qubits=1)
    expected = c.copy().amplitude_damping(1, g, levels=(2, 0)).density_matrix()
    explicit = c.copy().kraus(1, operators=ops)
    for rho in (
        explicit.density_matrix(),
        c.noisy_density_matrix(model),
        c.noisy_density_matrix(NoiseModel.from_dict(model.to_dict())),
        fq.run(c.plan(noise_model=model)).density_matrix,
    ):
        torch.testing.assert_close(rho, expected)
    loss = explicit.run(outputs=fq.expectation(fq.Sz(1))).value.sum()
    assert torch.autograd.grad(loss, g)[0].item() == pytest.approx(2 / 3)
    assert c.run().statevector().shape == (1, 6)
    m = NoiseModel().add("h", bit_flip_channel(1.0))
    torch.testing.assert_close(c.noisy_density_matrix(m), c.density_matrix())


def test_correlated_kraus_reverse_operand_order() -> None:
    x = torch.eye(6, dtype=DT).roll(1, 0)
    c = fq.Circuit(dimensions=(2, 3)).x(0).shift(1)
    before = c.density_matrix()
    shifted = c.copy().unitary(1, 0, matrix=x).density_matrix()
    c.kraus(
        1, 0, operators=(torch.eye(6, dtype=DT) * math.sqrt(0.3), x * math.sqrt(0.7))
    )
    torch.testing.assert_close(c.density_matrix(), 0.3 * before + 0.7 * shifted)
    torch.testing.assert_close(fq.run(c.plan()).density_matrix, c.density_matrix())


def test_dephasing_entropy_and_sampling() -> None:
    c = fq.Circuit(dimensions=(3, 3)).fourier(0).sum_gate(0, 1).dephasing(0, 1.0)
    opts = fq.ExecutionOptions(seed=2, shots=100)
    out = [
        fq.samples(),
        fq.counts(),
        fq.vn_entropy((0, 1), log_base=3),
        fq.probabilities(),
    ]
    result = c.run(outputs=out, options=opts)
    assert result.vn_entropy.item() == pytest.approx(1)
    assert set(result.counts[0]) == {0, 4, 8}
    replay = fq.run(c.plan(outputs=out, options=opts))
    torch.testing.assert_close(replay.samples, result.samples)
    torch.testing.assert_close(c.probabilities(), result.probabilities)
    rho = c.density_matrix()
    torch.testing.assert_close(rho, torch.diag_embed(result.probabilities).to(DT))
    assert c.sample(4).shape == (1, 4, 2)
    assert sum(c.counts(11, format="int")[0].values()) == 11


def test_depolarization_and_mixed_input() -> None:
    c = fq.Circuit(dimensions=(3,)).depolarizing(0, 8 / 9)
    torch.testing.assert_close(c.density_matrix()[0], torch.eye(3, dtype=DT) / 3)
    rho = torch.diag(torch.tensor([0.2, 0.3, 0.5], dtype=DT))
    c = fq.Circuit(dimensions=(3,), inputs=rho, bsz=2).shift(0)
    assert c.plan().state_mode == "density_matrix"
    torch.testing.assert_close(
        c.probabilities(), torch.tensor([[0.5, 0.2, 0.3]] * 2, dtype=torch.float64)
    )
    torch.testing.assert_close(fq.run(c.plan()).density_matrix, c.density_matrix())
    batched = torch.stack((rho, rho.flip((0, 1))))
    result = fq.run(fq.Circuit(dimensions=(3,), bsz=2), initial_state=batched)
    torch.testing.assert_close(result.density_matrix, batched)
    d = (
        fq.Circuit(dimensions=(2, 3))
        .bit_flip(0, 1.0)
        .phase_flip(0, 0.5)
        .depolarizing(0, 0.75)
    )
    torch.testing.assert_close(
        d.run(outputs=fq.density_matrix(0)).density_matrix[0],
        torch.eye(2, dtype=DT) / 2,
    )


def test_density_refusals() -> None:
    c = fq.Circuit(dimensions=(3,))
    for x in (
        torch.eye(3),
        torch.eye(3).roll(1, 0),
        torch.diag(torch.tensor([-0.1, 0.1, 1.0])),
    ):
        with pytest.raises(ValueError):
            fq.run(c, initial_state=x)
    for ops in ((), (torch.eye(2),), (torch.eye(3) * 0.8,)):
        with pytest.raises(ValueError):
            c.kraus(0, operators=ops)
    with pytest.raises(ValueError):
        c.amplitude_damping(0, 0.3, levels=(0, 3))
    with pytest.raises(ValueError):
        c.dephasing(0, 1.1)
    with pytest.raises(ValueError):
        c.bit_flip(0, 0.2)
    with pytest.raises(CapabilityError):
        c.run(
            noise_model=NoiseModel().add_readout(
                0, ReadoutError(((1.0, 0.0), (0.0, 1.0)))
            )
        )
    with pytest.raises(CapabilityError):
        fq.Circuit(dimensions=(3,) * 10).dephasing(0, 0.3).run(
            options=fq.ExecutionOptions(memory_limit_bytes=1 << 20)
        )


def test_training_and_mutation_validation() -> None:
    atoms = fq.Register(1, dim=3)

    def build(w: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(atoms)
            .givens(0, theta=w[0], levels=(0, 2))
            .amplitude_damping(0, 0.2, levels=(2, 0))
        )

    m = fq.Module(
        build,
        1,
        init=torch.tensor([0.3]),
        dtype=torch.float64,
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(method="density_matrix"),
            observable="hamiltonian",
        ),
        hamiltonian=fq.Sz(atoms[0]),
    )
    losses = fq.train(
        m,
        optimizer=torch.optim.SGD(m.parameters(), lr=0.12),
        steps=4,
        objective=lambda y: y.mean(),
    ).losses
    assert losses[-1] < losses[0]
    op = torch.eye(3)
    c = fq.Circuit(atoms).kraus(0, operators=[op])
    assert c.to_ir().state_bytes == c.plan().state_bytes == 144
    op.zero_()
    with pytest.raises(ValueError):
        c.run()
    with pytest.raises(ValueError):
        fq.Circuit(atoms).shift(0).plan(
            noise_model=NoiseModel().add("fourier", bit_flip_channel(0.3))
        )


def test_replay_refuses_initial_state_override() -> None:
    plan = fq.Circuit(dimensions=(3,)).dephasing(0, 0.2).plan()
    with pytest.raises(CapabilityError, match="initial state"):
        fq.run(plan, initial_state=torch.eye(3) / 3)
