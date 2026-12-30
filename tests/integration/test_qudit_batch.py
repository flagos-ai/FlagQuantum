"""Product-space batches, numerical replay and module training."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError

pytestmark = pytest.mark.integration


def _program(x: torch.Tensor, dtype: torch.dtype) -> fq.Circuit:
    c = fq.Circuit(dimensions=(3, 2, 3), bsz=x.numel(), dtype=dtype, device=x.device)
    c.ry(1, x).givens(0, theta=x, levels=(0, 2)).fourier(2)
    c.rxy(2, theta=0.7, phi=x, levels=(1, 2)).phase(0, x, level=2)
    c.clock(0).shift(2).sum_gate(2, 0).rz(2, x, levels=(0, 2))
    c.cphase(2, 1, x).swap(0, 2).controlled_unitary(
        0, 1, matrix=torch.eye(2).flip(0), control_level=2
    )
    return c.unitary(2, matrix=torch.eye(3).roll(1, 0))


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
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_batch_matches_independent_states(device: str, dtype: torch.dtype) -> None:
    x = torch.tensor(
        [0.2, 0.4, 0.6], dtype=torch.float64, device=device, requires_grad=True
    )
    c = _program(x, dtype)
    obs = fq.Sx(0) * fq.Sy(2) + fq.Z(1) + fq.Observable.number(2)
    requests = [
        fq.expectation(obs),
        fq.expectation(fq.Sz(2)),
        fq.density_matrix((2, 1)),
        fq.probabilities((1, 0)),
        fq.vn_entropy(0),
    ]
    result = c.run(outputs=requests)
    assert result.value.shape == (3, 2)
    assert result.statevector().device.type == device
    assert result.statevector().shape == (3, 18)
    assert c.state_space.basis_index((2, 1, 2)) == 17
    assert fq.Circuit(3).state_space.is_qubit_space
    single = [_program(v.cpu(), dtype).run(outputs=requests) for v in x]
    for i in range(len(requests)):
        expected = torch.cat([r.measurement(i).value for r in single])
        torch.testing.assert_close(
            result.measurement(i).value.cpu(), expected, atol=2e-5, rtol=2e-5
        )
    reference = torch.cat([r.statevector() for r in single])
    torch.testing.assert_close(result.statevector().cpu(), reference)
    grad = torch.autograd.grad(result.value.sum(), x)[0]
    independent = torch.autograd.grad(sum(r.value.sum() for r in single), x)[0]
    torch.testing.assert_close(grad, independent, atol=2e-5, rtol=2e-5)
    saved = c.plan(outputs=requests).to_json()
    replay = fq.run(fq.ExecutionPlan.from_json(saved))
    torch.testing.assert_close(replay.value, result.value)
    assert not replay.value.requires_grad


def test_batch_inputs_samples_and_ir() -> None:
    r = fq.Register(1, dim=3)
    initial = torch.eye(3, dtype=torch.complex128, requires_grad=True)
    c = fq.Circuit(r, inputs=initial, bsz=3).shift(0)
    ir = c.to_ir()
    assert ir.shape == (3, 3) and ir.state_bytes == 144
    clone = fq.Circuit.from_ir(fq.CircuitIR.from_json(ir.to_json()))
    for program in (c, c.copy(), clone):
        assert program.bsz == 3
        torch.testing.assert_close(program.state(), initial.roll(1, 1))
        assert program.sample(4).shape == (3, 4, 1)
        assert program.counts(7, format="int") == [{1: 7}, {2: 7}, {0: 7}]
    opts = fq.ExecutionOptions(shots=13, seed=61, batch_size=3)
    requests = [fq.samples(r), fq.counts(r), fq.expectation(fq.Sz(r[0]))]
    direct = c.run(outputs=requests, options=opts)
    assert direct.counts == [{1: 13}, {2: 13}, {0: 13}]
    replay = fq.run(c.plan(outputs=requests, options=opts))
    assert torch.equal(replay.samples, direct.samples)
    direct.value.sum().backward()
    assert initial.grad.abs().sum() > 0
    fresh = fq.Circuit(r, bsz=3)
    torch.testing.assert_close(
        fq.run(fresh, initial_state=initial[0]).statevector(), initial[0].expand(3, -1)
    )
    assert fresh.state()[2, 0] == 1
    with pytest.raises(ValidationError):
        fq.run(c, initial_state=initial)


def test_batch_training() -> None:
    atoms = fq.Register(2, dim=3)

    def build(parameters: torch.Tensor, inputs: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(atoms, bsz=inputs.numel())
            .givens(atoms[0], theta=inputs + parameters[0], levels=(0, 2))
            .sum_gate(*atoms)
        )

    module = fq.Module(
        build,
        1,
        dtype=torch.float64,
        policy=fq.RuntimePolicy(observable="hamiltonian"),
        hamiltonian=fq.Sz(atoms[1]),
    )
    x = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64)
    torch.testing.assert_close(module(x), torch.cos(2 * x))
    torch.testing.assert_close(module.execute(x).value, module(x))
    result = fq.train(
        module,
        optimizer=torch.optim.SGD(module.parameters(), lr=0.1),
        inputs=x,
        objective=lambda y: y.mean(),
        steps=5,
    )
    assert result.losses[-1] < result.losses[0]


def test_batch_refusals_and_memory() -> None:
    c = fq.Circuit(dimensions=(3, 2), bsz=4)
    with pytest.raises(ValueError):
        c.givens(0, theta=torch.ones(3), levels=(0, 2))
    with pytest.raises(ValueError):
        c.rxy(0, theta=torch.tensor([0.0, 1.0, 2.0, float("inf")]), levels=(0, 1))
    with pytest.raises(ValueError):
        fq.run(c, initial_state=torch.zeros(4, 6))
    with pytest.raises(ValueError):
        fq.run(c, initial_state=torch.ones(3, 6))
    with pytest.raises(CapabilityError):
        c.plan(options=fq.ExecutionOptions(batch_size=1))
    with pytest.raises(CapabilityError):
        c.run(options=fq.ExecutionOptions(memory_limit_bytes=383))
    if not torch.cuda.is_available():
        with pytest.raises(CapabilityError, match="CUDA"):
            fq.Circuit(dimensions=(3,), device="cuda")


def test_batch_analytic_gradient() -> None:
    theta = torch.linspace(0.01, 1, 128, dtype=torch.float64, requires_grad=True)
    c = fq.Circuit(dimensions=(3,), bsz=128).givens(0, levels=(0, 2), theta=theta)
    y = c.run(outputs=fq.expectation(fq.Sz(0))).value
    torch.testing.assert_close(y, torch.cos(2 * theta))
    y.mean().backward()
    torch.testing.assert_close(theta.grad, -2 * torch.sin(2 * theta) / 128)
