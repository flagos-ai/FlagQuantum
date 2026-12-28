"""Physical inputs, native operators and subsystem diagnostics."""

import pytest
import torch

import flagquantum as fq

pytestmark = pytest.mark.integration
d = fq.dynamics
s = fq.states


def test_spin_cavity():
    spin = fq.Register(1, name="spin")
    cavity = fq.Register(1, dim=16, name="cavity")
    a = fq.boson.annihilate(cavity)
    bath = d.DrudeLorentzBath(
        reorganization_energy=0.16, cutoff=0.8, temperature=0.6
    ).decompose("pade", order=4)
    model = d.OpenQuantumSystem(
        registers=[spin, cavity],
        hamiltonian=0.5 * fq.Z(spin)
        + 1.2 * a.dag() * a
        + 0.1 * (fq.Sp(spin) * a + fq.Sm(spin) * a.dag()),
        coupling=fq.X(spin),
        bath=bath,
    )
    result = fq.run(
        model,
        solver=d.DQME(max_tier=4),
        initial_state={cavity: s.coherent(alpha=1.5), spin: s.plus()},
        times=[0.0, 0.001, 0.002],
        outputs=fq.expectation(fq.boson.number(cavity), name="n"),
    )
    torch.testing.assert_close(result.expectation("n"), result.expectation(a.dag() * a))
    assert result.expectation("n")[0].item() == pytest.approx(2.25)
    assert result.expectation(fq.boson.position(cavity))[0].item() == pytest.approx(1.5)
    assert result.expectation(fq.boson.momentum(cavity))[0].abs() < 1e-12
    assert result.purity(spin)[0].item() == pytest.approx(1)
    assert result.vn_entropy(spin)[0] < 1e-10
    assert result.mutual_information(spin, cavity)[0].abs() < 1e-10


def run(regs, initial, h):
    model = d.OpenQuantumSystem(
        registers=regs,
        hamiltonian=h,
        coupling=fq.Sz(regs[0][0]),
        bath=d.BosonicBath([0.16 - 0.08j], [1.0]),
    )
    return fq.run(
        model, solver=d.DQME(max_tier=1), initial_state=initial, times=[0.0, 0.001]
    )


def test_fermion():
    r = fq.Register(2)
    c, b = map(fq.fermion.annihilate, (r[0], r[1]))
    hop = 1j * c.dag() * b
    result = run([r], {r: [1, s.vacuum()]}, hop + hop.dag())
    assert result.expectation(fq.fermion.number(r[0]))[0] == 1
    assert result.expectation(b * b.dag() + b.dag() * b)[0] == 1
    assert result.expectation(c * b.dag() + b.dag() * c).abs().max() < 1e-12
    for family in (fq.boson, fq.fermion):
        assert family.annihilate(0).dag() == family.create(0)


def test_bell_batch():
    r = fq.Register(2)
    bell = torch.tensor([1, 0, 0, 1], dtype=torch.complex128) / 2**0.5
    result = run([r], torch.stack([bell, bell]), fq.Z(r[0]))
    assert result.purity().shape == (2, 2)
    for actual, expected in [
        (result.purity(), 1.0),
        (result.purity(r[0]), 0.5),
        (result.vn_entropy(r[0], log_base=2), 1.0),
        (result.mutual_information(r[0], r[1], log_base=2), 2.0),
    ]:
        torch.testing.assert_close(actual[0], actual[0].new_full((2,), expected))
    with pytest.raises(ValueError, match="disjoint"):
        result.mutual_information(r, r[0])


def test_local_inputs():
    a, b = fq.Register(1), fq.Register(1, dim=3)
    psi = torch.tensor([1.0, -1.0]) / 2**0.5
    thermal = s.thermal(nbar=1).to_tensor(3)
    result = run([a, b], {a: psi, b: thermal}, fq.Sz(b))
    torch.testing.assert_close(result.reduced_density_matrix(b)[0], thermal)
    assert result.expectation(fq.X(a))[0].item() == pytest.approx(-1)
    assert result.expectation(fq.Sz(b))[0].item() == pytest.approx(3 / 7)
    result = run([b, a], {b: s.spin(m=-1), a: s.maximally_mixed()}, fq.Sz(b))
    assert result.purity()[0] == 0.5
    op = fq.boson.annihilate(b)
    assert result.expectation(op * op.dag())[0] == 0
    assert result.expectation(fq.Sm(b) * fq.Sp(b))[0].item() == pytest.approx(2)
    with pytest.raises(ValueError, match="disjoint"):
        op @ op.dag()
    with pytest.raises(ValueError, match="dim=2"):
        result.expectation(fq.fermion.number(b))


def test_state_gradients():
    a = fq.Register(1, dim=3)
    for state in (s.coherent, s.thermal):
        x = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
        n = run([a], {a: state(x)}, fq.boson.number(a)).expectation(fq.boson.number(a))
        assert torch.autograd.grad(n[0], x)[0] > 0
    torch.testing.assert_close(s.basis(2).to_tensor(3), s.fock(2).to_tensor(3))
    torch.testing.assert_close(
        s.minus().to_tensor(2), torch.tensor([1, -1], dtype=torch.complex128) / 2**0.5
    )
    assert s.coherent(100j).to_tensor(16).norm().item() == pytest.approx(1)


@pytest.mark.parametrize(
    "state", [s.spin(0.5), s.fock(3), s.plus(), s.thermal(-1), s.coherent(float("nan"))]
)
def test_invalid(state):
    with pytest.raises(ValueError):
        state.to_tensor(3)


def test_order_and_validation():
    r = fq.Register(1)
    with pytest.raises(ValueError, match="disjoint"):
        run([r], {r: 0}, fq.Sx(0) @ fq.Sx(r))
    with pytest.raises(ValueError, match="Hermitian"):
        run([r], {r: 0}, fq.Sp(r))
    with pytest.raises(ValueError, match="norm"):
        run([r], {r: torch.ones(2)}, fq.Z(r))
    result = run([r], {r: 0}, fq.Z(r))
    assert result.expectation(-1j * fq.X(r) * fq.Y(r))[0] == 1
    assert result.expectation(1j * fq.Y(r) * fq.X(r))[0] == 1
