"""Spin, phase, gradient and ordered measurement contracts for mixed circuits."""

import cmath
import math
from collections import Counter

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError

pytestmark = pytest.mark.integration


def test_spin_hamiltonian() -> None:
    atoms = fq.Register(2, dim=3)
    a, b = atoms
    circuit = fq.Circuit(atoms).fourier(a).sum_gate(a, b).phase(a, math.pi, level=1)
    circuit.unitary(b, matrix=torch.eye(3).flip(0))
    h = sum(op(a) * op(b) for op in (fq.Sx, fq.Sy, fq.Sz))
    requests = [
        fq.expectation(h, name="energy"),
        fq.density_matrix(a),
        fq.vn_entropy(b, log_base=3),
    ]
    for result in (
        circuit.run(outputs=requests),
        fq.run(fq.ExecutionPlan.from_json(circuit.plan(outputs=requests).to_json())),
    ):
        assert result.value.item() == pytest.approx(-2)
        assert result.measurement("energy").value.item() == pytest.approx(-2)
        torch.testing.assert_close(
            result.density_matrix, torch.eye(3, dtype=torch.complex128)[None] / 3
        )
        assert result.vn_entropy.item() == pytest.approx(1)


def test_ordered_outputs() -> None:
    q, r = fq.Register(1), fq.Register(2, dim=3)
    c = fq.Circuit(q, r).x(q[0]).fourier(r[0]).sum_gate(*r)
    axes = (r[1], q[0])
    opts = fq.ExecutionOptions(shots=120, seed=17)
    out = [
        fq.samples(axes),
        fq.counts(axes),
        fq.probabilities(r),
        fq.density_matrix(axes),
        fq.vn_entropy(axes),
    ]
    direct = c.run(options=opts, outputs=out)
    replay = fq.run(fq.plan(c, options=opts, outputs=out))
    torch.testing.assert_close(direct.samples, replay.samples)
    digits = direct.samples[0]
    assert (
        direct.counts
        == replay.counts
        == [dict(Counter((digits[:, 0] * 2 + digits[:, 1]).tolist()))]
    )
    assert set(direct.counts[0]) == {1, 3, 5}
    assert direct.vn_entropy.item() == pytest.approx(math.log(3))
    torch.testing.assert_close(
        direct.probabilities.reshape(3, 3), torch.eye(3, dtype=torch.float64) / 3
    )
    assert direct.density_matrix[0].diag().real.tolist() == pytest.approx(
        [0, 1 / 3] * 3
    )


def test_live_gradients_and_frozen_plan() -> None:
    atoms = fq.Register(2, dim=3)
    theta = torch.tensor(0.23, dtype=torch.float64, requires_grad=True)
    weight = torch.tensor(0.46, dtype=torch.float64, requires_grad=True)
    c = fq.Circuit(atoms).givens(0, levels=(0, 2), theta=theta).sum_gate(0, 1)
    energy = weight * sum(fq.Sz(i) for i in atoms)
    out = [fq.expectation(energy), fq.vn_entropy(atoms[0])]
    plan = fq.plan(c, outputs=out)
    result = c.run(options=fq.ExecutionOptions(require_gradients=True), outputs=out)
    grad = torch.autograd.grad(result.vn_entropy.sum(), theta, retain_graph=True)[0]
    assert grad.item() == pytest.approx(
        math.sin(0.46) * math.log(1 / math.tan(0.23) ** 2)
    )
    result.value.sum().backward()
    assert theta.grad.item() == pytest.approx(-4 * 0.46 * math.sin(0.46))
    assert weight.grad.item() == pytest.approx(2 * math.cos(0.46))
    with torch.no_grad():
        weight.zero_()
    assert fq.run(plan).value.item() == pytest.approx(0.92 * math.cos(0.46))
    assert c.run(outputs=out).value.item() == 0


def test_local_observables() -> None:
    q, r = fq.Register(1), fq.Register(1, dim=3)
    c = fq.Circuit(q, r).x(q[0]).shift(r[0])
    op = fq.Observable
    obs = [
        op.number(1),
        fq.Z(q[0]) @ op.projector(r[0], 1),
        op.gell_mann(1, 3),
        op.gell_mann(1, 8),
        op.weyl(1, 0, 1),
        op.weyl(1, 0, 1, part="imag"),
        op.hermitian(1, torch.diag(torch.arange(3.0))),
        torch.eye(6),
    ]
    requests = [fq.expectation(o) for o in obs]
    for result in (c.run(outputs=requests), fq.run(fq.plan(c, outputs=requests))):
        assert result.value[0].tolist() == pytest.approx(
            [1, -1, -1, 1 / math.sqrt(3), -0.5, math.sqrt(3) / 2, 1, 1]
        )
        assert len(result.expectations) == 8


def test_gates_and_replay() -> None:
    circuit = fq.Circuit(dimensions=(3, 2, 3))
    circuit.givens(0, theta=0.4, levels=(0, 2)).controlled_unitary(
        0, 1, matrix=torch.eye(2).flip(0), control_level=2
    )
    circuit.phase(0, 0.5, level=2).rz(0, 0.6, levels=(0, 2)).cphase(0, 1, 0.2).cphase(
        1, 0, 0.1, levels=(1, 2)
    ).swap(0, 2)
    expected = torch.zeros(18, dtype=torch.complex128)
    expected[0] = math.cos(0.4) * cmath.exp(-0.3j)
    expected[5] = math.sin(0.4) * cmath.exp(1.3j)
    for state in (
        circuit.state(),
        fq.run(fq.plan(circuit)).statevector(),
        fq.run(fq.CircuitIR.from_json(circuit.to_ir().to_json())).statevector(),
    ):
        torch.testing.assert_close(state.flatten(), expected)


def test_qubit_spin_and_symbolic_pauli() -> None:
    q = fq.Register(2)
    c = fq.Circuit(q).x(q[1])
    out = [
        fq.expectation(fq.Sz(q[1])),
        fq.expectation(fq.Z(q[0]) @ fq.Z(q[1])),
        fq.probabilities(q),
    ]
    assert [v.item() for v in c.run(outputs=out).expectations] == pytest.approx(
        [-0.5, -1]
    )
    assert c.to_ir().version == "2.0"
    assert fq.Circuit(2).x(1).to_ir().version == "1.0"


def test_invalid_requests() -> None:
    r = fq.Register(2, dim=3)
    c = fq.Circuit(r)
    for obs in (
        fq.X(0),
        fq.Observable.gell_mann(0, 9),
        fq.Observable.projector(0, 3),
        fq.Observable.hermitian(0, torch.eye(3).roll(1, 0)),
        torch.eye(6),
    ):
        with pytest.raises(ValidationError):
            c.plan(outputs=fq.expectation(obs))
    with pytest.raises(ValidationError):
        c.run(outputs=fq.probabilities(fq.Register(1, dim=3)))
    with pytest.raises(ValueError):
        c.run(outputs=fq.expectation(fq.Sx(0) * fq.Sy(r[0])))
    with pytest.raises(CapabilityError):
        c.run(
            outputs=fq.density_matrix(r),
            options=fq.ExecutionOptions(memory_limit_bytes=500),
        )
    with pytest.raises(fq.IRValidationError):
        c.rz(0, 0.2, levels=(2, 2))
    with pytest.raises(fq.IRValidationError):
        fq.Circuit(dimensions=(2, 3)).swap(0, 1)
    with pytest.raises(fq.IRValidationError):
        c.controlled_unitary(0, 1, matrix=torch.eye(3), control_level=3)
