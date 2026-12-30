"""Physical register semantics through binding, evolution and reduction."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError

pytestmark = pytest.mark.integration
d = fq.dynamics
bath = d.BosonicBath([0.16 - 0.08j], [1.0])
times = [0.0, 0.01, 0.02]


def test_register_order():
    spin = fq.Register(1, name="spin")
    atom = fq.Register(1, dim=3, name="atom")
    h = fq.X(spin) + 0.3 * fq.Sz(atom) + 0.1 * fq.Z(spin) * fq.Sx(atom)

    def run(order, initial):
        model = d.OpenQuantumSystem(
            registers=order, hamiltonian=h, coupling=fq.Sz(atom), bath=bath
        )
        assert model.dimension == 6 and model.dimensions == tuple(r.dim for r in order)
        assert " ⊗ ".join(r.name for r in order) in str(model) == model.summary()
        result = fq.run(
            model,
            solver=d.DQME(max_tier=2),
            initial_state=initial,
            times=times,
            outputs=fq.expectation(fq.Sy(atom[0]), name="y"),
        )
        assert result.plan.to_dict()["tensor_order"] == [r.name for r in order]
        torch.testing.assert_close(
            result.expectation("y"), result.expectation(fq.Sy(atom))
        )
        return result

    a = run([spin, atom], {spin: 0, atom: 2})
    b = run([atom, spin], {"spin": 0, "atom": 2})
    assert a.probabilities[0].argmax() == 2 and b.probabilities[0].argmax() == 4
    torch.testing.assert_close(
        a.density_matrices, b.reduced_density_matrix([spin, atom])
    )
    torch.testing.assert_close(a.expectation(fq.Sz(atom)), b.expectation(fq.Sz(atom)))
    torch.testing.assert_close(
        a.marginal_probabilities("atom"), b.marginal_probabilities(atom)
    )
    torch.testing.assert_close(
        a.reduced_density_matrix(spin), b.reduced_density_matrix("spin")
    )
    torch.testing.assert_close(
        a.density_matrices, run([spin, atom], (0, 2)).density_matrices
    )

    # Independently construct all three full-space matrices.
    x = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    z = torch.diag(x.new_tensor([1.0, -1.0]))
    sz = torch.diag(x.new_tensor([1.0, 0.0, -1.0]))
    plus = x.new_tensor([1.0, 1.0]).diag(1)
    sx = (plus + plus.T) / 2**0.5
    q = torch.kron(torch.eye(2), sz)
    dense = d.OpenQuantumSystem(
        dimensions=(2, 3),
        hamiltonian=torch.kron(x, torch.eye(3)) + 0.3 * q + 0.1 * torch.kron(z, sx),
        coupling=q,
        bath=bath,
    )
    ref = fq.run(
        dense, solver=d.DQME(max_tier=2), initial_state=torch.eye(6)[2], times=times
    )
    torch.testing.assert_close(
        a.density_matrices, ref.density_matrices, atol=1e-12, rtol=0
    )


def test_batched_bell_state_and_gradient():
    pair = fq.Register(2, name="pair")
    weight = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    model = d.OpenQuantumSystem(
        registers=[pair],
        hamiltonian=weight * fq.X(pair[0]),
        coupling=fq.Z(pair[1]),
        bath=bath,
    )
    initial = torch.tensor([[1.0, 0, 0, 1], [0, 1, 1, 0]], dtype=torch.float64) / 2**0.5
    result = fq.run(
        model, solver=d.DQME(max_tier=1), initial_state=initial, times=times
    )
    reduced = result.reduced_density_matrix(pair[1])
    assert reduced.shape == (3, 2, 2, 2)
    torch.testing.assert_close(reduced[0, 0], torch.eye(2, dtype=torch.complex128) / 2)
    corr = result.expectation(fq.Z(pair[0]) * fq.Z(pair[1]))
    assert corr[0].tolist() == pytest.approx([1.0, -1.0])
    assert torch.autograd.grad(corr[-1, 0], weight)[0].abs() > 0


def test_qubit_circuit_and_multisite_input():
    pair = fq.Register(2, name="pair")
    model = d.OpenQuantumSystem(
        registers=[pair],
        hamiltonian=sum(fq.X(pair[i]) for i in range(2)),
        coupling=fq.Sz(pair[1]),
        bath=bath,
    )
    result = fq.run(
        model,
        solver=d.DQME(max_tier=1, path="circuit"),
        initial_state={pair: (0, 1)},
        times=times,
    )
    assert result.expectation(fq.Sz(pair[1]))[0].item() == pytest.approx(-0.5)
    assert result.expectation(fq.Z(pair[1]))[0].item() == pytest.approx(-1)
    torch.testing.assert_close(
        result.density_matrices, result.reduced_density_matrix(pair)
    )


def test_register_errors():
    s = fq.Register(1, name="s")
    a = fq.Register(1, 3, "a")
    args = dict(hamiltonian=fq.X(s), coupling=fq.Sz(a), bath=bath)
    for regs in ([s, s], [s, fq.Register(1, name="s")], [], {s, a}):
        with pytest.raises(ValueError):
            d.OpenQuantumSystem(registers=regs, **args)
    with pytest.raises(ValueError, match="multi-site"):
        fq.X(fq.Register(2))
    with pytest.raises(ValueError, match="conflict"):
        d.OpenQuantumSystem(registers=[s, a], dimensions=(3, 2), **args)
    system = d.OpenQuantumSystem(registers=[s, a], **args)
    for initial in (
        {s: 0},
        {s: 0, a: 3},
        {s: 0, "s": 1, a: 0},
        {"s": 0, "foreign": 0},
        (0,),
        {s: True, a: 0},
    ):
        with pytest.raises(ValueError):
            fq.run(
                system, solver=d.DQME(max_tier=1), initial_state=initial, times=times
            )
    with pytest.raises(CapabilityError, match="qubit"):
        fq.run(
            system,
            solver=d.DQME(max_tier=1, path="circuit"),
            initial_state=(0, 1),
            times=times,
        )
    result = fq.run(
        system, solver=d.DQME(max_tier=1), initial_state=(0, 1), times=times
    )
    with pytest.raises(ValueError, match="unknown"):
        result.expectation(fq.X(fq.Register(1, name="s")))
    with pytest.raises(ValueError, match="Pauli"):
        result.expectation(fq.Z(a))
    with pytest.raises(ValueError, match="disjoint"):
        result.reduced_density_matrix([a, "a"])
