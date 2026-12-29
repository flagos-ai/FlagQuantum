"""Shared physical models and independent bath interactions."""

import pytest
import torch

import flagquantum as fq
from flagquantum.dynamics import (
    DQME,
    BosonicBath,
    DrudeLorentzBath,
    Interaction,
    OpenQuantumSystem,
)

pytestmark = pytest.mark.integration


def system(eta=0.18, other=0.07):
    return OpenQuantumSystem(
        hamiltonian=0.4 * fq.Y(0),
        interactions=[
            Interaction(operator=fq.X(0), bath=BosonicBath([eta - 0.04j], [1.0])),
            Interaction(operator=fq.Z(0), bath=BosonicBath([other - 0.03j], [1.0])),
        ],
    )


def plan(model, solver, **kwargs):
    return fq.plan(
        model,
        solver=solver,
        initial_state="0",
        times=[0.0, 0.05, 0.1],
        outputs=fq.expectation(fq.Z(0)),
        **kwargs,
    )


def reference():
    """Unscaled two-bath hierarchy with a hand-enumerated occupation basis."""
    dtype = torch.complex128
    eye = torch.eye(2, dtype=dtype)
    x = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    z = torch.diag(torch.tensor([1, -1], dtype=dtype))
    h = 0.4j * x @ z
    nodes = [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]
    matrix = torch.zeros(6, 4, 6, 4, dtype=dtype)
    for i, node in enumerate(nodes):
        matrix[i, :, i, :] = -1j * (
            torch.kron(h, eye) - torch.kron(eye, h.T.contiguous())
        ) - sum(node) * torch.eye(4)
        for k, (op, eta) in enumerate(((x, 0.18 - 0.04j), (z, 0.07 - 0.03j))):
            if not node[k]:
                continue
            parent = list(node)
            parent[k] -= 1
            j = nodes.index(tuple(parent))
            left, right = torch.kron(op, eye), torch.kron(eye, op)
            matrix[j, :, i, :] = -1j * (left - right)
            matrix[i, :, j, :] = -1j * node[k] * (eta * left - eta.conjugate() * right)
    return torch.stack(
        [
            (t * matrix.reshape(24, 24)).matrix_exp()[:4, 0].reshape(2, 2)
            for t in (0.0, 0.05, 0.1)
        ]
    )


def test_independent_equal_poles_and_mixed_tier():
    model = system()
    for items in (model.interactions, model.interactions[::-1]):
        p = plan(
            OpenQuantumSystem(hamiltonian=model.hamiltonian, interactions=items),
            DQME(max_tier=2),
            method="krylov-exponential",
        )
        assert p.to_dict()["modes_per_interaction"] == [1, 1]
        assert p.auxiliary_count == 6 and p.edge_count == 6
        torch.testing.assert_close(
            fq.run(p).density_matrices, reference(), atol=1e-10, rtol=0
        )


@pytest.mark.parametrize(
    "method", ["statevector", "density_matrix", "tensor_network", "mps"]
)
def test_circuit(method):
    model = system()
    args = dict(initial_state="0", times=[0.0, 0.01])
    ref = fq.run(fq.plan(model, solver=DQME(max_tier=1), **args))
    r = fq.run(
        fq.plan(
            model,
            solver=DQME(max_tier=1, path="circuit"),
            options=fq.ExecutionOptions(method=method),
            **args,
        )
    )
    torch.testing.assert_close(
        r.density_matrices, ref.density_matrices, atol=1e-6, rtol=0
    )


def test_drude_and_mixed_baths():
    drude = DrudeLorentzBath(reorganization_energy=0.16, cutoff=0.8, temperature=0.6)
    interaction = Interaction(
        operator=fq.Z(0), bath=drude.decompose("matsubara", order=1)
    )
    model = OpenQuantumSystem(hamiltonian=fq.X(0), interactions=[interaction])
    solver = DQME(max_tier=2)
    legacy = DQME(
        hamiltonian=fq.X(0),
        coupling=fq.Z(0),
        bath=fq.dynamics.decompose(drude, "matsubara", order=1),
        max_tier=2,
    )
    torch.testing.assert_close(
        fq.run(plan(model, solver)).density_matrices,
        fq.run(plan(legacy, "direct")).density_matrices,
    )
    both = OpenQuantumSystem(
        hamiltonian=fq.X(0), interactions=[interaction, system().interactions[0]]
    )
    p = plan(both, solver)
    assert p.auxiliary_count == 10 and p.to_dict()["modes_per_interaction"] == [2, 1]
    assert fq.run(p).diagnostics()["maximum_trace_drift"] < 1e-12
    raw = OpenQuantumSystem(
        hamiltonian=fq.X(0), interactions=[Interaction(operator=fq.Z(0), bath=drude)]
    )
    with pytest.raises(TypeError, match="decompose"):
        plan(raw, solver)
    with pytest.raises(TypeError, match="without physical inputs"):
        plan(model, legacy)


def test_gradients_of_both_baths():
    def objective(x, y):
        return fq.run(plan(system(x, y), DQME(max_tier=2))).expectation()[-1]

    values = torch.tensor([0.18, 0.07], dtype=torch.float64, requires_grad=True)
    grad = torch.autograd.grad(objective(*values), values)[0]
    for delta, derivative in zip(
        torch.eye(2, dtype=torch.float64) * 1e-5, grad, strict=True
    ):
        diff = (objective(*(values + delta)) - objective(*(values - delta))) / 2e-5
        assert derivative.abs() > 1e-9
        torch.testing.assert_close(derivative, diff, atol=1e-9, rtol=1e-5)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="at least one"):
        OpenQuantumSystem(hamiltonian=fq.X(0), interactions=[])
    with pytest.raises(TypeError, match="solver"):
        plan(system(), "direct")
    with pytest.raises(TypeError, match="OpenQuantumSystem"):
        plan(DQME(max_tier=2), "direct")
    with pytest.raises(TypeError, match="matsubara"):
        DQME(max_tier=2, **{"matsubara": 1})
    split = OpenQuantumSystem(
        hamiltonian=fq.X(0),
        interactions=[
            Interaction(operator=fq.Z(0), bath=BosonicBath([0.1], [g]))
            for g in [1 + 1j, 1 - 1j]
        ],
    )
    with pytest.raises(ValueError, match="conjugate"):
        plan(split, DQME(max_tier=2))


def test_uncoupled_spins_with_unequal_mode_counts():
    """At a converged tier two independent spins recover a product trajectory."""
    bath_a = BosonicBath([0.18 - 0.03j, 0.12], [0.8, 2])
    bath_b = BosonicBath([0.07 - 0.01j], [0.8])

    def evolve(h, items, s):
        model = OpenQuantumSystem(
            hamiltonian=h,
            interactions=[Interaction(operator=q, bath=bath) for q, bath in items],
        )
        p = fq.plan(
            model,
            solver=DQME(max_tier=5),
            initial_state=s,
            times=torch.linspace(0, 0.1, 41, dtype=torch.float64),
        )
        return fq.run(p).density_matrices

    ab = evolve(
        0.5 * fq.X(0) + 0.3 * fq.Y(1), [(fq.Z(0), bath_a), (fq.X(1), bath_b)], "01"
    )
    a = evolve(0.5 * fq.X(0), [(fq.Z(0), bath_a)], "0")
    b = evolve(0.3 * fq.Y(0), [(fq.X(0), bath_b)], "1")
    product = torch.stack([torch.kron(x, y) for x, y in zip(a, b, strict=True)])
    torch.testing.assert_close(ab, product, atol=1e-11, rtol=0)
