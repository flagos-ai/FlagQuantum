"""Independent spin-boson HEOM reference, without a QuTiP runtime dependency."""

import pytest
import torch

import flagquantum as fq

pytestmark = pytest.mark.integration

# QuTiP 5.4.0, HEOMSolver(sigmax()+.3*sigmaz(),
# DrudeLorentzBath(sigmaz(),.16,.8,.6,2),max_depth=5,
# options={"atol":1e-13,"rtol":1e-13,"nsteps":20000}).
# run(basis(2,0).proj(), linspace(0,1,5)). No terminator.
REFERENCE = torch.tensor(
    [
        [1.0, 0.0],
        [0.9392236111601008, 0.016867185321936897 + 0.2363806678153099j],
        [0.7760322661874388, 0.05673811790495665 + 0.3993204455190757j],
        [0.5597778602356315, 0.09997652983585914 + 0.44435347078960297j],
        [0.35247597228228544, 0.1279046140484043 + 0.365865997012876j],
    ],
    dtype=torch.complex128,
)


def test_drude_against_independent_heom():
    model = fq.dynamics.DQME(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
        coupling=fq.Z(0),
        bath=fq.dynamics.DrudeLorentzBath(
            reorganization_energy=0.16, cutoff=0.8, temperature=0.6
        ).decompose("matsubara", order=2),
        max_tier=5,
    )
    plan = fq.plan(
        model,
        initial_state="0",
        times=torch.linspace(0.0, 1.0, 101, dtype=torch.float64),
        outputs=[fq.expectation(fq.Z(0), name="z"), fq.expectation(fq.X(0), name="x")],
    )
    result = fq.run(plan)
    assert plan.auxiliary_count == 56
    rho = result.density_matrices[::25]
    torch.testing.assert_close(rho[:, 0], REFERENCE, rtol=0, atol=3e-10)
    assert result.diagnostics()["maximum_trace_drift"] < 1e-12
    assert result.diagnostics()["maximum_hermiticity_error"] < 1e-12
    assert result.diagnostics()["minimum_eigenvalue"] >= -1e-12
    torch.testing.assert_close(result.expectation("x")[::25], 2 * REFERENCE[:, 1].real)
    torch.testing.assert_close(
        result.expectation("z")[::25], 2 * REFERENCE[:, 0].real - 1
    )
