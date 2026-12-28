"""Run with python -m artifacts.validation.dqme_cpu.compare_heom and QuTiP 5.4."""

import numpy as np
import qutip as qt
import torch
from qutip.solver.heom import DrudeLorentzBath, HEOMSolver

import flagquantum as fq

print("QuTiP", qt.__version__, "PyTorch", torch.__version__)
b = DrudeLorentzBath(qt.sigmaz(), 0.16, 0.8, 0.6, 2)
for tier in (3, 5, 7):
    s = HEOMSolver(
        qt.sigmax() + 0.3 * qt.sigmaz(),
        b,
        max_depth=tier,
        options={"atol": 1e-13, "rtol": 1e-13, "nsteps": 20000, "progress_bar": False},
    )
    r = s.run(qt.basis(2, 0).proj(), np.linspace(0, 1, 101))
    ref = np.stack([x.full() for x in r.states])
    model = fq.dynamics.DQME(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
        coupling=fq.Z(0),
        bath=fq.dynamics.drude_lorentz(0.16, 0.8, 0.6, matsubara=2),
        max_tier=tier,
    )
    p = fq.plan(
        model,
        initial_state="0",
        times=torch.linspace(0.0, 1.0, 101, dtype=torch.float64),
    )
    result = fq.run(p)
    error = np.abs(result.density_matrices.numpy() - ref).max()
    print(tier, p.auxiliary_count, "max abs", float(error), result.diagnostics())
    assert error < 3e-10
