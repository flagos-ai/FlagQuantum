# Bosonic DQME-SQ

Run `python -m examples.simulation.dqme_spin_boson` from the project root.
The example differentiates the final spin polarization with respect to
reorganization energy. Expect approximately -0.295048 and a slope of 0.4501
at the stated finite cutoff. Run the reference checks with
`python -m pytest tests/unit/test_dqme.py tests/integration/test_dqme_heom.py`.

## Workflow

Use `import flagquantum as fq`. Core owns `fq.dynamics.DQME` and the bath
record. Runtime binds `fq.plan(model, initial_state=..., times=...)` and
executes `fq.run(plan)`. This package owns bath coefficients, hierarchy
actions and numerical propagation. It never selects hardware or submits jobs.

- Start from a factorized state with zero auxiliary occupations at the first
  grid point. Supply one Hermitian coupling and a static Hamiltonian using
  FlagQuantum Pauli expressions or matrices. Set `dimensions=(3,)` for a qutrit.
- Pass `fq.dynamics.BosonicBath(eta, gamma)` for an exponential fit to C(t), or
  `fq.dynamics.drude_lorentz(reorganization, cutoff, temperature, matsubara=2)`.
  Rates have positive real parts. Supply complex poles in exact conjugate
  pairs, combining duplicate poles first. Use consistent units with ħ = kB = 1.
- Request named `fq.expectation` outputs. Use `fq.ExecutionOptions` to select
  precision, device and initial-state batch size. Stack density matrices for
  unambiguous batches. The output shape is (time, [batch], d, d).
- Inspect `plan.to_dict()` before running. One hierarchy contains
  binomial(K + L, L) blocks for K modes and total tier L, including vacuum.
  The directed parent-to-child edge count is K binomial(K + L - 1, L - 1).
  The memory_limit_bytes preflight counts one state, damping, edge indices
  and weights. This lower bound excludes construction, solver workspace,
  output history and autograd. Those allocations can dominate peak memory.
- Use `result.diagnostics()` for trace, Hermiticity and positivity checks.
  Increase total tier and Matsubara count independently and refine time steps.
  Check gradients separately. Rebuild the plan inside each optimization step.
  Use RK4 for the validated autograd path. Krylov defect controls integration
  only. Large Matsubara frequencies can make explicit integration unstable.

## Representation and integration

`plan.to_dict()["representation"]` reports `density_matrix_hierarchy`.
`ExecutionOptions(method="auto")` and `method="density_matrix"` both select
the same sparse total-tier layout. Statevector, MPS and tensor-network requests
fail during planning. The separate `fq.plan(..., method="krylov-exponential")`
keyword selects time integration. Its linear algebra flattens the hierarchy
temporarily without invoking a circuit simulator.

## Numerical convention

The implementation follows [Li et al., Eq. 4](https://arxiv.org/abs/2401.17255).
For a child with occupation n in mode k, use s² = (|η_k| + |η_bar|)/2,
with s = 1 for a zero pair. The source from the parent is
−i sqrt(n) (η_k Qρ − η_bar* ρQ)/s. The source back to the parent is
−i sqrt(n) s [Q,ρ]. The child has damping −Σ n_k γ_k. This diagonal change
of auxiliary basis preserves the physical vacuum and handles purely imaginary
residues. Edges beyond the selected total tier are omitted. Physical output is
the vacuum coefficient with no trace renormalization or positivity projection.

The regression fixture uses an independently integrated QuTiP HEOM hierarchy
with identical modes and cutoff. It checks discretization at that truncation.
It does not bound the infinite-bath error. No Matsubara terminator, correlated
initial states, multiple coupling operators, fermionic signs, circuit encoding
or distributed sharding are included. Hardware evidence is limited to CPU.

## Operational checks

Use the CPU path for supported workloads. Start with complex128 and a short
time grid. If planning rejects a memory budget, inspect a plan without a
budget before executing it. Reduce the batch or tier and check convergence
again. If a Krylov defect exceeds tolerance, refine the grid. For nonfinite
RK4 output, reduce the interval relative to the fastest retained decay.
Reject trajectories whose trace, Hermiticity or positivity errors exceed the
application tolerance. Keep the bath coefficients and time grid with the
output so another run can reconstruct the request. See the
[CPU reference](../../../../artifacts/validation/dqme_cpu/README.md).
