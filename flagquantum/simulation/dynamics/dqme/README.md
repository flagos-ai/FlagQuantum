# Bosonic DQME-SQ

Run `python -m examples.simulation.dqme_spin_boson` from the project root.
The example differentiates the final spin polarization with respect to
reorganization energy. Expect approximately -0.295048 and a slope of 0.4501
at the stated finite cutoff. Run the reference checks with
`python -m pytest tests/unit/test_dqme.py tests/integration/test_dqme_heom.py`.

## Workflow

Use `fq.dynamics.OpenQuantumSystem(hamiltonian=h, coupling=q, bath=b)`
for one interaction. Use `interactions=[...]` instead for several.
Call `fq.run(system, solver=solver, initial_state="0", times=times)` to
plan and run a trajectory. Use `result.plan.to_dict()` to inspect it.
For a memory preflight, pass the same arguments to `fq.plan` and then
execute `fq.run(plan)` without overrides.

Use `fq.dynamics.DQME(max_tier=3, integrator="runge-kutta")` for direct
evolution. The solver also accepts `solve_tolerance` for iterative methods.
The explicit plan keywords `method` and `solve_tolerance` remain available
when the corresponding solver setting is absent. ExecutionOptions.method
selects the state representation. The circuit path uses `integrator="trotter"`
by default.

- Start from a factorized state with zero auxiliary occupations at the first
  grid point. Supply one Hermitian operator per independent bath and a system Hamiltonian using
  FlagQuantum Pauli expressions or matrices. Set `dimensions=(3,)` for a qutrit.
- Pass `fq.dynamics.BosonicBath(eta, gamma)` for an exponential fit to C(t), or
  a prepared `DrudeLorentzBath(...).decompose("matsubara", order=2)`.
  Rates have positive real parts. Supply complex poles in exact conjugate
  pairs, combining duplicate poles first. Use consistent units with ħ = kB = 1.
- Request named `fq.expectation` outputs. Use `fq.ExecutionOptions` to select
  precision, device and initial-state batch size. Stack density matrices for
  unambiguous batches. The output shape is (time, [batch], d, d).
- Inspect `plan.to_dict()` before running. One hierarchy contains
  binomial(K + L, L) blocks for K modes and total tier L, including vacuum.
  The directed parent-to-child edge count is K binomial(K + L - 1, L - 1).
  For direct evolution the memory_limit_bytes preflight counts one state, damping, edge indices
  and weights. This lower bound excludes construction, solver workspace,
  output history and autograd. Those allocations can dominate peak memory.
- Use `result.diagnostics()` for trace, Hermiticity and positivity checks.
  Increase total tier and Matsubara count independently and refine time steps.
  Check gradients separately. Rebuild the plan inside each optimization step.
  Use RK4 for the validated autograd path. Krylov defect controls integration
  only. Large Matsubara frequencies can make explicit integration unstable.

## One accuracy target

Run `python -m examples.simulation.dqme_accuracy` for a register-based
example and a comparison with a higher-order, deeper reference.

```python
import flagquantum as fq

d = fq.dynamics
system = d.OpenQuantumSystem(
    hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
    coupling=fq.Z(0),
    bath=d.DrudeLorentzBath(
        reorganization_energy=0.1, cutoff=1.0, temperature=0.5
    ),
)
result = fq.run(
    system, solver=d.DQME(tolerance=1e-6), initial_state="0",
    times=[0, 0.05, 0.1, 0.15, 0.2], outputs=fq.expectation(fq.Z(0)),
)
print(result.convergence)
```

This policy uses direct evolution from a factorized initial state.
Single-device static models default to Krylov exponential propagation.
Drives, Hermitian packing and sharding select adaptive RK4. MPS and
CUDA graph execution still require a prepared bath and a fixed tier or
explicit `max_tier="auto"`.

1. All raw Drude baths start at Padé order 2. Each has one Drude pole
   plus the chosen number of thermal poles. Each candidate uses automatic
   total-tier selection. Compare its output with the preceding Padé order
   at the **same** tier, recomputing the lower order if the tier changes.
   Increase all raw orders together up to `order_limit` (default 8).
2. Both successive changes must be at most 0.45 times the requested
   tolerance. Each uses the maximum absolute difference over all times,
   batches and requested expectations, or density entries if none are
   requested. The hierarchy cap is `tier_limit` (default 16). With only
   supplied baths, the tier threshold is 0.9 times the requested tolerance
   and `bath_converged` is None. Prony, AAA and other prepared coefficients
   stay fixed even in mixed models.
3. With N output intervals, the relative Krylov defect target is the
   smaller of 0.01 and tolerance divided by 10 times max(1, N).
   A tighter explicit `solve_tolerance` is allowed. An integration failure
   raises an error. An unresolved tier or order cap emits a warning and
   returns the last trajectory with `result.convergence.converged=False`.

These thresholds are heuristics. A relative defect and absolute output
changes do not form a rigorous global error bound. Check sensitive outputs
and compare with a tighter reference. Gradients follow the selected
finite solve. The discrete decisions and gradient accuracy are unchecked.
Planning estimates the first candidate. Every larger candidate is checked
again against the memory budget before propagation.

### Runtime selection for fixed and adaptive hierarchies

```python
plan = fq.plan(
    system, solver=d.DQME(tolerance=1e-6), initial_state="0",
    times=[0, 0.05, 0.1, 0.15, 0.2],
    options=fq.ExecutionOptions(method="auto", memory_limit_bytes=2**20),
)
print(plan.to_dict())
result = fq.run(plan)
```

Use `method="auto"` to opt into resource selection for a static direct
trajectory compatible with RK4. This works with a fixed `max_tier`,
`max_tier="auto"` and coordinated `tolerance`. Sweeps, steady states,
checkpoint inputs, explicit compression and CUDA graph replay keep their
existing execution paths.

Inside an initialized multi-rank `fq.distributed` scope, **every rank
must plan the same problem in the same order**. No workers are launched.
When full hierarchy snapshots have not been requested, planning gathers
the dimensions and takes the smallest supplied per-rank memory limit.
The group chooses placement for each candidate using its actual mode
count and tier. Each candidate starts from the same factorized input.
Placement can change between trials, including the lower-order comparison,
and stays fixed within an integration. The first trial can be local even
if later trials need sharding. Explicit sharding still requires the first
tier to have enough blocks for the group and room for a comparison tier.

1. A sharded trial needs at least one block per rank. If feasible, a
   dense storage estimate exceeding the
   shared limit prioritizes sharding. Exact per-rank storage checks still
   apply when preparing each partition.
2. Otherwise, the planner prefers local execution below 32,768 CUDA blocks
   or 1,024 CUDA blocks per rank. On CPU the floor is 1,024 total blocks.
   These are heuristics. In a Padé order 12, two-qubit H800 sweep, 27,132
   blocks gave at most a 1.08× speedup while 77,520 gave at least 1.38×.
3. Above the floor, compare an upper bound on aggregate halo bytes per
   RK stage against the ideal reduction in edge input bytes for one rank.
   Prefer sharding only when the upper bound is smaller. This conservative
   comparison does not predict wall time. Inspect `distribution_estimate`
   and `selection_reason` in `plan.to_dict()`.
4. A local decision inside the group runs a complete solve on **each**
   rank (`replicated_per_rank`). During adaptive searches the ranks still
   agree on RK4 error, tier changes and bath convergence. To use just
   one GPU, run a
   single process. Use `method="density_matrix"` to pin a local reference
   without collective planning. For local plans, real decay rates and a
   dense estimate above the memory limit select Hermitian packing.
   `dense_cap_bytes` is a projection including edges and retained history.
   In automatic group searches, `distribution_estimate["dense_bytes"]`
   refers to the current trial. Workspace and gradient storage can
   increase actual memory use.

`fq.plan` describes the initial candidate. Inspect `result.plan` for the
selected one and `result.convergence.history` for the final tier search.
With automatic Padé decomposition, each bath trial also retains its tier
history and the placement of the lower-order reference:

```python
for bath in result.convergence.accuracy.bath_history:
    for trial in bath.tiers:
        print(bath.order, trial.tier, trial.blocks, trial.sharded, trial.selection_reason)
    print("Lower order sharded", bath.comparison_sharded)
```

To reproduce transitions in both directions, run
`torchrun --standalone --nproc-per-node=4 -m examples.simulation.dqme_accuracy_parallel --budget 80000`.
Here the order 6 tier 4 trial is sharded, order 7 restarts locally at tier
2, and the selected tier 4 is sharded again. The small limit exercises
the storage estimate and does not cap total allocator usage.

Run `torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_auto_dispatch`
for a Gloo comparison or append `--cuda` for NCCL. The example checks the
trajectory against a local reference and supplies a budget on one rank only.

To pin either representation, set `compression="hermitian"` or
`shard_hierarchy=True` on DQME. They are separate static RK4 paths.
Packed error control reconstructs complex magnitudes. Distributed runs
reduce the largest local error across ranks on each attempt and rebuild
the partition for each thermal order and tier. Sharing the first derivative between the coarse
step and the first half step gives eleven forward exchanges per attempt. Only eight fine stages
of each accepted pair participate in the reverse pass. Adaptive plans
report halo send and receive bytes per attempt. With a budget, adaptive
`gradient_checkpointing="auto"` checkpoints all output intervals because
their internal step counts are unknown at planning time.

Run these comparisons against dense CPU propagation. Append `--cuda`
for GPU execution and `--checkpoint` for explicit sharded gradient replay
on a multi-process run.

```bash
python -m examples.simulation.dqme_accuracy_parallel
torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_accuracy_parallel
torchrun --standalone --nproc-per-node=4 -m examples.simulation.dqme_accuracy_parallel
```

### Adaptive RK4

Select `d.DQME(tolerance=1e-6, integrator="runge-kutta")`. The integration
budget is 10% of the requested tolerance, shared equally among output
intervals. A trial spanning fraction f of one interval receives fraction f
of that interval's budget. The solver compares a full step to two half
steps and divides the maximum absolute difference over all hierarchy
entries and batch elements by 15. It accepts the two-half-step state
within budget, otherwise halves the step and retries. Small estimates
allow doubling on aligned boundaries. Trial decisions are detached.
The solver raises an integration error after 4096 attempts per interval
or a failed trial at 1/2^20 of the interval.

`result.rk4.intervals` reports each interval's accepted and rejected
trial counts and summed local estimates. Counts refer to the selected
trajectory. The estimates exclude accumulated error amplification.
The output grid and retained checkpoint times stay unchanged. Callbacks
must be pure because retries may evaluate the same time repeatedly.
Resolve narrow pulses on the output grid and verify against refinement.
Use complex128 for tight tolerances. Roundoff may obscure step differences.

Run either command without `--cuda` for CPU. The example checks the
trajectory against a deeper CPU reference and the final Z derivative
with respect to reorganization energy against a CPU Krylov solve at
the selected thermal order and tier.

```bash
python -m examples.simulation.dqme_accuracy --cuda --gradient
python -m examples.simulation.dqme_accuracy --cuda --gradient --rk4
```

## Bath preparation

Use `fq.dynamics.decompose(source, method, **options)` or
`source.decompose(method, **options)`. The returned ExponentialBath is a
BosonicBath with eta, gamma, n_modes, correlation(times), power_spectrum(w)
and diagnostics(). Run `python -m examples.simulation.bath_decomposition`.

| Method | Source | Parameters |
| --- | --- | --- |
| matsubara | DrudeLorentzBath | order >= 0 extra thermal poles |
| pade | DrudeLorentzBath | order >= 1 pole pairs for the Bose factor |
| prony | DrudeLorentzBath or SampledCorrelation(times, values) | n_modes, uniform times for Drude |
| aaa | DrudeLorentzBath or SampledSpectrum(frequencies, values) | tolerance, max_terms, two-sided frequencies for Drude |

The analytic methods retain PyTorch gradients and omit tail corrections.
Padé uses the same finite continued fraction at the Drude pole and the
thermal poles. Near-coincident poles require another order or method.
Fits require detached data. Use double precision and check stability under
grid refinement. Prony fits a real recurrence on stacked real and imaginary
parts. Provide at least twice as many samples as modes, resolving the fastest
oscillation. For Drude, the positive-time reference is a converged Matsubara
series. The singular zero sample is omitted only for this analytic source.

AAA fits S(w) = 2 Re integral from zero to infinity of C(t) exp(iwt) dt.
Give the two-sided nonnegative power spectrum, not the bare spectral density.
The rational fit vanishes at infinity. Real poles or excessive reconstruction
error are refused. Zero-amplitude conjugate partners count toward hierarchy
size. Tolerance defaults to 1e-8 and the support limit to 64.
For both fits relative_max_error is max(abs(fit-data))/max(abs(data)) on the
fit grid only. It is absent (None) for analytic expansions. Neither a small
fit residual nor positive damping guarantees physicality, accuracy outside
the fitting range or convergence of the hierarchy.

## Independent reservoirs

Use `OpenQuantumSystem` with one `Interaction` per independent bath. For
H = H_S + Σ H_Bj + Σ Q_j ⊗ F_j, supply only H_S as `hamiltonian` and
Q_j as each interaction's `operator`. Each bath supplies its own correlation
function. For a shared bath coupled to a sum of operators use one interaction
with the sum. Reusing a bath object in two interactions creates two
independent copies. Cross-correlated reservoirs are unsupported.

Plan with `solver=fq.dynamics.DQME(max_tier=3, path="direct")`.
Select the decomposition per bath before planning. Set `path="circuit"` for projected circuits.
Pole pairing is local to each bath. The single shared tier includes mixed
occupations with total occupation at most L. K is the sum of all mode counts.
Inspect `plan.to_dict()["modes_per_interaction"]` for the input order.
Run `python -m examples.simulation.dqme_independent_baths` for a two-bath example.
Tests in `tests/integration/test_open_quantum_system.py` check an independent
unscaled two-bath matrix exponential and gradients for both interactions.

## Representation and integration

For legacy programs bundling the Hamiltonian, coupling and bath in DQME,
select the path with a string in `fq.plan`.

The default `solver="direct"` uses the sparse total-tier hierarchy.
The `method` argument selects RK4, Crank-Nicolson or Krylov integration.
The `solver="circuit"` path uses symmetric second-order Pauli products
(`method="trotter"`). Set `options=fq.ExecutionOptions(method=...)` to
select the circuit representation. The default and auto select statevector.
There is no fallback when a representation is incompatible with the solver.

Run `python -m examples.simulation.dqme_circuit` to compare the four
representations with the native direct solver. Use qubit systems for circuits. Each circuit step uses a leading auxiliary qubit, a binary label
for each retained hierarchy block, then row and column registers. The vacuum
has label zero. The generator vanishes on the unused label sector except for
the free Hamiltonian, which never mixes labels. Refine the grid to check
splitting error, including leakage into unused labels.

Each factor exp(z P) is cosh(z) I + sinh(z) P. The two branches use
controlled Pauli gates in CircuitIR. We prepare the ancilla, apply the
controlled word and close the zero outcome after a final rotation. This is
a termwise linear combination of unitaries, with the classical scale restored
in log space. The input Frobenius norm is also restored. Only the conditional
state is normalized. Physical trace and positivity are left untouched.
Repeated time increments reuse compiled blocks within the run (eight cached
interval sizes). The result reports conditional success for each interval in
`success_probabilities`. Sum `log_success_probabilities` along time before
exponentiating for a whole trajectory. These are dilation probabilities,
independent of any actual sampling or device submission.

| Representation | State carried between factors |
| --- | --- |
| statevector | Dense normalized data register, leading ancilla attached for each block |
| density_matrix | Encoded register density matrix, including gate noise when supplied |
| mps | Native MPS with untruncated bonds, direct contraction of vacuum amplitudes |
| tensor_network | Native greedy contraction of each block with a dense open boundary |

All four support gradients of bath parameters. MPS requires a fixed initial
state because its preparation uses an SVD. No physical or virtual bond cap is
imposed. For circuits, the memory check counts a minimal state (unit bonds
for MPS) and three padded auxiliary matrices. It excludes gate storage, Pauli
expansion, contraction workspace, bond growth and autograd. A large number of
tiers can make this path substantially more expensive than direct evolution.
Use CPU complex128 for the checked workloads. Test with
`python -m pytest -q tests/unit/test_pauli_lcu.py tests/integration/test_dqme_circuit.py tests/integration/test_dqme_dm.py`.

## Encoded density matrices

Direct `density_matrix` uses one system matrix per hierarchy label. Circuit
`density_matrix` instead evolves a projector on the normalized vectorized
hierarchy. For w circuit wires including the ancilla, budget at least 4^w
complex entries per batch row plus operator storage and workspace. Each
factor projects the leading ancilla onto zero and divides the selected
block by its trace. The final conditional register without ancilla is
`final_encoded_density_matrix`. Clean runs track one pivot amplitude to
restore global phase and use the same unnormalized vacuum as statevector.

Pass `noise_model` with circuit DM when planning or running a system. Native NoiseModel rules
apply to `unitary` on wire 0 and to controlled `cx`, `cy`, `cz` gates.
Device timing restarts per block. Preparation of the initial vector,
postselection and reset are ideal. Classical readout rules are refused.
A noisy encoded state σ has no unique vector. With V selecting the vacuum
and t = V† vec(I), the reported matrix is reshape(V σ t / (t† σ t)).
This convention returns a trace-one estimate even for an identity channel.
A negligible denominator raises an error. The estimate may be non-Hermitian
or indefinite. Expectations use the real part and probabilities the real
diagonal. Check diagnostics before use. The bath and gate noise are distinct.

## Numerical convention

The implementation follows [Li et al., Eq. 4](https://arxiv.org/abs/2401.17255).
For a child with occupation n in mode k, use s² = (|η_k| + |η_bar|)/2,
with s = 1 for a zero pair. The source from the parent is
−i sqrt(n) (η_k Qρ − η_bar* ρQ)/s. The source back to the parent is
−i sqrt(n) s [Q,ρ]. The child has damping −Σ n_k γ_k. This diagonal change
of auxiliary basis preserves the physical vacuum and handles purely imaginary
residues. Edges beyond the selected total tier are omitted. Clean physical output is
the vacuum coefficient with no trace renormalization or positivity projection.

The regression fixture uses an independently integrated QuTiP HEOM hierarchy
with identical modes and cutoff. It checks discretization at that truncation.
It does not bound the infinite-bath error. No Matsubara terminator, correlated
initial states, cross-correlated baths, fermionic signs or hardware
submission are included.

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

## Physical tensor order

Use an ordered list of registers and object-keyed initial levels to keep
the meaning of a preparation independent of basis order. See the
[public API](../../../../docs/reference/API.md#ordered-registers-in-open-systems)
or run `python -m examples.simulation.dqme_registers`. Register references
apply to the physical space only. Auxiliary modes are internal. Constant
qubit products retain the matrix-free Pauli path. Mixed-dimensional and
tensor-weighted local operators currently lower to dense system matrices.

## Driven systems and Markovian loss

Run `python -m examples.simulation.driven_open_system` to compare a driven
spin and cavity with and without a memory bath. The two systems share the
same registers, Hamiltonian, local losses, initial state and output grid.

- Pass `collapse_ops=[kappa**0.5 * a]` for photon leakage at rate kappa.
  Each entry L contributes L rho L† minus half the anticommutator of L†L
  with rho. These terms act on every hierarchy block, including the vacuum.
- Use `solver=d.Lindblad()` without bath interactions and
  `solver=d.DQME(max_tier=3)` with one or more explicit memory baths.
  Both support `fq.plan`, `fq.run`, batched inputs and subsystem queries.
  The summary reports the equation, drive count and collapse count.
- Add `d.TimeDependent(operator, coefficient)` to the static Hamiltonian
  or use it alone. The operator must be Hermitian. The callback receives
  absolute time as a real scalar tensor on the execution device and returns
  a finite real scalar. Use pure functions of time and live parameters.
  Rebuild the plan after updating trainable parameters.
- Driven systems use direct Runge-Kutta evolution. Outside coordinated
  accuracy mode each interval has two RK4 substeps. Resolve the shortest pulse features on the output grid
  and check convergence by halving the spacing. Static loss also supports
  the Krylov and Crank-Nicolson integrators. Circuit DQME rejects drives
  and physical collapse channels. Circuit noise remains a separate input.

## Continuation and two-time system correlations

Run `python -m examples.simulation.dqme_correlation` for a complete example.
Direct DQME keeps the final hierarchy. Set `store_hierarchy="all"` to retain
each requested output or `"none"` to release auxiliary states after inference.
The plan reports extra storage in `history_bytes`. A gradient graph can retain
more intermediate tensors. Direct Lindblad uses the stored physical states.

- Use `result.resume(times=grid)` with an absolute grid starting at the last
  sample. Supply `t` to start at another saved sample. The returned segment
  includes the shared boundary. In-memory operations preserve live gradients.
- Use `result.checkpoint().save(path)` and pass `d.HierarchyState.load(path)`
  as initial_state to a new run. Files hold detached tensors and metadata.
  Recreate the original model, callbacks, mode order and solver. Restore
  checks dimensions, labels, precision, hierarchy tier and bath coefficients.
  It does not compare Hamiltonians, coupling operators or callback code.
- `result.correlation(A, B, t=t, delays=tau)` computes the complex response
  for A at t + tau and B at t. Left insertion multiplies every hierarchy
  block by B from the left. Use `side="right"` to reverse the operator order.
  The response evolves without normalization, positivity repair or projection
  onto real values. Time-dependent drives keep their absolute clock.
- `omega, values = corr.spectrum()` uses twice the real part of the integral
  of exp(+i omega tau) times the response, with trapezoidal endpoint weights.
  The FFT requires uniform delays starting at zero. Pass explicit angular
  frequencies for nonuniform grids. A finite-time response need not be a
  stationary spectrum. Check the time window, spacing and hierarchy cutoff.
- Circuit DQME returns physical readout only. It rejects checkpoint and
  correlation requests. The regression tests live in
  `tests/integration/test_dynamics_checkpoint.py`.

## Stationary states

Run `python -m examples.simulation.open_system_steady` or use
`ss = fq.dynamics.steadystate(system, solver=fq.dynamics.DQME(max_tier=4))`.
A model without explicit memory baths defaults to Lindblad. Use registers
or explicit dimensions for mixed dimensions. For indexed qubit operators
the largest referenced index determines the width.

The stationary solver acts on all hierarchy blocks, with unit trace imposed
only on the vacuum. For the generator L, vacuum trace functional v and
vacuum identity u normalized to trace one, solve (u v - L) x = u.
The solution is checked against the original L. The returned density matrix
has no time axis. Use `ss.diagnostics()`, `ss.expectation(op)`,
`ss.correlation(a, b, delays=delays)` or `ss.checkpoint()`. The reference
time is zero. The integrator in the dynamics solver applies to subsequent
evolution and correlation functions.

- `method="auto"` chooses a dense solve for at most 256 scalar unknowns
  when the workspace fits and no iterative controls are supplied.
  `method="direct"` uses a numerical rank check and the existing 16 MiB
  dense generator limit. A singular constrained system is rejected.
- `method="gmres"` applies the generator without building a square matrix.
  Right preconditioning uses the diagonal auxiliary decay rates. Pass
  `restart`, `max_iterations` or `tolerance` to tune convergence.
  GMRES finds a stationary solution without establishing uniqueness.
  Check `ss.uniqueness_checked` before assuming uniqueness.
- Default residual tolerances are 1e-10 for complex128 and 1e-5 for
  complex64. Execution memory checks estimate workspace and exclude the
  gradient graph and temporary operator products. A small residual does
  not bound the error from bath decomposition or hierarchy truncation.
- Only static direct models are supported. The solver rejects nonphysical
  density matrices outside tolerance. It does not clip eigenvalues.

## Parameter sweeps, compression and CUDA execution

Run `python -m examples.simulation.dqme_sweep` for a differentiable scan.
Use `d.sweep(factory, values, solver=..., initial_state=..., times=...)`
with a function returning an OpenQuantumSystem for each scalar or parameter
record. The same static RK4 model structure, registers, mode counts, collapse
counts and initial conditions must apply to every point. The parameter axis
follows time and precedes the optional initial-state batch. Retrieve one
trajectory with `scan.results[i]` or stack named outputs with
`scan.expectation("name")`. Keep register objects shared across the models
when querying operators by register identity.

- The parameter points are bound individually and then mapped together
  using torch.vmap over a shared RK4 loop. Each chunk builds the hierarchy
  topology once. Local Pauli terms are materialized as system matrices for
  batching. No dense hierarchy generator is formed.
- Choose `chunk_size` to cap concurrent points. The execution memory limit
  accounts for the trajectory and retained hierarchy storage lower bound.
  Temporary operator matrices, stacked outputs, gradient graphs and solver
  workspace can require more memory. A smaller chunk cannot free retained
  histories. Use `store_hierarchy="none"` when they are unnecessary.
- For real decay poles, the left and right source coefficients are conjugate
  partners and each physical auxiliary block remains Hermitian. Opt into
  `compression="hermitian"` for direct static DQME RK4. Store real entries on
  and above the diagonal and imaginary entries below it. Reconstruct the
  complex matrix for derivative evaluation. This halves the carried state
  and saved hierarchy tensors at the same precision, with extra computation.
  Checkpoints and physical trajectories remain complex. Operator-inserted
  correlations require general complex blocks and disable packing.
- Choose `fq.ExecutionOptions(device="cuda")` to run on one CUDA device.
  For a single static DQME trajectory under torch.no_grad(), set
  `cuda_graph=True` to capture one RK4 interval and replay with the current
  state and interval length. Eligible plans can reuse the graph. Variable grid
  spacing is supported. Drives, circuit execution, steady solves, live
  gradients and parameter sweeps do not use this option. Use a sufficiently
  long grid to amortize setup. Test with
  `python -m pytest -q tests/integration/test_dynamics_sweep.py`.

### Large hierarchies

Both options below use static direct RK4 and a factorized initial state.
They are mutually exclusive. MPS is forward only. Neither supports
hierarchy history, checkpoints, parameter sweeps or steady solves.

- Run `python -m examples.simulation.dqme_mps` for a bond convergence check.
  With `compression="mps"`, bath occupations form the MPS sites followed by
  the vectorized physical density matrix. A sparse MPO enforces the tier
  limit during generator application. Set `max_bond` (default 32) and
  `cutoff` (default 1e-12) and check observables as the bond grows. Supply
  one initial state and leave CUDA graphs disabled. In `result.compression_stats`, `peak_state_bytes` covers
  retained cores and `mpo_bytes` covers the sparse transition data. Temporary
  tensors and solver workspace can be larger. The accumulated discarded
  weight is a local diagnostic and provides no global error guarantee.
- Run `torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_sharded`
  for CPU/Gloo or append `--cuda` for CUDA/NCCL. Use `shard_hierarchy=True`
  within `fq.distributed`. All ranks must plan and run the same inputs in
  the same order. Each owns an occupation-prefix interval, exchanges boundary
  blocks at each RK stage and receives the physical trajectory. Inspect
  `result.plan.to_dict()` for local storage and communication estimates.
  Graph setup decodes only the owned lexicographic occupation interval.
  Halo blocks supply inputs, and only owned derivatives are evaluated.
  Asynchronous exchange begins before local Hamiltonian, dissipator and
  decay evaluation. The coupling terms wait for the received rows.
  With CUDA/NCCL, set `cuda_graph=True` on every rank to capture one full
  interval including exchanges. All ranks must use the same capture mode.
  Capture uses the warm-up result as the first interval. Its exchanges
  are reported under `warmup_exchanges` as part of the total. Subsequent
  solves replay every interval with the current initial state and durations.
  Measure setup, working memory and communication on the intended topology
  before drawing scaling conclusions.

On CUDA with system dimension at most four, each shard evaluates the static
Hamiltonian and dissipator on a matrix basis once per solve. The resulting
small linear map acts on all owned blocks in one matrix multiplication.
Its size depends only on the physical dimension, independent of tier count.

### Training a sharded hierarchy

Run `torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_training`
on CPU or append `--cuda`. The example compares six gradients with a local
reference and central differences, then checks one SGD update.

Use `shard_hierarchy=True`, leave CUDA graph replay disabled and set
`require_gradients=True` in execution options. Within the same
`fq.distributed` scope, supply identical parameters and gradient flags,
evaluate the same scalar loss and call backward in the same order on
every rank. The physical trajectory is replicated. Backward averages loss
seeds, reverses boundary exchanges and sums parameter contributions once.
Do not reduce gradients again. Rebuild the model and plan after each update.
Only first derivatives are supported. Autograd retains intermediate RK
states, so the forward memory estimate can substantially understate training
memory. Check peak allocation on a short trajectory before longer runs.

To lower training memory, pass `gradient_checkpointing=True` to
`DQME(shard_hierarchy=True, ...)` on every rank. The default is off.
This retains interval boundaries and recomputes RK stages in backward,
including their forward halo exchanges. The plan reports those extra
calls as `communication["recompute_exchanges"]`, separately from the
reverse exchanges. Storage still grows with the number of intervals.
This does not create a restart file. Try the training example with
`--checkpoint` and compare peak memory and step time on your model.

Use `gradient_checkpointing="auto"` with
`fq.ExecutionOptions(require_gradients=True, memory_limit_bytes=512 * 2**20)`
with fixed-step RK4 to estimate how many intervals need replay. The group takes
the largest request. It checkpoints a prefix and keeps the suffix eager so
backward frees the suffix before replay starts. Without a budget, auto
keeps all intervals eager. Inspect `checkpoint_intervals` and
`estimated_saved_bytes_per_interval` in the plan. The estimate counts
RK states, operator products and gathered edge tensors. It cannot guarantee
a hard peak limit for workspaces or allocations outside the solver.
Run the training example with `--auto` for a small 96 KiB example.

For a fixed two-qubit model with ten bath modes, compare single-device
and sharded forward dynamics on two visible GPUs with

```bash
torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_scaling --cuda --tiers 8 10 --steps 100
```

Append `--graph` for sharded CUDA graph replay. The single-device reference
uses eager execution in both runs. Omit both flags for Gloo. Each point warms up once, then reports the median
of three end-to-end times including planning. The distributed measurement
takes the slower rank for each trial. Peaks count allocated PyTorch tensor
bytes per device, excluding external allocations. The separate communication
replay measures only matching collective sizes and counts. It excludes
packing, computation and wait time due to load imbalance. The benchmark
checks physical trajectories against the single-device solver at the same
tier and step size, with absolute tolerance 1e-11. It does not test
convergence to the infinite hierarchy or distributed gradients.

To sweep the Drude bath approximation independently of the hierarchy depth,
use the Cartesian product of Padé orders and tiers. Add `--packed` to measure
the single-device Hermitian path against the same dense trajectory.

```bash
torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_scaling --orders 7 10 --tiers 5 7 --steps 6 --packed
```

Each order adds one Drude pole to the Padé poles. For these runs the output
spacing is capped at the reciprocal of the largest decay rate times the
tier, with a maximum of 0.005. Compare times within a row because different
rows can span different physical durations. Bath decomposition is outside
the timed region. The benchmark uses fixed RK4 and includes planning.
`fastest` identifies the lowest measured median among the paths tested.
`replay_to_sharded_ratio` compares isolated halo replay time with the full
distributed solve. Communication can overlap with computation, so this
ratio cannot measure time lost to communication. For GPU peaks add
`--cuda` and inspect `single_peak_bytes`, `packed_peak_bytes` and
`max_rank_peak_bytes`. The reference must fit on one device.

### Single-device CUDA coupling dispatch

For a static direct RK4 solve with at least 1024 hierarchy blocks on CUDA,
the runtime decodes the hierarchy in batches and prepares the local
generator without a process group. Dense and Hermitian storage use the
same operators. The decoder puts unused tier capacity first and reverses
lexicographic enumeration to preserve the existing checkpoint order.
Saved hierarchies can be continued across this dispatch boundary.

Inspect `result.plan.to_dict()` for `block_order="tier_then_mode"`,
`coupling_kernel` and `coupling_csr_bytes`. Eligible NVIDIA inference
uses `triton_csr` when Triton is installed and each block contains at most
1024 complex values across the batch. The plan includes the two directed
entries for each edge and a row-offset table per interaction. When these
arrays would exceed the planning budget, the runtime retains the
vectorized hierarchy and uses `torch_index_add`. This also preserves
higher derivatives for gradient-enabled single-device solves.
The budget is a storage lower bound and excludes temporary workspace.

### Sharded coupling dispatch

For NVIDIA CUDA with at least 1024 owned blocks and at most 1024 complex
entries per block (batch size times physical dimension squared), the solver
can use Triton for both inference and first derivatives. Each interaction
has its own compressed sparse row (CSR) representation. A masked tile spans
the batch and matrix axes, including mixed dimensions. The backward kernel
sums contributions to the complex edge weights and atomically accumulates
source gradients. Floating-point summation order can vary. Training with
deterministic algorithms enabled, larger blocks, small partitions and
environments without Triton retain the PyTorch coupling implementation.
Inspect `coupling_kernel` and `coupling_csr_bytes` on each rank.

Run `torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_mixed_training --cuda`
to compare two baths, two initial states and a (2, 3) system against CPU
autograd, with and without checkpoint replay. Omit `--cuda` for Gloo.

For eager evolution the initial halo is known from the replicated physical
input and the factorized bath vacuum. Each rank constructs it locally.
The plan subtracts this exchange from forward, backward and any replay of
the first interval. CUDA graph capture retains a uniform exchange schedule
because subsequent intervals start from evolved auxiliary blocks.

With automatic checkpoint selection the plan charges CSR storage once and
excludes edge-sized matrix gathers from the fused per-stage estimate.
The PyTorch path retains its own gather estimate. A smaller replay count
can therefore be appropriate for the same budget after switching kernels.

### Training at larger tier cutoffs

Run the following on one node with eight visible GPUs.

```bash
torchrun --standalone --nproc-per-node=8 -m examples.simulation.dqme_training_scaling --cuda --tiers 10 12 --steps 32
```

Append `--checkpoint` to replay all intervals. Without CUDA, use two
Gloo workers and omit the flags to check the small default case. The
example uses ten exponential modes and differentiates a population plus a
mean coherence with respect to the Hamiltonian bias, correlation amplitude
and decay offset. Central differences use the same grid and tier cutoff.
They check the discrete gradients, not convergence to the physical limit.

Each trial includes model construction, planning, the forward solve and
the first derivative. Timings use the maximum over ranks and the median
over measured trials after warm-up. Individual phase maxima can occur on
different ranks. The peak covers PyTorch allocations. The three halo
payloads sum bytes sent by all ranks in the forward, backward and replay
passes. These do not include protocol overhead. The separate round-trip
timing replays the actual split sizes without local computation. It does
not measure how much communication overlaps with the solver.

Backward reduces the physical loss seed to the vacuum owner. The final
parameter gradient still uses a group-wide sum. All ranks must participate.

## Choosing the hierarchy tier

For K bath exponentials, tier L retains all occupation vectors with sum at
most L, giving binomial(K + L, L) blocks including the physical density
matrix. Keep the bath fit and output grid fixed while testing this cutoff.

```python
solver = fq.dynamics.DQME(max_tier="auto", tolerance=1e-6, tier_limit=16)
result = fq.run(system, solver=solver, initial_state="0", times=times,
                outputs=fq.expectation(fq.Z(0)))
print(result.convergence)
if result.convergence.converged:
    tier = result.convergence.selected_tier
```

The defaults above start at tier 2 and usually increase by two. A slow
decrease (up to tenfold) still over 10,000 times the tolerance can trigger
a step of four if the extra tier pair at most doubles the block count
relative to a step of two and leaves room for another comparison.
The limit is included even if the final step is one. The measured change
always compares consecutive executed trials. Each starts from the same input.
Sharding raises the starting tier when needed to give each rank a block.
A comparison requires at least two feasible tiers. Planning estimates the
first trial. Execution checks the memory lower bound before each trial
and raises PlanningError when the budget is insufficient. Allow extra
space for solver work, gradients and a detached comparison trajectory.

The stopping test takes the maximum absolute change across all requested
expectations, times and batch elements. Without expectations it uses the
largest absolute entrywise change of the physical density matrices.
Choose sensitive observables. A conserved expectation can hide changes
in the rest of the state. Check time resolution, bath fit, integrator
accuracy and compression separately. The test estimates stability of the
sampled outputs and provides no rigorous error bound or gradient guarantee.
At the limit an unresolved search emits RuntimeWarning and returns the
last trajectory with `converged=False`. Gradients flow through the selected
fixed-tier solve only. Reuse that tier for a smooth optimization objective
and recheck convergence as parameters change.

Run `python -m examples.simulation.dqme_auto_tier` for a comparison with
tier 12. For two CPU ranks run
`torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_auto_tier --distributed`.


### Training and memory diagnostics

For static trainable inputs the search runs early probes under
`torch.no_grad()` without retaining hierarchy snapshots. Within ten times
the requested tolerance, the next trial keeps its graph to avoid a likely
replay. The cap always keeps the requested output. A probe that converges
early is rerun once with gradients and the requested checkpoint retention.
Driven models keep their usual execution to avoid repeated callbacks.

Inspect `result.convergence.history` for per-trial wall time in
`elapsed_seconds`, maximum absolute trace deviation in `trace_error`,
`gradient_free_probe` and `available_cuda_bytes`. The last value is a
pre-solve estimate from driver free memory plus unused allocator reserves
when known. It can be unavailable and cannot guarantee an allocation.
Shards collectively reject a known shortfall before propagation.
`replay_seconds` on the report is separate from the probe timings.
Use end-to-end measurements for comparisons including planning and backward.

Run the following from the repository root. Omit `--cuda` for CPU or Gloo.

```bash
python -m examples.simulation.dqme_tier_scaling --cuda
torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_tier_scaling --cuda
torchrun --standalone --nproc-per-node=4 -m examples.simulation.dqme_tier_scaling --cuda
```

The benchmark alternates auto and fixed tiers after warm-up. It reports
median forward plus backward time, the maximum allocated tensor bytes
per GPU and checks the gradient at the selected tier and the Z trajectory
against tier 12. The small workload measures search overhead and correctness.
