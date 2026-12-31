# Unified dynamics planning

A single stable root namespace, `fq.dynamics`, exposes DQME, BosonicBath,
decompose, DQMEPlan and DQMEResult. The first two records belong to Core.
The bath builder and propagation belong to Simulation. Runtime prepares the
request and returns an in-process plan holding live tensors.

`fq.plan(model, initial_state=..., times=..., outputs=..., options=...)`
accepts the optional integration method and solve tolerance for DQME only.
A DQME request requires both initial state and grid. Shots and
remote dispatch are outside this workflow. `fq.run(plan)` accepts a prepared
DQMEPlan without overrides and returns DQMEResult. A physical model alone
does not define a trajectory. Existing circuit inputs and serialized plan
schemas retain their meanings. Existing runtime.evolution.dqme callers share
the same planner and solver. No root solver-specific functions are added.

The public API snapshots track this addition on top of the runtime-input
signature. Prior circuit, synthesis and execution-input records remain intact.

## Native circuit evolution

The additive planning keyword `solver="circuit"` selects an ordered Pauli
product formula. The default `solver="direct"` preserves the existing
hierarchy path. The circuit path accepts `method="trotter"` (symmetric
second order) and ExecutionOptions.method selects statevector, density_matrix, mps or
tensor_network. Each interval has one conditional branch probability per
initial state. No physical measurements or shots are requested.

With circuit `density_matrix`, `final_encoded_density_matrix` holds the
conditional register after removing the ancilla. Only this mode accepts
`noise_model` for gate channels. With noise, `density_matrices` and observables
are trace-reference estimates that can violate Hermiticity or positivity.
Inspect `diagnostics()` before interpreting them. Readout rules are refused.

## Independent interactions and solver selection

`OpenQuantumSystem(hamiltonian=..., interactions=..., dimensions=...)`
describes a static system with one or more independent bosonic reservoirs.
Each `Interaction(operator=..., bath=...)` pairs one Hermitian operator with
a BosonicBath, ExponentialBath or DrudeLorentzBath. Equal poles in different interactions
are independent modes. Cross correlations are outside this contract.

Use `fq.plan(system, solver=fq.dynamics.DQME(max_tier=L, path="direct"), ...)`.
The solver owns the shared total tier and the execution path.
Each DrudeLorentzBath is decomposed separately.
Legacy DQME programs with all three physical inputs retain their string solver
selection. Mixed or incomplete calls are rejected. Result types are unchanged.

## Single interaction and one-call execution

OpenQuantumSystem accepts either coupling and bath together or an explicit
sequence of interactions. Both produce the same immutable interaction tuple.
DQME owns integrator and solve_tolerance. Existing plan keywords remain valid
when the corresponding solver field is unset. Duplicate settings are errors.

The new run overload takes an OpenQuantumSystem, solver, initial_state and
times. Optional outputs, options and noise_model go through the same planner.
Prepared plans remain sealed. Circuit requests reject solver and times.
The DQMEResult retains its plan for inspection and replay.

## Independent bath decomposition (supersedes the solver expansion option)

Remove the matsubara keyword on DQME and the drude_lorentz builder.
DrudeLorentzBath.decompose and dynamics.decompose prepare an ExponentialBath
before system construction. Each interaction owns its own expansion.
SampledCorrelation and SampledSpectrum supply data for Prony and AAA.
Explicit expansions retain their coefficients. A DrudeLorentzBath can also
be passed directly for the coordinated accuracy policy below.

## Ordered physical registers

Port the Register, RegisterIndex and spin product conventions from FlagQuantum
PR #1666 (e20ac0000) for OpenQuantumSystem. The additive root names are
Register, Sx, Sy and Sz. The first declared subsystem is most significant.
Single-site register operands resolve to element zero. Explicit indices are
required for larger registers. Initial occupations and post-run queries may
use register objects or names. Matrix inputs follow the declared basis.
This change does not introduce mixed-dimensional circuit execution.

## Physical states, ladders and trajectory diagnostics

Extend the stable register surface with states, boson, fermion, Sp and Sm.
Local descriptions defer dimension and device selection to simulation. Integer
mode operands retain native operator algebra. Register products use ordered
finite matrices for multiplication and reserve @ for disjoint supports.
Hermiticity is checked on the assembled expression. Jordan-Wigner strings
follow the ordered two-level sites. Entropy, purity and mutual information
use stored reduced states without rerunning evolution. This adds no solver,
circuit representation, fermionic bath or runtime execution mode.

## Shared open-system evolution

OpenQuantumSystem accepts static collapse_ops with amplitudes including the
square root of each rate. Lindblad handles systems without explicit memory
baths. Direct DQME adds the same Liouvillian to every hierarchy block.
TimeDependent pairs a Hermitian operator with a real scalar function of
absolute time. Stage-resolved RK4 is required for drives. Circuit DQME
rejects both extensions. DynamicsPlan and DynamicsResult expose the common
plan and trajectory contract while preserving the original DQME names.

## Checkpoints and two-time correlations

Direct evolution retains the final hierarchy by default. DQME can opt into
all output times or disable retention. HierarchyState carries physical time,
ordered dimensions and labels, bath mode partitions, coefficients, cutoff and
the complete tensor. In-memory continuation preserves autograd. Disk files
contain detached tensors and primitive metadata only. The caller supplies
the model again when restoring a file. Correlation applies a system operator
to each block before propagating the unnormalized complex response. Circuit
readout cannot supply the complete hierarchy and rejects these operations.

## Stationary open systems

dynamics.steadystate binds static OpenQuantumSystem models through the same
planning path as evolution. It solves a trace-constrained linear system on
all blocks, using the existing Lindblad and DQME generators. Dense solves
check numerical rank. Matrix-free GMRES reports uniqueness as unchecked.
SteadyStateResult exposes single-state queries and retains the complete
hierarchy for checkpoints, time evolution and stationary correlations.
Circuit execution and time-dependent Hamiltonians are outside this contract.

## Batched parameter scans and Hermitian hierarchy storage

dynamics.sweep binds a model factory at each parameter point and vectorizes
the static direct RK4 propagation of compatible points in bounded chunks.
The leading result axes are time and parameter point. Existing trajectories
remain accessible individually. The device is selected by ExecutionOptions.
DQME(compression="hermitian") stores real coordinates for Hermitian blocks
with real decay poles. General response operators use complex storage.
The physical trajectory and checkpoint interchange format stay complex.

Single-trajectory DQME can opt into cuda_graph=True to capture one static
inference interval with FlagQuantum's existing CUDA graph adapter. Each
replay stages the current state and duration and returns independent storage.
Parameter scans use vectorization separately from CUDA graph replay.

## Direct tensor trains and sharded hierarchies

DQME(compression="mps", max_bond=..., cutoff=...) contracts a total-tier
projected MPO against a tensor train over bath modes and the system. This
is distinct from the qubit circuit path. DQME(shard_hierarchy=True) uses
an active fq.distributed scope for disjoint ownership of a single trajectory.
The two options are separate static RK4 representations. They
return physical trajectories and execution diagnostics, without retaining
the full auxiliary history or silently switching to dense propagation.

Sharded eager RK4 supports first derivatives. Every rank must use matching
gradient flags and run backward on the same loss inside the original group.
The runtime combines gradients across shards. Rebuild the plan after each
parameter update. MPS compression and CUDA graph replay remain forward only.

For sharded eager training, opt into `gradient_checkpointing=True` on all
ranks to trade retained RK intermediates for one extra forward exchange
per stage during backward. The default is off. This option is independent
of saving a hierarchy for later continuation.

Sharded training also accepts `gradient_checkpointing="auto"`. Supply
`ExecutionOptions.memory_limit_bytes` per rank to select how many initial
intervals to recompute. With no budget it defaults to zero. Inspect
`checkpoint_intervals` for the agreed count. The budget estimate excludes
temporary workspace and does not impose an allocator limit.

The sharded Triton coupling path supports independent baths, batched
initial states, mixed dimensions and first derivatives within its tile
limit. Eager plans report `communication.initial_exchanges_avoided` for
the known vacuum boundary. CUDA graph replay remains forward only.

## Automatic total-tier selection

`DQME(max_tier="auto", tolerance=1e-6, tier_limit=16)` enables successive
absolute trajectory comparisons for direct evolution from a factorized
state. These tier-only settings apply when max_tier is explicitly set to auto.
Keep a fixed integer tier for circuit execution, checkpoint inputs,
steady states and sweeps. Integrator `solve_tolerance` remains independent.

`fq.plan` reports first-tier estimates and the search settings under
`tier_search` in the plan dictionary. `fq.run` returns the selected fixed
plan and a `result.convergence` report with `converged`, `selected_tier`,
`metric`, `tolerance` and `history`. Each entry records `tier`, `blocks`,
`minimum_bytes` and the maximum absolute `change` from the preceding
trial (None on the first trial). A limit reached without convergence
returns the last trajectory with a RuntimeWarning. Fixed plans return
`convergence=None`. See the DQME README for the metric and its limits.

Automatic search may skip one intermediate tier when changes decay slowly
far above tolerance. The plan summary reports the nominal and maximum step.
Trial diagnostics include `elapsed_seconds`, `trace_error`,
`available_cuda_bytes` and `gradient_free_probe`. The convergence report
adds optional `replay_seconds` for a selected probe repeated with gradients.
See `examples/simulation/dqme_tier_scaling.py` for a training benchmark.


## Coordinated accuracy for direct evolution

Omit `max_tier` and set `DQME(tolerance=1e-6)` to request automatic
hierarchy truncation and integration accuracy control. For raw DrudeLorentzBath
inputs this also selects a common Padé order. The default `order_limit` is
8 and the default `tier_limit` is 16. Supplying a prepared expansion keeps
its poles fixed. Fixed tiers and explicit `max_tier="auto"` retain their
existing behavior and require prepared coefficients.

The policy supports direct evolution with a factorized initial state.
Local static models default to Krylov exponential integration. Drives,
Hermitian packing and sharded execution select adaptive RK4. Use `integrator="runge-kutta"`
to select adaptive RK4 explicitly. `plan.to_dict()["accuracy"]` reports the settings for the
first candidate. `result.convergence.converged` covers all enabled checks.
Inspect `result.convergence.accuracy` for `automatic_baths` (zero-based),
`bath_order`, `bath_history`, `output_tolerance`, `bath_converged`,
`tier_converged`, `integration_converged`, `maximum_relative_defect` and
`solve_tolerance`. A supplied expansion has no automatic accuracy claim.
The DQME README gives the stopping rules and limitations.


With adaptive RK4, `result.rk4` and `result.convergence.accuracy.rk4`
expose accepted and rejected counts, summed absolute local error estimates,
the tolerance and per-output-interval statistics. Both the relative Krylov
defect and its solve tolerance are None in the accuracy report. The plan
dictionary reports `rk4_tolerance`. Fixed tiers and explicit tier-only
selection retain the existing RK4 step count.


## Runtime selection for fixed and adaptive DQME

Pass `fq.ExecutionOptions(method="auto")` to opt into collective planning
of eligible static direct trajectories in an initialized multi-rank group.
This now includes fixed tiers. All ranks must plan together with identical
inputs. Automatic group searches reevaluate the minimum supplied budget,
actual hierarchy size and halo bound at each tier and bath order. Replicated
trials still synchronize adaptive errors and convergence. Explicit sharding
remains pinned. `result.convergence.history` entries expose `sharded` and
`selection_reason`. Each `accuracy.bath_history` entry exposes its `tiers`
and `comparison_sharded` for the adjacent order. The plan dictionary
reports `selection_reason`, `dense_cap_bytes` and, for group decisions,
`distribution_estimate` and `distribution_semantics`. Local plans can
select Hermitian packing for real rates when dense storage exceeds budget.
Use `method="density_matrix"` for a local reference or explicitly request
`compression="hermitian"` or `shard_hierarchy=True` on the solver.
Sharded adaptive RK4 reports communication per attempt and synchronizes
the error, tier and bath comparisons within its active process group.

### Automatic sharding width

With `method="auto"`, static fixed-step RK4 on a single-node NCCL world
can assign the hierarchy to a prefix of the scope. The planner estimates
work from the number and size of density blocks, compares the halo traffic
bound with saved work and allows for reverse exchange when gradients are
needed. It tries smaller widths by halving the rank count down to two.
This is a heuristic. An explicit memory limit, adaptive time steps,
a proper caller subgroup or multiple nodes retain the full group when
sharding. Explicit `shard_hierarchy=True` always uses the full scope.

Every rank must still call planning, execution and backward together.
Ranks outside the selected prefix skip hierarchy storage and RK stages,
then participate in readout and gradient reductions. These processes
remain allocated to the job. The scope reuses worker groups across trials
and releases them on exit. Run backward before leaving the scope.

Inspect `result.plan.to_dict()["active_ranks"]` for the number of ranks
per trajectory (one for replicated trials). On sharded plans,
`world_size` reports the enclosing group size and `owns_hierarchy` tells
whether the current rank owns blocks. `selection_reason` is
`"limited_shard_width"` when the planner narrows the group. Tier searches
record the width of each trial in `result.convergence.history[i].active_ranks`.

### Automatic placement of two-level fermionic systems

Fixed-tier fermionic and mixed reservoirs support collective planning with
CUDA Graphs on NCCL. All ranks must supply the same model and options.

```python
with fq.distributed(device="cuda", backend="nccl"):
    plan = fq.plan(
        system,
        solver=fq.dynamics.DQME(max_tier=6, cuda_graph=True),
        initial_state={dot: 0},
        times=times,
        options=fq.ExecutionOptions(method="auto"),
    )
    info = plan.to_dict()
    result = fq.run(plan)
```

For single-node inference without an explicit memory limit, the planner
checks that all ranks can use the two-level Triton projection. It requires
more work to amortize eager communication or a two-rank split than a wider
graph replay. This heuristic targets repeated execution and does not time
the user's model. A replicated plan runs the full trajectory on every rank.
Use an ordinary single-device run to avoid allocating the other devices.

For four or more workers, the planner can place the first boundary at a
complete zero-occupation prefix. This reserves room for the vacuum rank's
remote inputs and leaves at least 70% of its equal share of owned rows.
The policy targets peak load and can increase aggregate transfer volume.

For parity-preserving multi-orbital systems of dimension 4, 8 or 16
with only fermionic reservoirs, automatic CUDA graph execution on four
to eight workers can instead align all cuts to complete occupation
prefixes. The planner groups rows by the first eight binary occupations.
It scores the maximum estimated local work and mean received rows,
counting each remote row once per receiving rank. A rank can own 65%
to 115% of the average number of rows. If no such partition exists,
the planner uses equal row counts. This heuristic can trade a larger
local state for lower peak communication or less work on the busiest rank.

Explicit sharding retains equal-sized partitions (up to one row).

Inspect `distribution_estimate` for `minimum_work_blocks`,
`two_level_projection` and `cuda_graph`. Automatic shards also report
`peak_send_bytes_per_stage`, `peak_receive_bytes_per_stage`,
`peak_rows_with_halo` and `peak_local_links`. These are separate maxima
over ranks after partitioning, so they need not occur on the same rank.

### Parity-preserving hierarchy evolution

Fixed-tier direct RK4 can store half of each auxiliary matrix for
fermionic and mixed reservoirs. In a binary occupation basis, group basis
vectors by the parity of their number of occupied sites. An auxiliary
block with even fermion occupation connects states of equal parity.
An odd block connects opposite sectors. This also applies to RK stages
and rows exchanged between ranks. Coherences within a sector, including
the hopping coherence between `|01>` and `|10>`, are retained exactly.

The planner checks for exact structural zeros in power-of-two dimensions.
The initial density, Hamiltonian and bosonic operators must preserve parity.
Each fermionic coupling must flip it. All ranks must qualify for sharded
execution. Gradients, drives, collapse operators, explicit memory limits,
continuation from a checkpoint, adaptive searches, full history and
unsupported layouts retain dense evolution.

For a double dot, the two registers label sites. For the Anderson impurity,
they label the two spin orbitals of one site. The illustrative exponential
coefficients below are independent inputs for each orbital.

```python
import flagquantum as fq

d = fq.dynamics
f = fq.fermion
a = fq.Register(1, name="a")
b = fq.Register(1, name="b")
na, nb = f.number(a), f.number(b)
hopping = f.create(a) * f.annihilate(b) + f.create(b) * f.annihilate(a)
double_dot = 0.25 * na - 0.1 * nb + 0.18 * hopping
anderson = -0.4 * (na + nb) + 0.8 * na * nb


def lead(site, frequency):
    bath = d.FermionicBath(
        eta_plus=[0.13 + 0.1 * frequency],
        eta_minus=[0.13 - 0.1 * frequency],
        gamma_plus=[0.8 - 1j * frequency],
        gamma_minus=[0.8 + 1j * frequency],
    )
    return d.Interaction(operator=f.annihilate(site), bath=bath)


for h in (double_dot, anderson):
    system = d.OpenQuantumSystem(
        registers=[a, b],
        hamiltonian=h,
        interactions=[lead(a, 0.3), lead(b, -0.3)],
    )
    plan = fq.plan(
        system,
        solver=d.DQME(max_tier=3),
        initial_state={a: 1, b: 0},
        times=[0.0, 0.01, 0.02, 0.03],
    )
    print(plan.to_dict()["state_encoding"], plan.state_bytes)
    print(fq.run(plan).density_matrices[-1])
```

Automatic placement accounts for the lower work per block when deciding
whether to shard. Explicit sharding still uses the entire process group.

The default final checkpoint is expanded back to the public tier order.
Physical density matrices, expectation values and checkpoint shapes are
unchanged. Use `store_hierarchy="none"` to avoid retaining a final checkpoint
when only the physical trajectory is needed. Sharded plans still only
return the physical trajectory.

For fermionic plans, `plan.to_dict()["state_encoding"]` reports
`"fermion_parity"` or `"dense"`. The `state_bytes` field counts one working
state, local to the rank for distributed execution. It excludes operator
tables, RK temporaries and expanded checkpoints. On sharded plans,
`halo_bytes` counts the received input buffer in the selected encoding,
`halo_block_bytes` counts one exchanged block and `halo_encoding`
identifies the payload layout.

For sharded parity evolution with Triton CSR and physical dimension 4, 8
or 16, the solver starts local coupling products while the halo is in
flight. It then computes remote products only for rows referenced by
each coupling. The sender lists, payload size and CSR edge order stay
unchanged. Up to four coupling pairs are prepared together, so temporary
storage can increase when most sources are local.

## Fermionic reservoirs in the direct hierarchy

Extend the DQME proposal with one Core record,
`fq.dynamics.FermionicBath(*, eta_plus, eta_minus, gamma_plus, gamma_minus)`.
The two channels describe the creation–annihilation and annihilation–creation
correlations in that order. Each uses a sum of exponentials with positive
real decay rates. Opposite channels have conjugate poles. Supply zeros
explicitly for missing residues. The caller controls fit accuracy and
physical validity. This record accepts precomputed decompositions.

Use a system annihilation operator for the interaction. The solver includes
its adjoint in the exchange Hamiltonian. Use an even system Hamiltonian,
an even initial density and even system operators for any bosonic interactions.
Register order fixes the system Jordan–Wigner convention. The direct hierarchy
uses a common total-tier cutoff across reservoirs. Fermionic occupations
are binary. The graded hierarchy checkpoint includes the statistics of each
interaction and cannot be interchanged with an ordinary bosonic checkpoint.
Existing bosonic checkpoint files remain readable. The root plan and run
signatures are unchanged.

See [the quantum dot example](../../examples/simulation/dqme_fermionic.py)
for a complete run. A pole pair adds two binary modes. A pure fermionic
model with K pole pairs has at most 4^K blocks, including the physical
density. At tier 2K all occupations are included. This eliminates tier
truncation error but leaves bath fitting and time integration errors.

The direct implementation uses the occupation form of
[Li et al., Eq. (20)](https://arxiv.org/pdf/2401.17255) with rescaled
auxiliary blocks. It supports single-device evolution, steady states,
parameter sweeps and differentiation. Any additional Markovian collapse
operators must be parity even. The caller is responsible for operator
parity. Fermionic hierarchies currently exclude correlation insertions,
circuit execution and hierarchy compression.

## Physical fermionic reservoirs

Add `fq.dynamics.LorentzianBath(coupling=..., bandwidth=..., temperature=...,
chemical_potential=..., center=...)` for a fermionic lead. The bandwidth is
the half width at half maximum, the coupling is the peak spectral density,
and the center defaults to the chemical potential. Use units with hbar and
kB equal to one. Pass the lead directly to a tolerance-controlled DQME solve
for automatic Padé order selection or call `bath.decompose("pade", order=4)`
or `bath.decompose("matsubara", order=8)` for explicit pole control.
Each thermal order adds a particle and a hole mode to the resonance pair.
For a supplied hybridization grid, `SampledFermionicSpectrum` fits the two
thermal spectra with AAA, or fits their Fourier integrals jointly with Prony.

The [finite-temperature example](../../examples/simulation/dqme_fermionic_lead.py)
uses a Lorentzian hybridization
`J(w) = coupling * bandwidth**2 / ((w - center)**2 + bandwidth**2)`.
The plus correlation integrates `J(w) f(w) exp(+i w t)` with measure
`dw/(2 pi)`. The minus correlation integrates `J(w) (1-f(w)) exp(-i w t)`
with the same measure. Here `f(w)` is the Fermi function at positive
temperature. The analytic pole conventions follow the
[fermionic environment formulas](https://qutip.readthedocs.io/en/qutip-5.4.x/guide/environments/fermionic.html).
Fixed analytic expansions retain parameter gradients.

For sampled data, provide the hybridization before thermal weighting.
Use a strictly increasing grid in energy units and choose a fit explicitly.

```python
w = torch.linspace(-80, 80, 1601, dtype=torch.float64)
source = fq.dynamics.SampledFermionicSpectrum(
    frequencies=w,
    values=0.3 * 0.8**2 / ((w + 0.1)**2 + 0.8**2),
    temperature=0.4,
    chemical_potential=0.2,
)
bath = source.decompose("aaa", tolerance=1e-5)
```

AAA checks both channels on the input grid. For a time-domain fit, use
`source.decompose("prony", times=grid, n_modes=5)` with uniformly spaced
nonnegative times. Here `n_modes` counts pole pairs. Refine the energy grid,
integration window and fit independently of the hierarchy cutoff. Sampled
fits require detached data. Neither decomposition provides a bound on the
final trajectory error.

For direct RK4 inference on CUDA, large eligible hierarchies reuse the
Triton CSR coupling kernel. Inspect `plan.to_dict()["coupling_kernel"]`.
Gradient runs retain the differentiable Torch accumulation path.

## Distributed fermionic and mixed hierarchies

Extend the existing static RK4 `shard_hierarchy=True` contract to paired
fermionic and mixed baths. A rank owns an interval of occupation prefixes.
Its halo contains only distinct remote sources needed by those rows. Signs
use the global fermionic order, independent of the partition. The existing
automatic placement policy can also select a distributed candidate. As for
bosonic shards, the result exposes physical trajectories on every rank and
does not retain full hierarchy checkpoints.

Run the [mixed-reservoir example](../../examples/simulation/dqme_fermionic_parallel.py)
with `torchrun --standalone --nproc-per-node=4 -m examples.simulation.dqme_fermionic_parallel`.
Add `--cuda` to select NCCL. Each process compares the reduced density and
the derivative of the final occupation with a local reference. For explicit
placement, the following call uses every rank in the scope.

```python
with fq.distributed(device="cuda", backend="nccl") as ctx:
    result = fq.run(
        system,
        solver=fq.dynamics.DQME(max_tier=5, shard_hierarchy=True),
        options=fq.ExecutionOptions(device=str(ctx.device)),
        initial_state={dot: 0},
        times=times,
        outputs=fq.expectation(fq.fermion.number(dot)),
    )
```

For automatic placement, omit `shard_hierarchy=True` and set
`method="auto"` in `ExecutionOptions`. Small hierarchies can run locally.
Use `result.plan.to_dict()["distributed"]` to inspect the selected path.
The explicit path requires at least one block per rank. For pure fermionic
systems increasing the tier beyond the number of binary modes cannot add
more blocks.

### Reusing fixed RK4 plans

Keep the plan alive to reuse the prepared generator across inference runs.
For NCCL, create and execute the plan inside the same distributed scope.

```python
with fq.distributed(device="cuda", backend="nccl") as ctx:
    plan = fq.plan(
        system,
        solver=fq.dynamics.DQME(max_tier=5, shard_hierarchy=True, cuda_graph=True),
        initial_state={dot: 0},
        times=times,
        outputs=fq.expectation(fq.fermion.number(dot)),
        options=fq.ExecutionOptions(device=str(ctx.device)),
    )
    first = fq.run(plan)
    second = fq.run(plan)
    torch.testing.assert_close(first.expectation(), second.expectation())
```

Each call starts from the specified initial state and returns a fresh
trajectory. Fixed static inference plans retain one prepared generator
and, if requested, a captured interval. Keep the same thread and CUDA
stream for reuse. Ranks agree on graph reuse before entering collectives.
A miss on any rank triggers a fresh warmup and capture on all ranks.
The warmup computes the first requested interval. Its result is consumed
once and only the graph is retained for replay. Consequently, for fixed
RK4 the first execution and graph reuse both exchange eight times per
output interval. `warmup_exchanges` is included in `exchanges` and
`exchanges_on_graph_reuse` counts the entire next solve.

Sharded parity evolution with Triton CSR and CUDA graphs fuses each
stage update with the required running sum. Each derivative still uses
a fresh exchange. The stage coefficients, substep count and precision
are unchanged. Fused arithmetic can change floating-point rounding.

Prepared numerical resources can stay resident while the plan is retained,
including through a result that references it. Distributed CUDA graphs are
released before their communication groups are destroyed. You can retain
the result and read its tensors after leaving `fq.distributed`. Execute
a sharded plan only in the scope that created it.

Rebuild the plan after changing model
parameters. Training, explicit memory limits, drives, compression, adaptive
search and tensors without version counters bypass the numerical cache.
Separate plans can share the CPU partition while a matching plan exists,
even when amplitudes differ. They do not share weighted operators.
