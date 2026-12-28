# Unified dynamics planning

A single stable root namespace, `fq.dynamics`, exposes DQME, BosonicBath,
drude_lorentz, DQMEPlan and DQMEResult. The first two records belong to Core.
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
a BosonicBath or a DrudeLorentzBath. Equal poles in different interactions
are independent modes. Cross correlations are outside this contract.

Use `fq.plan(system, solver=fq.dynamics.DQME(max_tier=L, matsubara=M, path="direct"), ...)`.
The solver owns the shared total tier, the optional Drude expansion order and
the execution path. An explicit order is required for DrudeLorentzBath.
Legacy DQME programs with all three physical inputs retain their string solver
selection. Mixed or incomplete calls are rejected. Result types are unchanged.
