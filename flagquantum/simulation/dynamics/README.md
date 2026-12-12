# Dynamics numerics

| Package | Numerical responsibility |
| --- | --- |
| [`lindblad/`](lindblad/) | Continuous-time density-matrix evolution, the Liouvillian generator, and adjoint gradients |
| [`rydberg/`](rydberg/) | Rydberg Hamiltonian assembly and presence trajectories, with Lindblad evolution between presence events |
| [`ising/`](ising/) | Discrete Ising F/R actions, braiding, and sampling |

`problem.py` provides the shared problem types and normalization. `integrators/`
provides the shared time-integration methods.

Time integration policy and interval dispatch live in `integrators/__init__.py`.
The Runge-Kutta, Crank-Nicolson and Krylov numerical implementations live in
`torch/integrators/runge_kutta.py`, `torch/integrators/crank_nicolson.py` and
`torch/integrators/krylov.py`. Dispatch passes its current restart and substep policy
to the implementations; unsupported method names still fail at the same boundary.

Owns Lindblad generators, physical program numerical assembly and actions, problem validation, numerical integrators, density-matrix evolution and its adjoint. This is the numerical dynamics domain; other admitted evolution methods can join when implemented. Runtime evolution prepares requests and execution policy. Do not select resources, submit jobs or import Runtime.

Allowed dependencies: Core operator and measurement semantics plus tensor numerics.

The package-level Simulation exports resolve to the defining modules in this
directory, and Runtime Evolution composes user workflows. See the
[Simulation namespace cutover](../../../docs/development/migration/simulation-namespace-cutover.md)
for removed import paths and pickle identities.

## Ten-minute contributor path

1. Read the implementation matching the behavior under change and its existing test.
2. Make one focused change inside this domain, keeping published contracts unchanged.
3. From the repository root, run:

   ```sh
   python -m pytest tests/unit/test_structure_import_compatibility.py -q
   python tools/architecture/check_architecture.py
   ```

CPU tests establish behavior and fixture conformance; physical hardware and
distributed capacity require their separate evidence gates.

## Physical program evolution

`rydberg/model.py` assembles the numerical Hamiltonian from verified Core physical
records. `rydberg/presence.py` applies the existing presence segments and
continuations. `ising/braid.py` executes verified F/R actions and sampled
continuations. Core keeps program semantics and physical records; Runtime owns
planning, result assembly and trajectory lifecycle. These numerical modules
do not select resources or admit unsupported programs.

For a small change, begin with `tests/unit/test_rydberg_presence_actions.py` or
`tests/unit/test_ising_braid_actions.py`, then run the corresponding Runtime
scenario tests. These bounded CPU tests prove numerical and orchestration
semantics, without establishing hardware support or scalability.

Run `python -m examples.simulation.ising_braid_execution` for a bounded CPU
example using the public planning and execution path. Change an ordered source
action and inspect the corresponding probabilities before modifying a kernel.

## Problem normalization

`problem.py` owns request, matrix, physical-state and operator normalization.
Import private normalization helpers directly from that module. `lindblad/evolution.py`
consumes the helpers it actually uses and owns evolution composition; it does
not re-export unused private helpers for tests. Its seven declared public
exports keep their call interfaces and use their defining modules for pickle.

Run `tests/unit/test_lindblad_matrix_free_hamiltonian.py`,
`tests/unit/test_lindblad_vectorized_generator.py`,
`tests/unit/test_lindblad_batching_and_gradients.py` and
`tests/unit/test_lindblad_adjoint_gradient.py` when changing normalization.
These scenarios preserve the independent dense, stencil and adjoint references.

## Physical output contraction

`ising/braid.py` and `rydberg/presence.py` own their respective final observable
contractions, preserving the original Einstein index literals and real output.
Runtime still owns operator device placement, plan/replay policy and output
metadata. These numerical helpers do not construct circuits or choose resources.

## Torch implementation migration

Integration step implementations live under torch/integrators/. Existing
integrators module paths remain import adapters owned by Simulation. Their target
removal is the next approved breaking release, after downstream usage and release
migration policy have been checked. Shared interval dispatch remains the current
replacement boundary, including live restart and substep policy.
