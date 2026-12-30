# Simulation

Numerical algorithms for quantum state evolution, observables, noise, and
differentiation. The design goal is a shared numerical foundation whose
precision and approximation behavior remain explicit across execution paths.

Simulation consumes Core semantics. It does not choose devices, schedule ranks,
submit jobs, authorize fallbacks, or construct public execution evidence.
Runtime owns those decisions and calls the appropriate numerical primitives.

## Choose the numerical owner

| Work | Entry point |
| --- | --- |
| Dense gates, sampling, and adjoints | [statevector/](statevector/README.md) |
| MPS updates, factorization, and truncation | [mps/](mps/README.md) |
| Contraction, slicing, and pullbacks | [tensor_network/](tensor_network/README.md) |
| Exact noisy evolution | [density_matrix.py](density_matrix/) |
| Continuous-time Lindblad evolution | [dynamics/lindblad/evolution.py](dynamics/lindblad/evolution.py) |
| Clifford sampling beyond an amplitude store | [stabilizer/](stabilizer/README.md) |
| Classical XOR lookup values and checked target erasure | [classical_lookup.py](classical/lookup/lookup.py) |
| Classical register binding, output collection and scalar/array integer bounds | [classical_registers.py](classical/components/registers.py), [integer_values.py](classical/arithmetic/integer_values.py) |
| Classical integer arithmetic value models | [classical_addition.py](classical/arithmetic/addition.py), [classical_subtraction.py](classical/arithmetic/subtraction.py), [classical_negation.py](classical/arithmetic/negation.py) |
| Comparison predicates, controlled flag updates and checked half erasure | [classical_comparison.py](classical/arithmetic/comparison.py), [classical_greater_comparison.py](classical/arithmetic/greater_comparison.py), [classical_half_comparison.py](classical/arithmetic/half_comparison.py) |
| Checked signed truncation and sorted duplicate value callbacks | [classical_signed_truncation.py](classical/arithmetic/signed_truncation.py), [classical_sorted_duplicates.py](classical/arithmetic/sorted_duplicates.py) |
| Classical multiply-accumulate and checked square erasure | [classical_product_accumulation.py](classical/arithmetic/product_accumulation.py), [classical_square.py](classical/arithmetic/square.py) |
| Classical modular residue arithmetic and controlled value semantics | [classical_modular_addition.py](classical/arithmetic/modular_addition.py), [classical_modular_subtraction.py](classical/arithmetic/modular_subtraction.py) |
| Classical modular negation, constant addition and scaled accumulation | [classical_modular_negation.py](classical/arithmetic/modular_negation.py), [classical_modular_constant_addition.py](classical/arithmetic/modular_constant_addition.py), [classical_modular_scaled_addition.py](classical/arithmetic/modular_scaled_addition.py) |
| Classical modular multiplication and Montgomery history | [classical_modular_multiplication.py](classical/arithmetic/modular_multiplication.py), [classical_montgomery_multiplication.py](classical/arithmetic/montgomery_multiplication.py) |
| Scalar/array integer value codecs and bit-array Montgomery windows | [integer_encoding.py](encoding/integer_encoding.py), [classical_montgomery_window.py](classical/arithmetic/montgomery_window.py) |
| Shared scalar array vectorization, bit values and ones' complement codecs | [value_encoding.py](encoding/value_encoding.py), [bit_encoding.py](encoding/bit_encoding.py), [ones_complement_encoding.py](encoding/ones_complement_encoding.py) |
| Numerical symbolic parameter dispatch and object protocol | [Core value_parameters.py](../core/value_parameters.py) |
| Fixed-point stored integer encoding and fractional scale | [fixed_point_encoding.py](encoding/fixed_point_encoding.py) |
| Bounded unsigned domains, validation and scalar/array codecs | [bounded_integer_values.py](classical/arithmetic/bounded_integer_values.py), [bounded_integer_encoding.py](encoding/bounded_integer_encoding.py) |
| Montgomery numerical representation, domain, product and inverse | [montgomery_values.py](classical/arithmetic/montgomery_values.py) |
| Reusable arithmetic and precision | [numerics/](numerics/README.md) |
| Optional JAX kernels | [jax/](numerics/README.md) |

For a typical local change, run the matching suite from the repository root:

```bash
python -m pytest tests/test_native_circuit.py -q
python -m pytest tests/test_mps.py -q
python -m pytest tests/test_tensor_network.py -q
python -m pytest tests/test_noise.py -q
python -m pytest tests/unit/test_density_matrix_execution_capability.py -q
python -m pytest tests/unit/test_dynamic_density_matrix.py -q
python -m pytest tests/team/simulation/test_stabilizer_engine.py -q
```

Choose the suite for the affected representation, then broaden by the
[testing policy](../../docs/development/TESTING.md). Verify values and gradients
against independent references; truncation and emulated precision need their
own error envelope. Local numerical changes must not introduce a dependency on
Runtime orchestration.

For scalar encodings and their reversible conversion consumer, run
`python -m examples.algorithms.classical_signed_values`. The
[scalar encoding guide](../../docs/development/SCALAR_VALUE_ENCODINGS.md) explains
bit order, value-versus-gate ownership, source diagnostic differences and the
separate model and emitted resource columns.
`python -m examples.algorithms.classical_fixed_point_values` demonstrates the
[fixed-point stored integer slice](../../docs/development/FIXED_POINT_VALUE_ENCODING.md)
and its existing coherent phase-gradient consumer without a real quantization
dependency.
`python -m examples.algorithms.classical_bounded_integer_values` constructs valid
bounded addresses and executes existing measured Pauli SELECT. The
[bounded integer guide](../../docs/development/BOUNDED_INTEGER_VALUES.md) explains
the separate numerical validation, quantum padding and work ownership rules.
The [numerical symbolic parameter guide](../../docs/development/NUMERICAL_SYMBOLIC_PARAMETERS.md)
explains the shared predicate used by integer, bounded, fixed-point and Montgomery
values. An integer subclass's symbolic callback must not be bypassed by a numeric
fast path; concrete execution still works when optional Sympy is absent.
`python -m examples.algorithms.classical_comparison_values` connects native
[comparison values](../../docs/development/CLASSICAL_COMPARISON_VALUES.md) to the
existing measured equality operation. Numerical target rules, quantum work and
known source interface conflicts remain separate.
`python -m examples.algorithms.classical_truncation_and_duplicates` exercises the
[truncation and duplicate numerical slice](../../docs/development/CLASSICAL_TRUNCATION_AND_DUPLICATES.md)
with existing sign-copy and measured duplicate operations. The guide records
ndarray mutation, raw negative zero, retained IR capacity and the original
controlled-callback discrepancy.

## One instruction, one dense operator

Every torch engine in this directory reaches
[`gate_matrix.py`](gate_matrix.py) for the dense operator of one instruction, so
that function is where an instruction with no dense operator is refused. It
refuses by category and names the repair, because the alternative is a dictionary
key: `barrier`, `measure`, `reset`, a misspelled gate, and a channel whose
declared parameters were never turned into Kraus operators all used to escape as
`KeyError: 'barrier'`, and a carried matrix of the wrong size escaped from
`reshape` naming no instruction at all.

| Instruction | Refusal |
| --- | --- |
| A unitary opcode the operator registry declares | The operator is returned |
| An instruction carrying its own dense operator | That operator is returned, whatever the opcode is called |
| A declared channel, with or without its Kraus operators | `CapabilityError` naming the operators it carries, or the declared parameters that still have to become operators |
| An opcode the registry does not declare | `CapabilityError` saying a misspelled gate and a directive both arrive here |
| A carried value that is not a dense operator of the instruction's size | `ValidationError`, or `TypeError` when it is not a matrix type at all |

Refusal is not new policy: [engineering decision principle 9](../../AGENTS.md)
requires unsupported capabilities to fail at the earliest knowable stage, and
`contracts/errors-module-boundary-v1-candidate.json` already declares these
categories. A directive is still not executed by any engine here — engine
selection, and the `barrier` directive in particular, is Runtime's decision, not
this directory's. What this directory owns is saying so clearly instead of
raising a key error.

## Exact density-matrix execution

`density_matrix_from_ir` executes a circuit as a dense `2**n` by `2**n` square
matrix, so a channel acts on the state exactly instead of being sampled. It is
the small-system correctness oracle: the representation is exact and the cost is
`4**n`, measured here up to 13 wires, where one `complex128` state is about
1.07 GB. Nothing above that is claimed, and readout has a lower ceiling than
storage — probabilities over more than 8 wires are refused until
`max_marginal_wires` is raised explicitly.

Wire 0 is the highest-order index, so `expand_operator` of a one-wire gate on
wire 0 of two wires is that gate tensored with the identity on the right, not the
identity on the left. `mode="density_matrix"` selects the route and `mode="auto"`
selects it exactly when the program carries a channel instruction;
`mode="statevector"` and `mode="mps"` refuse such a program by name instead of
approximating it. `Circuit.density_matrix()` reads a program with neither a
channel nor a dynamic instruction off its statevector as an outer product and
routes any other program through `density_matrix_from_ir`, because an outer
product is rank one and cannot be the mixed state a channel or an unread
measurement produces.

The engine is device-generic `torch`: it takes the operands' own device and
precision, and asks the kernel catalog once per product whether a fused batched
complex matmul is declared for that device and precision. On CPU, and at every
precision the catalog does not declare, the reference `torch.bmm` route runs and
the route taken is counted rather than assumed. The density matrix is not
sharded; no rank partitions it. `memory_limit_bytes` is recorded into the noisy
plan and is not enforced on this route, so a dense state larger than a declared
limit still executes.

A dynamic program — a mid-circuit measurement, a reset, or a classically
conditioned instruction — executes here too, and executes exactly. The route
keeps one dense density matrix per classical record. A measurement whose
recorded bit no instruction reads is the non-selective channel
`P0 . P0 + P1 . P1`, so it dephases in place and costs no second branch; a
measurement somebody reads splits the branch in two, one per outcome, and the
outcome is written into that branch's record. A condition is a gate on exactly
the branches its clause selects, and a `reset` is the trace-preserving channel
`{P0, P1 X}`, which returns the wire to `|0>` without inventing a record. The
returned matrix is the sum of the branches, which is what a reader who never sees
the classical register holds, and its trace is one. A branch whose trace is
exactly zero cannot occur and is dropped rather than carried as a zero.

This is the exact answer `fq.experimental.dynamic.run_dynamic(..., shots=...)` is
a sampled estimate of. It is reached through `DynamicCircuit.density_matrix()`;
`fq.run` and `DynamicCircuit.state()` still refuse a dynamic program by name,
because one state is not the mixture a dynamic program produces and substituting
one branch for the sum would be a silent answer.

The route carries an exact autograd graph. `d<Z(0)>/dtheta` for `RY(theta)` on
`|0>` is `-sin(theta)`: `complex128` reproduces it exactly and the default
`complex64` lands about `1e-8` away. `examples/simulation/density_matrix_execution.py` is
the ten-minute path through the gate and channel part of the above, and
`examples/simulation/dynamic_density_matrix.py` is the ten-minute path through the dynamic
part.

```bash
python -m examples.simulation.density_matrix_execution
python -m examples.simulation.dynamic_density_matrix
```

## Continuous-time open-system evolution

`flagquantum.simulation.evolve_density_matrix` integrates the Lindblad master
equation on an explicit, strictly increasing output grid. Collapse entries pair
an operator with a physical rate; the named `amplitude_damping` operator is
`sqrt(rate) * |0><1|`, so its rate is never confused with the dimensionless
probability accepted by the instruction-level noise channel.

The integrator is selectable with `method`, and the choice is validated rather
than silently replaced: `runge-kutta` (the default), `crank-nicolson` and
`krylov-exponential`. The two order-`p` schemes take two substeps per output
interval and report that order; the exponential scheme takes each interval whole
because the exponential of a time-independent generator is exact on the grid, so
it reports no order and `solve_tolerance` sets its accuracy instead. Results report the actual method, order, maximum internal
step, precision, basis populations, requested observables, maximum trace drift,
and whether populations stayed within the documented tolerance (`1e-9` for
complex128 and `2e-5` for complex64). Density matrices are returned only when
requested. `plan_density_matrix_evolution` validates the identical request and
reports dimensions and retained-trajectory memory without evolving it.

The issue #234 reference problem can be run directly:

```bash
python -m examples.simulation.lindblad_evolution
```

The minimal SDK call is:

```python
import torch
import flagquantum as fq
import flagquantum.runtime.evolution as fql

result = fql.run(
    0.5 * fq.X(0) + 0.1 * fq.Z(0),
    "1",
    torch.linspace(0.0, 8.0, 161),
    collapse_operators=[fql.amplitude_damping(rate=0.1, qubit=0)],
    outputs=fq.expectation(fq.Z(0), name="z"),
)

print(result.populations.shape)          # torch.Size([161, 2])
print(result.expectation("z")[-1])
print(result.maximum_trace_drift)
print(result.population_bounded)
```

For an inspectable or cross-process workflow, serialize the sealed plan and run
the restored request without semantic overrides:

```python
plan = fql.plan(
    0.5 * fq.X(0) + 0.1 * fq.Z(0),
    "1",
    torch.linspace(0.0, 8.0, 161),
    collapse_operators=[fql.amplitude_damping(rate=0.1, qubit=0)],
    outputs=fq.expectation(fq.Z(0), name="z"),
)
restored = fql.LindbladPlan.from_json(plan.to_json())
result = fql.run(restored)
assert result.plan is restored
```

Set `return_density_matrices=True` when the complete density trajectory is
needed. Otherwise it is omitted from the returned result.

### Finite mixed-dimension spaces

The same Lindblad path accepts explicit ordered subsystem dimensions. For
example, a three-level leakage model uses a three-component vector directly:

```python
import torch
import flagquantum.runtime.evolution as fql

transition = torch.zeros((3, 3), dtype=torch.complex128)
transition[1, 2] = transition[2, 1] = 0.7
plan = fql.plan(
    transition, [0.0, 1.0, 0.0],
    torch.linspace(0.0, 0.5, 51, dtype=torch.float64),
    dimensions=(3,),
)
result = fql.run(plan)
print(plan.dimensions, result.populations.shape)  # (3,), torch.Size([51, 3])
```

Subsystem 0 is most significant: for `(2, 3)`, `|spin=1, occupation=0>` is
flat index 3. A four-level subsystem `(4,)` is distinct from two qubits `(2, 2)`;
the ordered dimensions enter the sealed plan identity. No padding occurs.
Non-qubit spaces require full numeric states and full operator matrices or
explicitly truncated boson operators as described below. Pauli
inputs, bitstrings, named qubit collapse operators, and `fq.expectation`'s
qubit-only observable forms are refused for these spaces. Dense observable
matrices can be supplied through the existing low-level
`evolve_density_matrix(..., n_qubits=None, dimensions=..., observables=...)`
interface. Supplying `n_qubits` together with `dimensions` is legal only when
every declared subsystem is a qubit and the counts agree.

Run both a three-level leakage model with a coupling gradient and a spin-mode
exchange model built from the existing boson matrices:

```bash
python -m examples.simulation.mixed_dimension_dynamics
```

All three integrators, initial-state batching, the existing `EvolutionResult`,
and initial-density adjoints are reused. Population axes are `(time, D)` or
`(time, batch, D)`; retained density axes append `(D, D)` instead. A square
`(D, D)` initial input still means one density matrix. The new non-qubit plans
use schema 1.4; qubit plans keep their 1.3 payload and identity, including when
their dimensions are explicitly supplied. `plan.n_qubits` raises
`CapabilityError` for a non-qubit space; inspect `plan.dimensions` instead.
Live plans preserve autograd; JSON contains values, so restored plans requesting
gradients retain the existing `gradients_not_available` refusal at execution.

This slice is static, CPU-only, and finite-dimensional. Fock truncation is an
explicit modeling approximation, distinct from integration error. The tests
separate time-grid refinement from truncation in a fixed excitation sector;
that sector does not establish convergence for an arbitrary oscillator state.
A dense matrix made with the boson algebra is not a photonic backend. Native
fusion models, continuously varying controls, qudit gates inside Lindblad evolution,
and GPU/distributed dynamics remain future work under
[proposal 078](../../docs/development/API_CHANGE_PROPOSAL_078_MIXED_DIMENSION_STATE_SPACES.md).

### Ordered explicit bases

The same plan/run and numerical core accept basis_labels instead of dimensions.
Labels name an ordered finite orthonormal matrix basis; they do not imply tensor
factors, even at dimensions two or four. The caller owns physical sectors,
embeddings and basis conventions. The internal ExplicitBasisSpace value lives
beside ProductStateSpace in Core and adds no program IR, registry or solver.

```python
import torch
import flagquantum.runtime.evolution as fql

labels = ((0, 1), (1, 0))
exchange = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.complex128)
p = fql.plan(0.7 * exchange, [1., 0.], [0., 0.5], basis_labels=labels,
             method="krylov-exponential")
r = fql.run(p)
assert p.basis_labels is not None
print(f"Transfer: {r.populations[-1, p.basis_labels.index((1, 0))].item():.8f}")
```

Expected: `Transfer: 0.11757891`. Run
`python -m examples.simulation.constrained_basis_reference` for a gradient and a declared
Ising convention through the same existing numerical path.

basis_labels is mutually exclusive with explicit dimensions or n_qubits.
Qubit-only inputs remain refused. Direct boson operators need product dimensions;
a labelled model explicitly materializes and validates its reduced matrices.
The existing low-level observables mapping accepts full numeric matrices;
fq.expectation remains qubit-only.

Labelled static and scheduled plans use 1.6, retain request labels and an exactly
revalidated decision copy, and report a null n_wires field without product dimensions.
plan.n_qubits and plan.dimensions raise CapabilityError for this path; inspect
plan.basis_labels and plan.dimension. Existing 1.3/1.4/1.5 requests, identities,
fields and numerical trajectories are preserved. JSON stores numerical values
and ordered labels; gradient-required restored plans refuse the missing graph.
EvolutionResult and its population/density/batch axes are unchanged. Retain the
plan JSON alongside a stored result dictionary to interpret its matrix axes.

The new tests independently compare a vacuum-plus-one-photon model with its
ambient two-mode space, retaining loss states. They also check all three
methods, label permutations, control gradients, batches, optimizer updates,
strict replay/refusals and initial-density adjoints. A sector projection must be
validated against the full generator, including dissipative terms, rather than
silently dropping leakage. No native fusion rules or braiding API is implied.

A default two-state dissipative example also reproduces the old Krylov graph
conditioning limit on both product and labelled inputs: complex128 autograd
versus a dense discrete-map reference differs by about 7.15e-9 (CN) or 3.82e-8
(exponential), while the initial-density adjoint matches that reference below
5e-16. Complex64 CN's graph difference is about 4.49e-5 on the same fixture.
These measurements are not portable accuracy guarantees. The test retains the
original independent-adjoint budgets, 1e-9 and 2e-5, and checks graph parity
against the existing product path separately. No numerical kernel or tolerance
was changed to certify a stronger autograd bound.

### Consuming existing boson operators

Pass a `BosonOperator` directly as the Hamiltonian or as the operator in an
existing `(operator, rate)` collapse pair. Explicit `dimensions=` is required,
even for two-level modes: mode `k` is subsystem `k`, and any untouched subsystem
is an identity factor. The Simulation boundary calls the existing
`BosonOperator.to_matrix(dict(enumerate(dimensions)))`; the algebra, normal
ordering, finite truncation semantics, and `DEFAULT_DENSE_MATRIX_BYTES` ceiling
are reused. Missing mode dimensions and non-Hermitian Hamiltonians are refused
before integration.

```python
import math
import torch
import flagquantum.runtime.evolution as fql
from flagquantum.core.operators.boson import annihilate, create

hamiltonian = 0.7 * (create(0) * annihilate(1) + create(1) * annihilate(0))
initial = torch.zeros(9, dtype=torch.complex128)
initial[4] = 1  # |1, 1>, subsystem 0 most significant.
result = fql.run(
    hamiltonian, initial, [0.0, math.pi / (4 * 0.7)],
    dimensions=(3, 3), method="krylov-exponential",
)
print(result.populations[-1, [2, 6]])  # P(0, 2) = P(2, 0) = 0.5
```

Run `python -m examples.simulation.boson_interference` for the same two-mode interference
with independent loss on each mode, plan serialization, and unconditional output
probabilities. Three levels per mode contain the complete two-excitation sector;
two levels cannot represent bunching. Agreement at larger cutoffs checks this
sector only, not arbitrary driven oscillator convergence.

The low-level `evolve_density_matrix(..., observables={"n": number(0)},
dimensions=(3,))` input mapping also accepts boson operators. `fq.expectation`
continues to require its existing qubit observable type. The plan stores the
same normalized dense matrices as an explicitly materialized request, with the
same identity and existing schema 1.3/1.4. No new serializer or solver is used.
Initial-state batches, live initial-state autograd, and initial-density adjoints
reuse their existing paths. The algebra's coefficients remain numeric constants;
for a trainable coupling, multiply its materialized matrix by a live tensor as
in `examples/simulation/mixed_dimension_dynamics.py`. Direct symbolic/tensor coefficient
binding remains a separate M1 gate. This bounded CPU consumer is not a bosonic
or photonic backend, a Gaussian simulator, or a new circuit operation.

### Static operator coefficients

The existing Hamiltonian term list accepts static full-space operator entries:
`[{"operator": full_space_operator, "coefficient": bound_scalar}, ...]`.
Each operator is a full-space numeric matrix or existing `BosonOperator`;
qubit selectors and Pauli descriptors cannot be mixed into these entries. A
boson operator still requires explicit mode dimensions and the existing byte
ceiling. The total Hamiltonian, rather than each term separately, must be
Hermitian. Coefficients are finite numeric scalars or zero-dimensional PyTorch
tensors; live tensors must retain their graph through normalization and planning.

Bind a named coefficient with the existing `Parameter.bind(values)` or
`ParameterExpression.bind(values)` before passing the terms. No second binding
function, parameter registry, or symbolic algebra is introduced. Unbound names,
non-scalar coefficients, invalid matrices, and non-finite values fail during
planning. This is a static Hamiltonian; a coefficient vector is not a time grid.
The existing Pauli descriptor path remains matrix-free and keeps its numeric
coefficient behavior; this extension does not claim trainable Pauli-sum terms.

These entries reuse current dense normalization, sealed plans,
Liouvillian, integrators, and result/gradient paths. A bound term list and its
explicitly assembled dense Hamiltonian seal the same payload and identity.
Plan schemas stay 1.3 for qubits and 1.4 for non-qubit spaces. JSON restores
values rather than an autograd graph. No Stable Core export or signature changes,
and no widening of `BosonTerm.coefficient`, are required. `tests/unit/test_lindblad_operator_coefficients.py` covers independent gradients,
a real optimizer update, dense/plan equivalence, batching, complex conjugate
coefficient pairs, and unsupported inputs before integration.

```python
import torch
import flagquantum as fq
import flagquantum.runtime.evolution as fql
from flagquantum.core.operators.boson import annihilate, create

symbol = fq.Parameter("coupling")
coupling = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
exchange = create(0) * annihilate(1) + create(1) * annihilate(0)
terms = [{"operator": exchange, "coefficient": symbol.bind({"coupling": coupling})}]
result = fql.run(
    terms, [0., 0., 0., 1., 0., 0.], [0., 0.5],
    dimensions=(2, 3), method="krylov-exponential",
    options=fq.ExecutionOptions(require_gradients=True),
)
(derivative,) = torch.autograd.grad(result.populations[-1, 1], coupling)
print(f"Coupling derivative: {derivative.item():.8f}")  # 0.32210884
```

Run `python -m examples.training.train_boson_coupling` for an actual Adam optimization
using the same binding, plan/run, and autograd path. The algebra's canonical
coefficients stay numeric; trainable values belong to the existing Hamiltonian
request entries. Rebuild the bound terms and plan after each optimizer step.
A live plan keeps its current tensor graph, rather than acting as a reusable
optimizer closure.

### Piecewise-constant controls on the same dynamics path

Approved [proposal 073](../../docs/development/API_CHANGE_PROPOSAL_073_EVOLUTION_SCHEDULE.md)
adds `parameter_values=` to the existing plan, run and initial-density-adjoint
entry points. Supply one complete parameter mapping per interval of `times`.
Each operator stays fixed; Core binds its scalar coefficient on
`[times[k], times[k+1])`. Every initial-state batch member shares those controls.
All three integrators use the same trajectory loop and frozen interval generator.

```python
import torch
import flagquantum as fq
import flagquantum.runtime.evolution as fql

drive = fq.Parameter("drive")
omega = torch.tensor([1., 3., 7.], dtype=torch.float64, requires_grad=True)
transition = torch.zeros((3, 3), dtype=torch.complex128)
transition[1, 2] = transition[2, 1] = 1
plan = fql.plan(
    [{"operator": transition, "coefficient": .5 * drive}],
    [0., 1., 0.], [0., .1, .3, .35], dimensions=(3,),
    parameter_values=[{"drive": value} for value in omega.unbind()],
    method="krylov-exponential",
    options=fq.ExecutionOptions(require_gradients=True),
)
result = fql.run(plan)
(gradient,) = torch.autograd.grad(result.populations[-1, 2], omega)
print(f"Final level-2 probability: {result.populations[-1, 2].item():.8f}")
print([round(value, 8) for value in gradient.tolist()])
# Final level-2 probability: 0.25121448
# [0.04337116, 0.08674232, 0.02168558]
```

Run `python -m examples.training.train_piecewise_drive` for an actual optimizer update.
Rebind and rebuild after each update. Scheduled plans use version 1.5 and store
ordered numerical Hamiltonians; static qubit 1.3 and finite-product 1.4 plans
keep their contents and identities. JSON stores values rather than graphs, so
restored plans requesting gradients fail at execution as before.

The control grid is also the output grid and must have at least two times.
Missing, unused, duplicate-normalized or non-scalar bindings are refused before
integration, and every total Hamiltonian must be Hermitian. Bind conjugate pairs
explicitly for complex coefficients. The initial-density adjoint reverses the
matching generators and keeps no control graph; it does not return control
gradients. Use autograd through `run` for those derivatives.

Fixed dense/BosonOperator terms are supported. Callable/interpolated controls,
scheduled Pauli descriptors, time-dependent collapse rates, differentiable time
boundaries, moving atoms and hardware pulses are outside this contract. Fock
truncation and time-grid approximation errors are separate. Krylov's local
defect target is not a global state-error guarantee; the refinement test budgets
the projected-exponential numerical floor independently. Interval matrices cost
an additional `N*D*D*element_bytes`; `trajectory_bytes` counts density history only.

Exactly closed Krylov spaces need sensitivity in directions absent from their
forward basis. This includes a zero drive before a later nonzero pulse. GMRES
uses its own adjoint solve for the residual correction; the exponential uses
its own action on an augmented vector of size `n+m`, with a Torch VJP of the
existing linear action. Forward value bits are preserved. These closure
corrections support first-order reverse-mode differentiation; requesting higher
orders raises rather than returning an uncertified Hessian. Their backward
solve can also fail if the same Krylov budget cannot reach its tolerance.
The independently measured non-closed solve/gradient conditioning limits above
remain applicable. `tests/unit/test_matrix_free_closed_subspace_gradients.py`
compares the corrections to dense Torch derivatives without changing the
existing solver regressions.


### Differentiating the initial state without retaining the sweep

`fql.adjoint_gradient` returns the gradient of a scalar cost with respect to the
initial density matrix, propagated by the adjoint equation on the same grid with
the same scheme. Its reason to exist is retention rather than speed: the forward
sweep runs under `torch.no_grad()`, so the only thing the reverse pass holds is
the trajectory the forward pass already returned, and
`tests/unit/test_lindblad_adjoint_gradient.py` measures that as 0 retained
tensors against 180 for the recorded forward graph of the same fixture, at the
same cost and the same step. `torch.autograd` through `fql.run` remains the route
to use when the gradient is with respect to the Hamiltonian or a gate parameter.

```python
import torch
import flagquantum as fq
import flagquantum.runtime.evolution as fql

gradient = fql.adjoint_gradient(
    0.5 * fq.X(0) + 0.1 * fq.Z(0),
    [[1.0, 0.0], [0.0, 0.0]],
    torch.linspace(0.0, 1.0, 5, dtype=torch.float64),
    lambda trajectory: torch.real(trajectory[-1, 1, 1]),
    collapse_operators=[fql.amplitude_damping(rate=0.1, qubit=0)],
)
print(gradient.shape)                    # torch.Size([2, 2])
```

`cost` reads the whole trajectory -- one density matrix per time, stacked along a
leading axis -- and must return a scalar. `options.require_gradients` is refused,
because the route deliberately produces no differentiable trajectory to honour
it; use `run` when that is what is wanted.

The cotangent is the exact transpose of the discretized scheme the caller named,
which is verified against that scheme's dense transpose and by the pairing
identity between the generator and its Hilbert--Schmidt adjoint. One property of
the forward path is disclosed here rather than repaired: at the base point where
the two routes differ most, the adjoint route agrees with the dense transpose of
the scheme it was given to roundoff, while autograd's backward pass through the
matrix-free solve is `3.5e-06` (Crank--Nicolson) and `1.7e-05`
(krylov-exponential) from a five-point stencil of that same scheme. That is a
measured statement about the current matrix-free backward pass at one base
point, not a general accuracy claim about either route: the explicit scheme,
which takes no solve, is at roundoff on both, and at a second base point all
three agree to `2.5e-14`.

## Clifford sampling beyond an amplitude store

`flagquantum.simulation.stabilizer.sample_stabilizer` samples
computational-basis outcomes from a Clifford circuit through Pauli stabilizer
tracking, whose storage grows with the qubit count squared instead of
exponentially. A thousand-qubit GHZ chain is a normal input for it and an
unrepresentable one for every engine in this directory.

```bash
pip install 'flagquantum[stim]'
python -m examples.simulation.stabilizer_sampling
```

```python
import flagquantum as fq
from flagquantum.simulation.stabilizer import sample_stabilizer

samples = sample_stabilizer(fq.Circuit(2).h(0).cx(0, 1), shots=1000, seed=7)
print(samples.shape)     # torch.Size([1000, 2])
print(samples.dtype)     # torch.int64
```

The accepted gates are exactly the thirteen Clifford opcodes. A parameterized
rotation, `t`, `ccx`, `cswap`, or a noise channel is refused with
`CapabilityError` naming the gate set rather than being approximated, and a
missing engine raises `StabilizerDependencyError` naming the extra instead of
falling back to an amplitude path. Sampling is not differentiable and this
engine is not an execution route: no planner or executor selects it, so it
carries no plan, result, or scalability evidence. Read
[stabilizer/README.md](stabilizer/README.md) before changing it.

[Detailed source map](IMPLEMENTATION.md) locates shared gate primitives,
rank-local kernels, specialized precision paths, and numerical migration rules.

## Native Rydberg model assembly

`dynamics/rydberg/model.py` consumes verified Core physical records and assembles bounded
one/two-actor CPU interval Hamiltonians and absorbing loss operators. It reuses
Core's exact path geometry and eight-ULP boundary semantics, scalar binding and
the existing request mapping validator. The high-level Lindblad facade consumes
these matrices through the existing private pre-bound interval path. It owns the
native-only 1.7 source capture; Simulation owns no second plan schema or binder.
The initial-density adjoint delegates to the same forward/reverse integrator loop
under no_grad; run retains live control graphs. Low-level mathematical entries
retain their existing input contract.

Run `python -m examples.simulation.rydberg_native_dynamics`; expected final survival is
0.81873075, unconditional RR is 0.40936538 and exact numeric replay is True.
The imposed linear trajectory uses interval midpoints: convergence of this
approximation is separate from integration accuracy. The unchanged physical
consumers in test_rydberg_transport_contract.py now use native fixtures;
test_native_rydberg_dynamics.py covers source-aware replay, controls and refusals.
Keep both sets when changing assembly. No quantum motion, heating, sampled events,
feedback, GPU/distributed native dynamics or hardware control is implemented.

## Fixed Ising braid and unread-charge actions

`dynamics/ising/braid.py` consumes Core's approved four-sigma, total-vacuum source. Its
internal `evolve_ising_braid` entry applies each ordered F/R generator through
the existing `SuperOperator.left_right_multiply(...).apply(...)` algebra and
returns one CPU complex128 density matrix in the declared fusion coordinates.
It introduces no numerical time, Hamiltonian, integrator, backend or result
wrapper. Clockwise exchanges use the adjoints with their full complex phases.
The approved `ising.dephase_pair` operation uses the existing
`SuperOperator.from_kraus` with the two current-pair charge projectors. It sums
both branches without selection or renormalization, retaining zero-weight
branches as zero. Ordered continuation can therefore evolve a mixed density.

`tests/unit/test_ising_braid_actions.py` uses independent closed-form complex
generators and vector evolution to check both braid relations, distant
commutation, inverses and complete density matrices, all at atol=1e-12, rtol=0.
Global unitary phase and phase-invariant density action have separate checks.
The source is validated by Core before numerical work; other profiles are
refused. Braid-only native execution is already available through Runtime.
Runtime admits source/plan 1.2 through existing `fq.plan`/`fq.run`. The four
proposal 089 baseline factories now use real source, planning, execution and JSON
replay; their independent consumer assertions remain unchanged. `tests/unit/test_ising_unread_actions.py`
checks independent full-density and weighted conditional continuations, pure/
mixed echoes, trace, coherence, positivity and unchanged RNG at the same budget.

The approved sampled extension uses two private numerical seams in the same
module: `_ising_sampled_prefix` evolves to the single declared observation,
and `_continue_ising_sampled` applies the Runtime-selected projector, divides
by its original positive trace, and evolves the ordered suffix. Both reuse the
same exchange actions and Kraus machinery as the unread path. Simulation does
not draw an outcome or create measurement results. The full-density entry
rejects sampled sources before exchange arithmetic. Runtime now composes the
two private seams for native `fq.plan`/`fq.run` admission with one explicit shot
and seed, and owns the resulting intermediate measurement record.

Validate this numerical boundary with:

```bash
python -m pytest tests/unit/test_ising_sampled_actions.py tests/unit/test_ising_unread_actions.py -q
```

The conditional tests compare independent complex F/R densities and weighted
unread continuation at atol=1e-12, rtol=0, including zero and tiny positive
branches, original-trace normalization, unchanged inputs and unchanged RNG.

## Intermediate Rydberg presence evolution

The private seams in `dynamics/rydberg/presence.py` assemble the existing full native
control schedule once, preserving absolute grid times and interval bindings.
They evolve its prefix, apply a Runtime-selected Kraus branch using its original
positive trace, and continue the existing numerical engine on the remaining
bound intervals. Boundary rows are post-observation; earlier rows remain forward
states. Runtime owns private draws and canonical result records. These seams do
not enable unconditional `fql.plan` or the future native sampled plan reader.


## Classical lookup values

`classical_controlled_values.py` composes named child value/phase callbacks with
the shared activation helper. It retains THRU guards, inactive keyword copies,
active output mutation, `NotImplemented` and opaque phase identity. Run
`python -m examples.algorithms.classical_controlled_values` for word-controlled
X/Z, complete phases and measured clean inverse. See
[controlled value semantics](../../docs/development/CLASSICAL_CONTROLLED_VALUES.md).

`classical_control_activation.py` evaluates bound control patterns with original
symbolic-first guards, exact shape checks and first-mismatch short circuits.
It reuses Core `value_parameters.py`; Compiler keeps register binding and predicate
emission. Run `python -m examples.algorithms.classical_control_activation` for
measured word-controlled X, complex amplitudes and clean inverse. See
[activation semantics](../../docs/development/CLASSICAL_CONTROL_ACTIVATION.md).

`classical_auto_partition.py` composes bound numerical partitions, one child
callback and output restoration while preserving unused values. It reuses
`classical_partition.py`; Compiler retains the separate binding metadata.
Run `python -m examples.algorithms.classical_auto_partition_values` for packed
measured addition, complex amplitudes and clean inverse. See
[automatic numerical partitioning](../../docs/development/CLASSICAL_AUTO_PARTITION_VALUES.md).

`classical_partition.py` composes bound scalar/array codecs for shaped numerical
Partition ports in original row-major order. Unpartition reuses the shared Join
value boundary; Compiler retains layout legality. Run
`python -m examples.algorithms.classical_partition_values` for a 2x2 port, scalar
flag, full complex action and inverse. See
[shaped partition values](../../docs/development/CLASSICAL_PARTITION_VALUES.md).

`classical_bit_binding.py` composes existing scalar codecs for raw numerical
Allocate/Free/Split/Join/Cast callbacks. Compiler keeps static register binding
and workspace ownership; no foreign dtype enters Simulation. Run
`python -m examples.algorithms.classical_bit_binding` for reversed signed views,
complex amplitudes and inverse through `circuit.append(op)`. See
[bit-binding contracts](../../docs/development/CLASSICAL_BIT_BINDING.md).

`classical_pauli_values.py` separates X bit movement from unchanged Z/CZ named
values and their basis-state signs. Compiler's existing Pauli emitter remains
the gate authority. Run `python -m examples.algorithms.classical_pauli_values`
for full complex action and inverse through `circuit.append(op)`. See
[value and phase semantics](../../docs/development/CLASSICAL_PAULI_VALUES.md).

`classical_basis_vectors.py` owns computational-basis numerical creation and
checked consumption. It retains original constructor/callback ordering and
returns configured objects unchanged. Compiler state emission and tensor-network
effect contraction remain separate. Run
`python -m examples.algorithms.classical_basis_values` and see
[basis-vector values](../../docs/development/CLASSICAL_BASIS_VALUES.md).

`classical_swap.py` owns raw object exchange and controlled exchange values.
Compiler's exact and relative-phase emitters remain distinct: the approximate
source callback specifies a permutation without its quantum relative phases.
Run `python -m examples.algorithms.classical_swap_values` for the ordinary append
workflow and see [exchange semantics](../../docs/development/CLASSICAL_SWAP_VALUES.md)
for the phase and resource-counting boundaries.

`classical_controlled_bits.py` retains the distinct CNOT modulo-two, Toffoli
binary-target assertion and fanout truthiness/XOR numerical callbacks. It does
not replace their Compiler primitive emitters or normalize diagnostic operands.
Run `python -m examples.algorithms.classical_controlled_bits` for coherent action
and exact inverse with no workspace. See
[controlled-bit contracts](../../docs/development/CLASSICAL_CONTROLLED_BITS.md).

`classical_and.py` owns raw And creation/checked erasure and MultiAnd numerical
prefix outputs. It preserves the source NumPy comparison/accumulation order;
quantum prefix outputs remain live until Compiler's existing measured inverse.
Run `python -m examples.algorithms.classical_and_values` for compute and cleanup
through `circuit.append(op)`. See
[predicate value semantics](../../docs/development/CLASSICAL_AND_VALUES.md).

The raw triangular-index callback lives in `classical_contiguous_index.py`.
It preserves operand types and arithmetic order without finite-width wrapping.
Compiler owns the separate occupied-target XOR gates. Run
`python -m examples.algorithms.classical_contiguous_index_values` and see
[the callback contract](../../docs/development/CLASSICAL_CONTIGUOUS_INDEX_VALUES.md)
for original-source numerical parity and the missing root-decomposition boundary.

`classical_lookup.lookup_classical_values` evaluates named register values from
ordinary integer arrays. It owns numerical XOR lookup and checked erasure, not
Compiler metadata or gate emission. It imports no Compiler, Runtime or external
SDK types. `python -m examples.algorithms.register_qrom_table` composes this
oracle with existing QROM metadata and circuit execution at the application
boundary. Run `pytest -q tests/unit/test_classical_lookup.py` for original-source
forward/erasure comparisons and full small measured quantum channels. Raw
source indexing failures and omitted-singleton quirks remain explicit; this
classical oracle does not repair them or claim quantum semantics there.


For the register-value path, run
`python -m examples.algorithms.classical_register_values`. It binds a 2x2 array
in row-major order, applies the existing XOR value model, and checks an ordinary
`circuit.append(op)` workflow without an upstream package. See
[the register-value contract](../../docs/development/CLASSICAL_REGISTER_VALUES.md)
for source parity and diagnostic boundaries. Reference tests require the pinned
reference extras; they do not add runtime SDK dependencies.

`value_dimensions.py` owns unknown numerical array shapes and sequence lengths.
These native values reuse Core `value_parameters.py` symbolic classification and the
classical control consumers; they are separate from Core register signatures.
Run `python -m examples.algorithms.numerical_value_dimensions` for shape-only
predicate estimates and known-value `circuit.append(op)` execution. See
[numerical dimensions](../../docs/development/NUMERICAL_VALUE_DIMENSIONS.md)
for source diagnostics, model scopes and exhaustive small measurement histories.

`classical_control_patterns.py` groups scalar, array and nested activation inputs
before the existing control consumers. It preserves ndarray/unknown-shape object
identity and original grouping errors; it owns no dtype hierarchy or gate emission.
The same numerical-dimensions example consumes this converter in both its oracle
and append path. See [control grouping](../../docs/development/CLASSICAL_CONTROL_PATTERNS.md)
and run `pytest -q tests/unit/test_classical_control_patterns.py` with pinned extras.

`classical_distributions.py` owns numerical output distributions and resolution.
It retains the original NumPy choice call or fixed-instance object lookup, with
explicit RNG precedence and no implicit random fallback. It does not own graph
traversal or validate an output register's domain. A minimal fixed-value workflow:

```python
from flagquantum.simulation.classical.components.distributions import (
    ClassicalDistribution, draw_classical_value,
)

assert draw_classical_value(
    ClassicalDistribution(2), instance_id=0, fixed_values={0: 1},
) == 1
```

Run `pytest -q tests/unit/test_classical_distributions.py` with pinned extras for
original RNG sequences/state, fixed identity, precedence and failure comparisons.

`classical_measurement.py` owns X-measurement value/phase callbacks and phase
resolution after named output indices have been bound. It consumes the shared
distribution type; it does not implement graph traversal. Run
`python -m examples.algorithms.classical_measurement_values` for numerical
outcomes and coherent `circuit.append(op)` work erasure. See
[measurement semantics](../../docs/development/CLASSICAL_MEASUREMENT.md) for
source callback failures, all-branch complex amplitudes and separate model counts.

`classical_action.py` selects direct values or recursive evaluation in the
original value-callback, phase-callback, result-check order. Its named callback
protocol is also used by controlled values/phases. It does not bind graph wires
or apply returned phases. Run `python -m examples.algorithms.classical_action_dispatch`
for a recursive numerical recipe and ordinary `circuit.append(op)` execution;
see [action dispatch](../../docs/development/CLASSICAL_ACTION_DISPATCH.md).

The existing integer-register binder accepts a graph-owned distribution resolver
for scalar stochastic outputs. It resolves once, then uses the existing integer
validator; arrays and ordinary symbolic values preserve their earlier paths.
The measurement example now binds and collects sampled values before resolving
their phase. See [stochastic output binding](../../docs/development/CLASSICAL_OUTPUT_DISTRIBUTIONS.md).

`classical_updates.py` commits output assignment before pure-mode phase rejection
or phased accumulation. It reuses the numerical binder and measurement-phase
helper through owner callbacks; partial writes remain visible on failure.
Both action-dispatch and measurement examples consume this update boundary.
See [ordered output updates](../../docs/development/CLASSICAL_OUTPUT_UPDATES.md)
for original state-after-failure comparisons and separate graph responsibilities.

Bit graph ports now reuse the existing equality-based bit validators through the
shared binder, preserving valid scalar floats and rejecting fractional/NaN arrays
before storage conversion. Width-one integers keep their separate integer policy.
See [bit graph values](../../docs/development/COMPONENT_BIT_VALUES.md) for original
counterexamples and all measured branches with equivalent numeric representations.

`component_classical_state.py` connects these numerical owners to explicit
Core SSA call positions through `step`, `finalize` and `simulate`. It retains
ordered assignment, stochastic occurrence identity and phased updates; Compiler
still owns graph ordering and transformations. See [classical graph execution](../../docs/development/COMPONENT_CLASSICAL_STATE.md)
for exhaustive call-by-call comparisons, complex measurement branches and the
remaining finite-field and source-wide boundaries.

`classical_field_registers.py` supplies finite-field validation and field-array
storage to the shared binding/collection traversal in `classical_registers.py`.
The SSA state resolves admitted binary metadata through `binary_field_encoding.py`;
explicit matching `field_encodings` remain optional overrides. Core admission stays
unchanged. See [field graph values](../../docs/development/CLASSICAL_FIELD_REGISTERS.md)
for source dtype/error comparisons, complete field-add matrices and append
roundtrips, including the retained empty-array finalization difference.

`classical_truth_table.py` enumerates explicit scalar domain providers and bound
numerical actions, including the existing SSA classical evaluator. It preserves
source product order, output identity and text formatting; input arrays remain
unsupported. See [truth table inspection](../../docs/development/CLASSICAL_TRUTH_TABLE.md)
for a runnable CNOT consumer, complete Add matrix and all-branch work erasure.

`classical_power.py` repeats a complete bound child numerical evaluator in source
order, preserving constructor versus build count guards. It reuses phased output
commit rather than implementing another phase accumulator. Run
`python -m examples.algorithms.classical_power_values` for ordinary append,
measured inverse and reused work. See [numerical repetition](../../docs/development/CLASSICAL_POWER_VALUES.md)
for original count diagnostics and separate compiler/model support boundaries.

`classical_on_each.py` composes bound word Split, single-bit child evaluation and
Join through the existing codecs, bit validation and phased-output commit. It
keeps loop count separate from bound register width and delays result conversion
until Join collection. Run `python -m examples.algorithms.classical_on_each_values`
for noncontiguous append and complete complex inverse checks. See
[numerical OnEach](../../docs/development/CLASSICAL_ON_EACH_VALUES.md) for zero-width
source topology, dtype diagnostics and metadata-owner responsibilities.

[Binary field metadata resolution](../../docs/development/BINARY_FIELD_ENCODING.md)
retains full polynomial/coefficient-field identity, validates the metadata
roundtrip and avoids optional field resolution on integer-only graph paths.

[Classical recursion diagnostics](../../docs/development/COMPONENT_CLASSICAL_RECURSION.md)
retain source cause chains at explicit recursive callbacks while direct action
and output-commit errors keep their original boundary.

[Opaque classical graph values](../../docs/development/COMPONENT_OPAQUE_VALUES.md)
retain QAny's unrestricted numerical domain while shared binding still validates
shapes and collection preserves source NumPy storage conversions.

[Recursive phased component evaluation](../../docs/development/COMPONENT_PHASED_EVALUATION.md)
composes the existing classical state across stored bodies using supplied call
orders and shared measurement policy. Step inspection remains with the state.

[Persistent phased instance IDs](../../docs/development/COMPONENT_PHASED_INSTANCE_IDS.md)
pass Compiler expansion labels through that recursive entry independently of
stored operation positions and visitation order.

[Pure recursive component evaluation](../../docs/development/COMPONENT_PURE_EVALUATION.md)
composes the same state with the source pure helper policy: nested bodies use
the process-default random stream independently of root fixed or seeded values.

[Register codec composition](../../docs/development/CLASSICAL_REGISTER_CODEC.md)
connects concrete metadata to existing numerical codecs. Dense classical action
tables now have native default codecs while explicit overrides retain precedence.

[Binary field register codec composition](../../docs/development/CLASSICAL_FIELD_CODEC.md)
connects admitted descriptors through the existing field resolver, preserving
source numerical classes and its dense-output type-loss failure boundary.

[Shared finite-field metadata](../../docs/development/FINITE_FIELD_METADATA.md)
restores quantum/classical numerical declarations, including odd characteristic.
Executable binary admission stays separate and unchanged.

Concrete register domains and the default truth-table connection reuse existing numerical owners; see [Classical register domains](../../docs/development/CLASSICAL_REGISTER_DOMAINS.md). No executable admission is expanded.

[Typed classical values](../../docs/development/CLASSICAL_TYPED_VALUES.md) connect concrete declarations to existing validation and collection owners, replacing state-local dispatch without widening executable admission.

[Symbolic numerical metadata](../../docs/development/CLASSICAL_SYMBOLIC_METADATA.md) reaches existing binding, collection and domain owners while binary codecs retain concrete admission.

[Finite-field polynomial codecs](../../docs/development/FINITE_FIELD_POLYNOMIAL_ENCODING.md) reuse existing field and array numerical owners; polynomial layouts and gate emission remain in Compiler, and Core admission is unchanged.

[Polynomial numerical metadata](../../docs/development/FINITE_FIELD_POLYNOMIAL_METADATA.md) connects concrete declarations to shared domain, codec, binding and collection owners; Core executable admission remains unchanged.

[Integer basis tensor suppliers](../../docs/development/REGISTER_BASIS_VECTORS.md) provide arbitrary unsigned kets/effects on existing labels and replace the zero supplier implementation; Compiler retains physical preparation and graph construction.

Explicit [A/D tensor preprocessing](../../docs/development/TENSOR_DIAGONAL_REDUCTION.md)
uses the existing register consumers with output groups captured before simplification.
See `examples/algorithms/tensor_diagonal_reduction.py` for the numerical golden path.

The explicit [ADCR fixed-point loop](../../docs/development/TENSOR_FIXED_POINT.md)
reuses those owners with run-local cache and ordered-neighbor state. Its golden
path is `examples/algorithms/tensor_fixed_point.py`; automatic width planning
and default training integration remain outside this slice.

The [width policy](../../docs/development/TENSOR_WIDTH_POLICY.md) reuses optional
Cotengra for shape-only locked-default greedy width. Internal register/component
dense consumers accept explicit `simplification_atol`; default None retains
unsimplified training. Run `examples/algorithms/tensor_width_policy.py` for both
sides of the real threshold and retained complex phase gradients.

`fixed_width_sampling.py` owns declared-width scalar random packing and modular
rejection sampling. It consumes a caller-owned uint64 iterator and Core integer
values, including the existing standard mt19937_64 stream in
`physical_basis_rng.py`. Core owns no random state. Retry consumption is checked
against the unchanged source, including the next draw after each result.

`_packed_chacha.py` owns immutable packed ChaCha state, the shared quarter/block
algorithm, explicit refill and buffer cursor. `physical_basis_rng.py` adapts that
owner to the existing eager-seeded ChaCha8 spin stream and retains standard
mt19937_64 packing. Run `pytest tests/unit/test_packed_chacha.py
tests/unit/test_kmx_spin_command.py` for complete state and consumer conformance.

The same `physical_basis_rng.py` owner initializes mt19937_64 from standard
32-bit seed sequences. Independent test streams consume four parent words per
child, with eager initialization and uint32 truncation verified against original
C++. Run `pytest tests/unit/test_shared_test_fixtures.py` for deterministic stream
replacement and test-local lifetime examples.

## Physical instruction counters

`physical_operation_counters.PhysicalOperationCounters` owns cumulative,
per-lane raw instruction and exact rotation-level counts independently of
`PackedBasisState`. Pass its `observe` method to the optional observer in
`physical_basis_shots.apply_packed_basis_records` or `sample_basis_batch`.
The shared execution loop supplies the classically active lane mask before
quantum controls change it. Snapshots contain owned primitive tuples, and
clearing counters preserves the caller's state.

```python
from random import Random
from flagquantum.compiler.formats.kmx.kmx_circuit import read_kmx_circuit
from flagquantum.compiler.formats.kmx.operation_statistics import PhysicalOperationStatistics
from flagquantum.simulation.basis.physical_basis_shots import sample_basis_batch
from flagquantum.simulation.basis.physical_operation_counters import PhysicalOperationCounters

counters = PhysicalOperationCounters(4)
batch = sample_basis_batch(
    read_kmx_circuit("X q0\n"), shots=4, rng=Random(0), observer=counters.observe
)
assert PhysicalOperationStatistics.from_counts(*counters.snapshot())["X"] == 4
assert batch.qubits[0] == 15
```

Run `tests/unit/test_physical_operation_counters.py` for native execution
replacement, cumulative/clear ownership, the complete frozen binding's lane
projections and all small feedback/erasure branches through circuit.append(op).
Source objects remain confined to fixture generation.

### Packed physical scalar lanes

`_packed_word` owns numerical operations over the existing unsigned packed
integers. It provides lane packing, extraction, wraparound addition, shifts,
uint32 equality masks, bit updates, caller-owned random draws and diagnostics.
`physical_basis_rng` and `_packed_chacha` reuse it through their existing entry
paths. Physical record construction remains in Compiler. No packed value class
or alternate circuit execution loop is introduced.

Run `tests/unit/test_physical_packed_word.py`, `test_packed_chacha.py` and
`test_kmx_spin_command.py` for the shortest contribution path. The complete
source mapping, compiler-specific SSE draw order, architecture evidence and
AVX source-gate gaps are in
`docs/development/PHYSICAL_PACKED_WORD_AUDIT.md`.

`_register_buffer.py` transposes existing LSB-first fixed-width scalar register
rows into packed quantum/classical wire masks and back. The caller owns buffers
and layout. Ordered overlapping members retain last-write behavior, and reads
clear hanging bits. This numerical helper does not construct circuits or choose
execution policy. Run `tests/unit/test_physical_register_buffer.py` for mixed
registers, multiword values, lane counts and actual conditional execution.

## Persistent physical basis lifecycle

`_basis_simulation.py` composes the shared packed executor, exact phases,
conditions, counters, random streams and scalar register buffers. It owns
configuration, capacity, shot clearing and independent numerical snapshots.
Compiler metadata is borrowed through a structural interface. Testing fuzzers
and Benchmarking workloads use the same numerical owner. Full source disposition
and the shortest source-comparison path are recorded in
[the lifecycle audit](../../docs/development/PHYSICAL_BASIS_LIFECYCLE_AUDIT.md).

`_basis_trajectories.BasisTrajectories` composes the persistent physical owner
into seeded 256-lane chunks. Numerical state and exact valid-prefix operation
counts stay here. Ecosystem `_physical_basis_session.PhysicalBasisSession`
resolves Python identifiers, register aliases and NumPy layouts. The complete
binding mapping and source boundaries are recorded in
[the physical session audit](../../docs/development/PHYSICAL_BASIS_SESSION_AUDIT.md).

`_clean_releases.py` owns exact zero-work analysis for unconditional X/CX/CCX
circuits. It consumes only Core CircuitIR, input wires and timed clean-release
points; it imports no Compiler or backend. Boolean algebraic normal forms prove
all input branches, with backward slicing to avoid expanding irrelevant retained
outputs. No basis sampling admits a release. Unsupported instructions or bounded
symbolic expansion fail explicitly. Compiler still owns source graphs and wire
leases. The field inverse example composes these owners before literal append;
literal product padding exercises the same analysis. Run
`tests/unit/test_clean_release_analysis.py` and
`tests/unit/test_field_inverse_literal.py` for the shortest change-and-test path.

## Elliptic-curve numerical values

`elliptic_curve_values.py` owns the six stage callbacks, complete affine-addition
callback and shared point value formula. It reuses the Montgomery numerical
owner and imports no Algorithms, Compiler or reference SDK. Inputs are raw
stored integers; outputs follow source right-port order, including RIGHT flags
and slope and the absence of consumed LEFT fields. Physical operation classes
in Algorithms delegate to these same functions while retaining their existing
quantum admission, binding and scratch requirements.

Direct value callbacks also cover valid source numerical domains such as
width2/modulus3 that cannot satisfy the quantum product's extra width promise.
A returned value supplies no gate stream or workspace cleanup certificate.
Run `tests/unit/test_ecc_classical_value_owner.py` and
`tests/unit/test_elliptic_curve_classical_file.py` with locked references. Point
object identity returns remain in the Algorithms wrapper; Simulation owns only
the coordinate values, casts and original arithmetic failures.

`density_matrix.py` also owns the internal dense readout adapter, instrument
probability calculation and probability draws through caller-owned generators.
Runtime supplies seeds/generators and assembles results/evidence. Reuse the
existing physical density validator; do not create a second refusal policy.
Start with `tests/unit/test_terminal_instruments.py` and
`tests/unit/test_ising_sampled_runtime.py` for a small local change.

## Direct numerical imports

Internal consumers use the defining numerical module directly. Statevector
readout lives in `statevector/measurement_ops.py`; diagonal actions in
`statevector/diagonal_cpu.py` and `statevector/diagonal_matrix_dispatch.py`;
sequence fusion in `statevector/dense_fusion_cpu.py`; program records in
`statevector/program.py`. Stabilizer annotated text lives in
`stabilizer/_circuit_text.py`. Local execution and engine modules retain
their real dependencies and public entry points, without unused private aliases.

## Backend implementation locations

Each numerical method reserves torch/, jax/ and triton/ implementation locations:
statevector, density_matrix, mps, tensor_network, stabilizer, dynamics and
pauli_propagation. Existing JAX implementations stay in place. Other existing
method modules remain authoritative until explicitly migrated with tests.
Classical arithmetic, encoding, basis and shared numerics retain their own
responsibilities; they are not additional simulation route families.

These directories establish code ownership, not a Cartesian support matrix.
README-only reservations add no exports, dispatch or capabilities. Do not infer
support from directory existence. Follow Runtime admission and the
[route maintenance guide](../../docs/development/SIMULATION_ROUTE_MAINTENANCE.md).

Torch and JAX locations own method-level numerical implementations. Triton
locations own program composition and numerical autograd; every Triton/TLE
kernel definition and launch stays under kernels/triton/. Compute owns device
activation and physical device resolution; Runtime owns lifecycle and plans.

When filling a reserved location, use existing Core contracts, remove replaced
implementation rather than creating forwarding layers, run the method's focused
numerical/gradient tests, and update admission plus route documentation if support
changes. Accelerator promotion requires a passing selected hardware lane.

## Registers and experimental mixed-dimensional execution

Use one of three constructor forms. A count means qubits. An ordered
sequence lists each local dimension. Registers group repeated dimensions.

```python
import flagquantum as fq

plain = fq.Circuit(4)
pair = fq.Circuit(dimensions=(2, 3))
spin = fq.Register(1, name="spin")
atom = fq.Register(2, dim=3, name="atom")
photon = fq.Register(1, dim=4, name="photon")
circuit = fq.Circuit(spin, atom, photon)
circuit.h(spin[0]).fourier(atom[0]).sum_gate(atom[0], atom[1])
circuit.shift(photon[0])
result = fq.run(circuit, outputs=fq.probabilities(atom[0]))
print(result.probabilities)  # [[1/3, 1/3, 1/3]]
print(result.statevector().shape)  # (1, 72)
```

Run `python -m examples.simulation.mixed_registers` for seeded terminal
measurements and `python -m examples.simulation.qudit_training` for SGD.
References resolve by register identity, with zero-based indices. A register
can have different offsets in different circuits. Names must be unique when
specified. Use `circuit.index(atom[0])` when a global index is needed.
Register names, sizes and order survive circuit serialization. The restored
builder owns fresh register objects. Use its `registers` property to address them.

`dimensions`, `n_subsystems`, `dimension` and `is_qubit` describe the layout.
The first subsystem is most significant. A (2, 3, 4) basis tuple (a, b, c)
has flat index 12a + 4b + c. The state contains the product of all dimensions
without padding. Building a large register does not allocate a statevector.
Check the required space before execution, including workspace and gradients.

Integer counts and all-two dimension lists use the existing qubit path.
Explicit registers use the local layout-aware executor even for qubits,
preserving the configured qubit precision. For any higher local dimension,
`n_qubits` is undefined. Direct `fq.run` starts from the zero state by default,
using complex128 or optionally complex64. Regular qubit gates
require two-level operands. Generalized gates include shift, clock, positive
Fourier, equal-dimension SUM and two-level RXY rotations with angles in radians.
Use `circuit.unitary(atom[0], spin[0], matrix=matrix)` for a dense 6 by 6
unitary in that operand order. Mixed circuits check unitarity on each run.
Rebuild computed non-leaf gate tensors each training step for a fresh graph.

Exact outputs retain gradients. Samples contain integer levels in a
(batch, shots, subsystems) tensor. Dynamic control
and distributed execution are unavailable for mixed circuits.

### Device and batch execution

`c.state_space` exposes the same ProductStateSpace ordering for qubit and
mixed layouts. Ungrouped qubits retain the optimized qubit executor. A mixed
layout uses a leading batch axis followed by the declared local dimensions.
Direct execution stays on one device. Set device="cuda" or "cuda:0" on a
CUDA-capable PyTorch installation. An unavailable device raises an error.
CUDA parity tests are conditional and need a CUDA host.

```python
import flagquantum as fq
import torch

atoms = fq.Register(2, dim=3)
device = "cuda" if torch.cuda.is_available() else "cpu"
theta = torch.linspace(0.1, 0.4, 128, device=device, requires_grad=True)
c = fq.Circuit(atoms, bsz=128, device=device)
c.givens(atoms[0], levels=(0, 2), theta=theta).sum_gate(*atoms)
result = fq.run(c, outputs=fq.expectation(fq.Sz(atoms[1])))
result.value.mean().backward()
assert theta.grad.shape == (128,)
```

Use scalar angles for shared gates or shape (B,) for per-sample angles.
Dense unitary and observable matrices are shared across the batch. Pass
normalized real or complex amplitudes via `Circuit(..., inputs=amplitudes)`
to include them in IR, or via `fq.run(c, initial_state=amplitudes)` for one
call. Supply only one of these. Shape (D,) broadcasts to all batch items
and shape (B,D) supplies independent states. D is the product of the local
dimensions. States and probabilities have shapes (B,D) and (B,K), respectively,
where K is the selected dimension. Reduced states use (B,K,K). Counts return
one dictionary per item. Sampled numerical plans fix the device and seed.

Run `python -m examples.simulation.qudit_batch` to train a shared parameter
with fq.Module and fq.train. Pass a callable returning a mixed Circuit,
a local spin Hamiltonian and RuntimePolicy(observable="hamiltonian").
Use float64 parameters with complex128 circuits, or float32 with complex64.
The builder runs eagerly on every step. Mixed module compilation, distributed
training and checkpoint replay of the Python builder are outside this path.
Run `python -m examples.simulation.qudit_benchmark` for median forward times
on CPU and available CUDA devices. The script checks the batch against the
same independent qutrit circuits. The separate seven-qubit case uses another
Hilbert dimension and is a reference workload only.

### Spin observables and reduced states

Run `python -m examples.simulation.spin_training` to optimize the two-site
spin-one Heisenberg Hamiltonian. Its singlet has energy -2 and single-site
entropy one trit. The example also saves the final values in a numerical plan.

```python
import flagquantum as fq
import torch

atoms = fq.Register(2, dim=3, name="atoms")
a, b = atoms
theta = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
c = fq.Circuit(atoms).givens(a, levels=(0, 2), theta=theta).sum_gate(a, b)
h = sum(op(a) * op(b) for op in (fq.Sx, fq.Sy, fq.Sz))
result = fq.run(c, outputs=[
    fq.expectation(h, name="energy"), fq.density_matrix(a),
    fq.vn_entropy(a, log_base=3), fq.probabilities(atoms)
])
result.value.sum().backward()
print(result.measurement("energy").value, theta.grad)
```

A spin has s = (d-1)/2 and computational levels label m = s, s-1, ..., -s
in units of hbar. For dimension two, spin components equal half the Pauli
matrices. X, Y and Z require dimension two. On all-qubit circuits use the
existing result.expectations property and constant spin weights. On mixed
circuits, result.value has shape (B,) for a single energy and (B, n) for n
energies. Local products use `*` or `@` on disjoint sites. Real coefficients
may be live scalar tensors. Rebuild derived expressions at each optimizer
step. Each product is contracted locally without building a global operator.

Mixed circuits also accept `fq.Observable.number(a)`, `projector(a, level)`,
`hermitian(a, matrix)`, `gell_mann(a, index)` and `weyl(a, p, q, part="real")`
on the same class. Number starts at zero. Gell-Mann labels run from 1 through
d²-1 in successive blocks for j = 1 through d-1. Each block alternates symmetric
and antisymmetric pairs (i, j) for i below j, then a traceless diagonal.
All have squared Hilbert-Schmidt norm two. For W = shift^p clock^q, the real
and imaginary quadratures are (W + W†)/2 and (W - W†)/(2i). A dense full-space
Hermitian tensor can also be passed directly to `fq.expectation`.

Selections accept one register, one element or an ordered sequence of elements
and global indices. Use global indices for raw IR. Density matrices trace out
all unselected axes. Entropy uses the smaller Gram matrix for pure states,
in nats unless log_base is supplied. Counts and samples share computational
draws. Counts use flat integer keys in requested order, so (2, 1) on dimensions
(3, 2) has key 5. Set shots in ExecutionOptions and supply a seed for plans.

On mixed circuits `phase(a, theta, level=k)` multiplies level k by exp(i theta)
and defaults to the last level. `rz(a, theta, levels=(i,j))` gives the selected
levels phases -theta/2 and theta/2, defaulting to (0,1). Givens rotates that
plane with first column (cos theta, sin theta). `cphase(a,b,theta)` multiplies
|ij> by exp(i theta i j). With levels=(u,v) only |uv> gets exp(i theta).
SWAP requires equal dimensions. `controlled_unitary(a,b,matrix=U,control_level=k)`
applies U to b only for level k of a, defaulting to 1.

### Mixed-dimensional density matrices and gate noise

A channel, a density input or `ExecutionOptions(method="density_matrix")`
selects exact density evolution. Explicit statevector execution rejects
channels and density inputs. Pure circuits still use the smaller statevector
when only a reduced density measurement is requested.

```python
import flagquantum as fq
import torch

atoms = fq.Register(2, dim=3)
a, b = atoms
gamma = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
c = fq.Circuit(atoms).fourier(a).sum_gate(a, b)
c.amplitude_damping(a, gamma, levels=(2, 0))
result = c.run(outputs=[fq.expectation(fq.Sz(a)), fq.density_matrix(a)])
result.require_value().sum().backward()
print(result.density_matrix, gamma.grad)  # populations 13/30, 10/30, 7/30 and gradient 2/3
```

Damping transfers population from the first named level to the second.
The default transition is (1, 0). Coherences involving the source scale
by sqrt(1-gamma). Keep differentiable damping strengths below one because
this square root has a singular derivative at one. `dephasing(a, p)`
multiplies off-diagonal blocks by 1-p. `depolarizing(a, p)` distributes total
probability p uniformly over the d²-1 nonidentity Weyl errors, so p=8/9
fully depolarizes a qutrit. Bit and phase flips require two-level sites.
Built-in probabilities can be scalars or vectors of length B.

Use `c.kraus(a, b, operators=(k0, k1))` for a shared multi-site channel.
Operators use the target order, must have the matching square dimension
and must satisfy the trace-preserving completeness relation. Direct execution
retains their gradients. For gate-attached noise, import NoiseModel from
`flagquantum.core.noise` and KrausChannel from `flagquantum.core.operators.channels`.
Set `dimensions=(3,)` on a qutrit channel. Without dimensions, the existing
power-of-two qubit convention applies. Use global indices in NoiseModel.add.
Each matched rule inserts its channel after the original gate. A single-site
rule without indices acts on each operand of the matching dimension.
Unmatched rules, readout errors and calibration profiles are refused.
Plans capture the inserted operators. Run `python -m examples.simulation.qudit_noise`
for equivalent built-in, explicit Kraus and NoiseModel constructions.

A density input has shape (B,D,D), or (D,D) for a shared matrix when B differs
from D. When B equals D, (B,D) still denotes a batch of amplitudes. Supply a
rank-three tensor to disambiguate. Matrices must be Hermitian, positive
semidefinite and trace one. With no outputs or shots, density execution
returns the full state in result.density_matrix. With explicit outputs,
request the desired matrices. No pure statevector is exposed. Local gates act
on ket and bra axes. The state costs B × D² complex elements before scratch
and gradients. Check the plan estimate before scaling up. For fq.Module
training, select the density_matrix method in RuntimePolicy.options.

### Save, inspect and replay a mixed circuit

Run `python -m examples.simulation.mixed_plan` for a file round trip.
Ordinary qubit circuits retain CircuitIR 1.0. Register layouts, including
grouped qubits, and higher levels select CircuitIR 2.0 with explicit ordered
dimensions, register partitions, operand indices and numerical bindings.

```python
import flagquantum as fq

circuit = fq.Circuit(dimensions=(2, 3, 3)).h(0).fourier(1).sum_gate(1, 2)
ir = fq.CircuitIR.from_json(circuit.to_ir().to_json())
assert ir.state_bytes == 288
plan = fq.plan(ir, outputs=fq.probabilities(1),
               options=fq.ExecutionOptions(memory_limit_bytes=1 << 20))
print(plan.summary()["estimated_bytes"])
saved = plan.to_json()
result = fq.run(fq.ExecutionPlan.from_json(saved))
print(result.probabilities)
```

Use `fq.Circuit.from_ir(ir)` for further edits. Use `fq.run(circuit)` with
live tensors for training. JSON and mixed execution plans capture numeric
values, so replay does not follow optimizer updates or restore a gradient
graph. Set both shots and seed for a sampled plan. Output selections and
options are fixed at planning time.

The exact size of a pure-state batch is `bsz * product(dimensions) * element_size`, with
8 bytes for complex64 and 16 for complex128. Read `ir.state_bytes` without
allocating the state, including for layouts too large to run.
Both planning and direct execution compare `memory_limit_bytes` against
`estimated_bytes`, including working tensors, gate scratch and requested
outputs. This estimate excludes Python and JSON objects, allocator overhead,
library workspaces and saved autograd history. Leave headroom for those
costs. No explicit budget means only addressability is checked.

### Exact mixed MPS and tensor network execution

Use the same circuit with an explicit execution method. The example below
measures a 64-qutrit GHZ chain and keeps the two end sites in caller order.

```python
import flagquantum as fq

atoms = fq.Register(64, dim=3)
c = fq.Circuit(atoms).fourier(atoms[0])
for i in range(1, len(atoms)):
    c.sum_gate(atoms[i - 1], atoms[i])

outputs = [
    fq.expectation(fq.Sz(atoms[0]) * fq.Sz(atoms[63])),
    fq.probabilities((atoms[63], atoms[0])),
    fq.vn_entropy(atoms[32], log_base=3),
]
for method in ("mps", "tensor_network"):
    opts = fq.ExecutionOptions(method=method, memory_limit_bytes=16 << 20)
    plan = fq.plan(c, options=opts, outputs=outputs)
    print(plan.summary()["estimated_bytes"])
    result = fq.run(plan)
    print(result.require_value(), result.vn_entropy)  # 2/3 and 1 trit
```

Run `python -m examples.simulation.qudit_networks` for a complete replay
and a noisy variant. Exact here means no deliberate rank truncation or
stochastic evolution. Requested samples still use a random generator.

- The MPS path evolves batched sites of shape (B, left, d, right). Routing
  permutes the physical sites while preserving logical indices. Bond splits
  retain the smaller matrix dimension with an identity factor, which keeps
  autograd valid even at singular or repeated Schmidt values. This bound
  can exceed the minimal Schmidt rank. Deep or nonlocal circuits can still
  require exponential space. Inspect max_bond and routing_swaps in the
  plan summary. Mixed MPS accepts pure inputs and unitary gates only.
- The general tensor network represents gates as labelled local tensors.
  Shared ket and bra contractions support initial density matrices and
  local channels, including correlated Kraus operators. The greedy path is
  planned from tensor shapes. Cost depends on the largest intermediates,
  gate arity and output width. Local channels may require d⁴ entries.
- Both methods support batches, ordered probabilities, reduced states,
  entropies, expectations, samples, counts and direct PyTorch gradients.
  Use a matching RuntimePolicy method for spin training. Plans freeze
  parameter values. MPS sampling uses right environments, while general
  networks condition on previous outcomes. Use an explicit seed in plans.
- For local outputs the default leaves result.state empty. To also request
  the full pure state use target="state". With no outputs and no shots the
  default is a full pure state or full density matrix. Full outputs can
  defeat the space savings. Request small subsets for large systems.
  Limits apply to estimated tensor storage, excluding allocator overhead,
  autograd history and library workspaces. The estimate for network methods
  uses network storage and contraction shapes instead of ir.state_bytes.
  The local einsum kernel supports up to 52 distinct labels per contraction.

### Automatic selection and bounded MPS truncation

For mixed circuits, pass `fq.ExecutionOptions(method="auto")` to compare
estimated tensor bytes for eligible exact methods. Ties favor dense execution,
then MPS, then general networks. Omitting the method preserves the dense
default. The decision estimates storage, not wall time. Inspect
`plan.summary()["exact_estimates"]` for the candidates that fit.

```python
from flagquantum.experimental.simulation import QuditOptions

options = QuditOptions(
    method="auto", memory_limit_bytes=16 << 20,
    allow_approximate=True, max_bond=32, max_trace_distance=1e-4,
)
result = c.run(options=options, outputs=outputs)
print(result.runtime["selection"], result.accuracy)
```

Auto tries adaptive MPS only when no eligible exact method fits.
Set method="mps" and allow_approximate=True to request it directly.
Only pure, unitary evolution without live gradients is supported on that path.
The plan records a shape-based bond ceiling. Runtime reports the peak bond
actually used. Memory admission can lower the cap. With neither control set,
adaptive MPS uses a trace-distance tolerance of 1e-6. A cap alone reports
the bound without enforcing a tolerance.

Each split uses canonical environments and a common batch rank. It targets
half the remaining tolerance, subject to the cap. Retained states are
renormalized. For discarded probability p, the trace distance to the
normalized projection is sqrt(p). Unitary invariance and the triangle
inequality give the per-input bound min(1, sum(sqrt(p))) across initial
decomposition, routing and gates. Execution fails if any bound exceeds
the tolerance. Feasibility depends on amplitudes and is checked at runtime.
The bound excludes floating-point and sampling errors. It bounds state
distance, not absolute error for arbitrary observables. Inspect
`result.runtime["trace_distance_bounds"]` for each input and
`result.accuracy.value` for the worst case. Run
`python -m examples.simulation.qudit_adaptive` for a two-qutrit example.
