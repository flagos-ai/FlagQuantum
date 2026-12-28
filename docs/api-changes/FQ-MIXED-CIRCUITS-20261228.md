# Mixed-dimensional circuits and local spin observables

**First three decisions approved by user directive on 2026-12-28**

Scope is [PR #1666 at 1b1f435](https://github.com/flagos-ai/FlagQuantum/pull/1666/changes/1b1f4356c433891b3ce825b55ce5f87a8c967eb9).
The requester approved items 1–3 only in the Codex conversation on
2026-12-28. The [supplement](FQ-MIXED-INTERFACES-20261228.md) records a separate decision. The proposed owner is
the Stable Core API maintainer, with simulation and serialization reviewers.

## Decision requested

A user modelling four three-level atoms needs a register, an entangling
operation and a spin correlation. Encoding each atom as two qubits inserts
an unphysical fourth level and changes the meaning of measured indices.
Allow local mixed dimensions on Circuit. Review the three decisions below
individually. Keep approximate execution experimental.

### 1. Construction and addressing

Add a frozen root class `Register(size: int, dim: int = 2, name: str | None = None)`.
Keep the existing keyword-only tail of Circuit unchanged, including n_wires,
nqubits, bsz, device, dtype, inputs and config. Change only its prefix.

```python
# Current
Circuit(n_qubits: int | None = None, *, ...)
# Proposed
Circuit(n_qubits: int | Register | None = None, *registers: Register,
        dimensions: Sequence[int] | None = None, ...)
```

The ellipses denote the unchanged keyword-only parameters. Register names
identify groups, with declaration order determining site order. Reject
ambiguous construction, duplicate explicit names, nonpositive sizes,
dimensions below two, nonintegral sizes and dimensions, foreign register
indices and out-of-range targets. Verify legacy aliases and warnings.
Preserve integer construction and qubit gate behavior. A register of size
four describes four sites. Its local dimension sets the state space per site.

### 2. Observable names and outputs

Add root functions Sx, Sy and Sz. Each has signature
`(target: int | RegisterIndex) -> LocalObservable`. These names denote
spin components. Preserve X, Y and Z as Pauli operators. At dimension two,
Sz has eigenvalues +1/2 and -1/2. Do not substitute Z. At dimension d the
computational basis runs from spin projection (d-1)/2 down to -(d-1)/2.
Use products on distinct sites. Reject invalid targets and unsupported
products explicitly.

Use first site and first gate target as most significant. For dimensions
(2, 3, 4), digits (1, 0, 2) map to flat index 14. With requested site order
(2, 0), the same digits map to index 5. Test both orders for probabilities,
samples and counts. Pin reduced density matrix order, expectation values
and entropy conventions. Freeze exact signatures and dimension checks for
each added gate before exposing it as stable, including fourier and sum_gate.
This proposal grants no blanket approval for other new Circuit members.

### 3. Versioned data and execution

Keep ordinary qubit CircuitIR 1.0 and existing plans readable with unchanged
defaults. Require golden byte comparisons for existing qubit fixtures.
The candidates disagree on optional register metadata in v1. Recommend
writing version 2.0 for layouts requiring new metadata, including grouped
qubits, unless v1 reader compatibility is separately demonstrated and approved.
Reject unknown versions explicitly and never discard layout metadata.

For mixed CircuitIR 2.0 require kind, version, dimensions, registers, dtype
and instructions. Each instruction contains name, targets, params and matrix.
Specify batch_size, device and initial_state as optional. Reject invalid
partitions, dimension mismatches, unnormalized inputs and ambiguous shapes.
Version 2.0 numerical plans capture values. Direct execution retains live
bindings. Sampling plans require a seed. Test replay independently of input
mutation and compare it with direct execution before mutation.

Keep ExecutionOptions exact by default. An omitted method preserves dense
execution. Explicit auto may select an eligible exact method by memory
estimate. Verify statevector, density_matrix, mps and tensor_network
against small dense references for supported profiles. Reject unsupported
requests and preflight memory before allocation, including output and
scratch space. Experimental QuditOptions truncation must require explicit
opt-in, disclose error bounds and reject live gradients. This decision
does not promote truncation or change stable execution defaults.

## Migration example and acceptance

Existing `fq.Circuit(4)` continues to construct four qubits. The following
example is a proposed acceptance test from the PR, pending independent CI.

```python
import flagquantum as fq

atoms = fq.Register(4, dim=3)
circuit = fq.Circuit(atoms).fourier(0)
for i in range(3):
    circuit.sum_gate(i, i + 1)
plan = circuit.plan(
    options=fq.ExecutionOptions(method="auto"),
    outputs=fq.expectation(fq.Sz(0) * fq.Sz(3)),
)
assert abs(fq.run(plan).require_value().item() - 2 / 3) < 1e-6
```

The three equiprobable projections are +1, 0 and -1 on both ends, so
the mean product is 2/3. Also compare a heterogeneous circuit against a
direct tensor product and verify qubit-only execution on the same build.

## Compatibility and alternatives

Four root names would raise the reviewed export count from 44 to 48 on
this revision. A wider constructor affects reflection, positional argument
errors and subclass dispatch. A separate MixedCircuit avoids signature
changes but duplicates construction and execution paths. An experimental
namespace allows iteration on serialization and gate names. Prefer that
option for any part whose contract is still unsettled.

No existing entry point is proposed for deprecation or removal. First
deprecation and removal versions are inapplicable. Release version is
unassigned. If compatibility tests expose a break, require a separate
migration decision before release. Document the four names, index order,
memory growth, version boundaries and error classes in the reference,
guide, examples, typing metadata and release notes.

## Evidence and approval record

Review the [register](https://github.com/flagos-ai/FlagQuantum/blob/1b1f4356c433891b3ce825b55ce5f87a8c967eb9/contracts/register-circuit-v1-candidate.json),
[observable](https://github.com/flagos-ai/FlagQuantum/blob/1b1f4356c433891b3ce825b55ce5f87a8c967eb9/contracts/qudit-observables-v1-candidate.json)
and [mixed IR](https://github.com/flagos-ai/FlagQuantum/blob/1b1f4356c433891b3ce825b55ce5f87a8c967eb9/contracts/mixed-circuit-v2-candidate.json)
candidates together. Resolve the composition check's missing module path
and inspect changes to Circuit inheritance. Keep negative signature,
export, exception, serialization and composition tests active. Require
the public API checker, integration tests, docs examples and full CI.
A passing candidate alone does not demonstrate backward compatibility.

| Decision | Reviewer and date | Status |
| --- | --- | --- |
| Register and Circuit prefix | Requester, 2026-12-28 | Approved |
| Spin names, ordering and output conventions | Requester, 2026-12-28 | Approved |
| IR and numerical plans with v1 preservation | Requester, 2026-12-28 | Approved |
| Exact gate signatures and remaining surface changes | Requester, 2026-12-28 | Approved as listed in supplement |
