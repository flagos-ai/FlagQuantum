# Proposal 132: explicit physical carriers for static SDK scalar phases

Status: explicitly approved by the user on 2026-11-30. Implemented; complete
parent acceptance is tracked separately. The scoped implementation is verified
by 114 SDK and contract cases, with strict typing of four changed Python files.

## Implemented scope and evidence — 2026-11-30

Both static import pairs now accept keyword-only qubit_order. Cirq additionally
accepts FrozenCircuit. Explicit nonempty wire tuples preserve declared MSB order,
cover all operation wires and can include idle carriers. Duplicate, empty,
incomplete and invalid two-dimensional Cirq declarations are rejected. PennyLane
validates labels with its existing Wires constructor. Existing default inference
remains active when qubit_order is absent.

PennyLane GlobalPhase lowers through the existing Compiler scalar owner with
angle -phi. Seeded positive, negative, zero and pi/2 phases preserve complete
complex entangled states and each SDK's phase sign. Actual static SDK round trips
compare the complete operator after explicitly adding identity instructions for
the declared idle extent, as required by the existing exporters. Import itself
adds no identity primitives. A nonzero scalar emits two X and two phase gates,
with zero extra workspace and no measurements. JSON comparison uses canonical
JSON bytes because the existing decoder normalizes report lists to tuples.

The final 114-case run uses the existing cnot-pennylane dependency directory and
contains no skips. Its six warnings are existing deprecated execution aliases.
The earlier run without that directory skipped the PennyLane integration file
and is not the acceptance receipt. Existing Cirq/PennyLane integration and both
contract suites pass alongside the new carrier cases. Source-parent acceptance
and original complete global-phase file review follow separately.

## Actual source-success and native gaps

Locked Qualtran v0.7.0 commit
`bcb17bb25360ed68ce3bc084645db3e929799389`,
`basic_gates/global_phase.py` and its complete original tests supply a zero-port
Cirq GlobalPhaseGate and a PennyLane GlobalPhase operation. For exponent one-half,
the source tensor is +i, while its unchanged PennyLane adapter returns -i times
identity. Preserve these two source interfaces separately.

Current static Cirq import accepts a concrete Circuit only. A pure scalar
Circuit has no inferred quantum extent and is rejected; adding an explicit
identity on a declared carrier already permits its existing four-primitive
phase lowering. The source's composite export also returns FrozenCircuit,
which currently fails the public importer type check. PennyLane GlobalPhase
on the already declared wire zero is rejected as unsupported_operation.

Actual intake is recorded in the existing external reference directory as
`g2-static-scalar-admission-intake-20261128.json`. No source file or SDK is
modified. The failed first probe lacked the already available PennyLane path;
the final probe uses that existing environment, without installing packages.

## Narrow contract changes

1. Add keyword-only `qubit_order: tuple[Any, ...] | None = None` to the existing
   Cirq `import_cirq` and `from_cirq`, and PennyLane `import_pennylane` and
   `from_pennylane`. No new public entry is added. None retains existing inferred
   placement, positive physical extent and diagnostics.
2. An explicit qubit_order declares the complete positive physical extent and
   the exact MSB-first SDK-to-native wire map. It may include idle carriers.
   It must contain distinct valid SDK wires and include every operation wire.
   Cirq wires remain two-dimensional. Empty, duplicate, missing or invalid wire
   declarations fail before instruction lowering. They are not silently padded,
   renamed or dropped. The declaration is immutable; the importer does not
   mutate the input SDK circuit/script.
3. Admit Cirq Circuit and FrozenCircuit at the same static boundary. Frozen
   moments are traversed directly. Noise, tags, unsupported gates, classical
   controls and all existing unrelated loss diagnostics retain their contracts.
4. Admit PennyLane GlobalPhase using the existing scalar_phase_ir lowering on
   the first declared physical wire. Its unitary is exp(-i * phi), so native
   lowering uses angle -phi. Do not change the original source adapter's sign
   to match its different tensor convention. Existing static parameter and
   trainable-value admission rules remain unchanged.
5. Zero-port scalar source trees become executable only with a positive
   explicit carrier declaration. The old no-carrier refusal remains. CircuitIR
   and Circuit continue to require positive physical width. No Core opcode,
   Program scalar-effect operation, serialization field, backend or numerical
   executor is introduced. Proposal 119's separately approved opcode is outside
   this proposal.
6. Existing export maps the resulting ordinary native instructions through
   the established SDK exporters. Round-trip acceptance compares full complex
   operators on the declared physical extent; it does not claim to restore the
   original SDK GlobalPhase node or remove its explicitly declared carrier.

Examples after approval:

```python
import cirq
import pennylane as qml
from flagquantum import Circuit
from examples.algorithms.binary_field_arithmetic import FieldOperation
from flagquantum.ecosystem.cirq import from_cirq
from flagquantum.ecosystem.pennylane import from_pennylane

source = cirq.FrozenCircuit(cirq.global_phase_operation(1j))
ir = from_cirq(source, qubit_order=(cirq.LineQubit(0),))
# ir has one declared physical wire; its operator is +i times identity.
circuit = Circuit(1)
circuit.append(FieldOperation(ir.n_wires, ir.instructions))

script = qml.tape.QuantumScript([qml.GlobalPhase(0.5 * 3.141592653589793)])
pl_ir = from_pennylane(script, qubit_order=(0,))
# pl_ir is -i times identity, retaining PennyLane's convention.
```

The examples describe proposed signatures, not currently implemented APIs.
Normal operation remains circuit.append(op), using the existing operation adapter after SDK capture.

## Ownership and implementation order

Integration records approval and updates the exact public signature deltas and
both SDK conversion contracts first. Ecosystem reuses the existing private Cirq
qubit_order path, existing wire validation and scalar phase lowering; PennyLane
adds its explicit placement and GlobalPhase mapping there. Compiler's existing
carrier emitter remains authoritative. Runtime and Simulation are unchanged.
No dependency, checker exclusion, alternative phase implementation or generic
adapter registry is added.

## Acceptance before publishing

* Preserve old no-wire-order signatures' existing successful results and
  unrelated negative diagnostics; update only the explicitly approved signature
  and SDK support contract deltas.
* Test the actual unchanged source zero-port export and both SDK phase signs,
  seeded source angles, exact inverse, symbolic values in their existing admitted
  domains, nontrivial wire order and SDK/native/SDK operator round trips.
* Compare complete complex states with entangled carriers and spectators;
  do not discard global phase. Keep primitive counts separate from the source
  scalar's zero logical model cost. A nonzero constant phase emits the existing
  two X and two phase instructions, with no extra workspace or measurement.
* Reject absent/empty/duplicate/incomplete/invalid carrier declarations and
  unsupported source coefficients through the established error mechanisms.
* Check existing measured register/scalar feedback and work cleanup unchanged.
  Existing scalar controls keep their accepted source gate recipes.
* Run focused SDK contracts, actual G2 scalar/source suites, strict typing,
  formatting, owner scopes, architecture/IR/public baseline, language and links.
  Publish Core-free Ecosystem changes independently in #1084 after local checks.

Q-0237/Q-0238 remain open until implementation and the whole-file acceptance
review pass. Approval itself marks no source parent complete.

## Naming amendment approved 2026-12-01

The user explicitly approved qubit_order for all four static import functions.
This replaces the original wire_order spelling and preserves ordering and scalar phase semantics.
