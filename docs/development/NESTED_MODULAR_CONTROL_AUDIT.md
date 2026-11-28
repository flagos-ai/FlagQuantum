# Nested comparison and modular doubling dependencies

Reference: unmodified Qualtran v0.7.0,
`bcb17bb25360ed68ce3bc084645db3e929799389`.
This closes dependency implementations, not the complete ECC parent files.

## Ownership and interface

The existing compiler register owners accept a positive scalar control count.
Each additional control precedes the previous controls; data words remain MSB
first. The shared merged Pauli callback owns scalar-plus-array predicates.
BitwiseNot retains its actual OnEach child hierarchy rather than being replaced
by an equivalent all-ones XOR. Comparison and doubling own their source call
composition. Constant addition and its precise adjoint retain existing owners.
Predicate work is private and clean on entry. Doubling can replace output wires;
callers must use the returned binding instead of assuming input wire identity.

The existing modular constructor resolver remembers repeated control counts and
inverse direction within each compilation. Concrete and unresolved moduli use
these same owners. No public entry, Core instruction, backend selector or
numerical execution kernel is added. Users retain circuit.append(op).

## Evidence and boundaries

`tests/unit/test_nested_modular_control_dependencies.py` checks two and three
controls. Comparators cover both signed flags and inverse directions; existing
controlled comparators cover both inner polarities and unsigned/Montgomery
words. All available call layers and operands compare with the frozen source.
Directional controlled-And leaves remain declarations only where the original
actually refuses decomposition. Those wider comparator Programs intentionally
refuse physical binding. One-bit comparisons compare complete primitive and
feedback streams, every small raw measurement history, full complex vectors,
zero work, resource models and actual DynamicCircuit append execution.

Doubling retains all fifteen root calls in each direction. Its constructor
checks use original serialization at depths zero and one, byte round trips,
complete native definition matching, and SDK-blocked resolution. Symbolic
constant leaves remain genuine source refusals.

For physical doubling, complete root and dependency graphs are checked first.
Each reachable primitive owner is compared at its own actual ports, including
measurement slots and feedback. Source bookkeeping uses the unchanged source
as_cirq_op. Other source owners use their own as_composite_bloq().flatten().
Weighted leaf primitive counts must equal the whole compiled circuit. This is
compositional gate/operand equivalence; it does not assert identical global
physical qid schedules across different clean-pool allocation policies.

The complete active residue sector and inactive zero inputs have full complex
amplitude and clean-work checks. Exact And compute/erase certificates cover all
raw histories; sparse trajectory execution independently checks coherent inputs.
The literal source tensor supplies the expected logical columns.

The source has an inactive-input defect. For width two, modulus three and all
controls zero, forward column one maps to row two while column two is zero.
The inverse has the reversed witness. Forward inactive input two violates clean
release and the native certificate rejects it. This source decomposition is not
a universally valid controlled identity. No universal clean-work or unitary
claim covers that invalid sector, and the reference has not been corrected.

## Resource accounting

Measured primitive counters are recorded independently from QECGatesCost in
`ftqc-reference-env/g2-nested-modular-resources-20261129.json` in the external
working ledger. Tests compare measurement counts and total T equivalents;
reset and conditional instruction sites remain measured implementation counts.
For width two and modulus three, both directions have these separate counts:

| Controls | Emitted primitive sites | Source model |
| --- | --- | --- |
| 2 | CCX8, H45, T30, Tdg30, CX119, S15, CZ15, measure15, reset15 | Total T92, measurement15 |
| 3 | H108, T72, Tdg72, CX253, S36, CZ36, measure36, reset36 | Total T144, measurement36 |

Reserved clean capacity is not a peak-qubit estimate. A conditional instruction
site count is not a branch-specific executed gate count.

## Remaining complete-file gaps

Nested ModAdd and ModSub, inverse CModAdd and the per-compilation curve control
context remain required before ec_add.py/ec_add_r.py can close. Forward nested
CModAdd raises an original array-index TypeError; its inverse exposes a real
fourteen-call body and must be implemented independently. Available coordinate
and product stages, six-call ECAdd and five-call window roots must retain their
actual child graphs. The directional, lookup and dirty-multiplier refusals are
recorded separately rather than used to hide available source paths.

## Repeated inverse addition and modular shells

The next dependency batch extends the existing generic inverse Add/CAdd owners.
Both inner CAdd polarities retain literal repeated control callbacks, including
actual controlled directional-And refusals. Source roots at widths one, two
and three expose respectively six/sixteen/twenty-four calls for inverse Add
with one wider target; inverse CAdd exposes ten/twelve/fourteen calls. Two and
three added controls keep those root structures and all available descendants.
These Programs are not claimed physically executable when source-refused leaves
remain.

The modular owner composes those inverse children with the already accepted
comparison and recursive constant-load owners. A second outer control retains
seventeen ModAdd calls in both directions and fourteen inverse CModAdd calls
for either inner polarity. Ordinary forward ModAdd uses the original CAdd
specialization; generic inverse control never substitutes that specialization.
Forward nested CModAdd's original array-index TypeError remains unavailable.
The same distinction is preserved inside the five-call ModSub/CModSub shells:
the parent shell remains explicit, and a declaration marks only the child whose
original decomposition fails. No empty executable child replaces that refusal.

The stored Always(Add/inverse) dependencies are reused only after complete
native definition equality. Their independent Split scheduling does not imply
ordinal source-call equality, so they are compared as previously accepted exact
owners. Primitive, complex-amplitude and work-cleanliness evidence for unchanged
owners is reused. The new wider roots remain call-graph artifacts with genuine
unresolved leaves; no new whole-circuit primitive count, measurement-branch
certificate or clean-work promise is inferred from their resource models.

The source tests are `test_repeated_inverse_addition_source.py` and
`test_repeated_modular_addition_source.py`. Constructor propagation, unresolved
modulus routes and the curve compilation context still require the next batch.
