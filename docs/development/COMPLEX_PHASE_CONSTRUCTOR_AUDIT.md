# Complex phase constructor transport

Reference: unchanged Qualtran v0.7.0 at
`bcb17bb25360ed68ce3bc084645db3e929799389`.

## Ownership and interface

`ecosystem/cirq/_complex_phase_constructor_library.py` binds the original
component-library constructors through the ordinary native resolver. Exact
encoder and selected positive-control pairs are supplied explicitly. The
catalogue retains complete immutable definitions within one resolution; it
never infers an inverse or a custom control system from a signature.

`_complex_phase_ownership.py` owns replay of actual child controls and fresh
SSA adjoints, including predicate compute/erase pairs. `_complex_phase_stages.py`
owns normalized named Bloq phases. Compiler owns register layouts, exact graph
transforms, lookup and the explicit physical realizations. External SDK objects
remain outside canonical IR. Normal use remains `circuit.append(op)`.

Root targets follow declared target order, row-major elements and MSB-first
bits. Each root allocates its encoded targets and phase outputs, invokes its
actual encoder/lookup/phase/erase calls, then releases owned work. Borrowed
spectators remain caller-owned. Child measurement work is independent of these
root lifetimes.

## Two original source protocols

The literal `decompose_from_registers` SDK stream and normalized
`decompose_bloq` calls are distinct original protocols. Existing generator
snapshots remain with `_complex_phase_library.py`; they are not relabeled as
named Bloq decomposition evidence.

Normalized constructor transport retains S/T specializations, zero-sign
ControlledViaAnd, named CZPow and its three-call And/phase/erase body. For bits
beyond S/T, the zero-sign positive child is also a named CZPow, not a raw SDK
controlled-Z substitute. Recursive stage checks use unchanged source parents
through bit 31 and three external control depths. Source-selected exponents,
operands, directional outputs and complete native child definitions are checked.

The source ArcTan and controlled directional And/predicate atoms provide no
body. Native bounded lookup and measured And realizations are explicitly
separate physical implementations. Their emitted primitive inventories are not
claimed as source primitive streams or source default prices.

## Implemented transport

Original shallow and depth-one libraries retain exact byte roundtrips. Ordinary
and explicit adjoint, positive scalar controls, negative/grouped predicates,
repeated controls and mixed adjoint/control words retain actual root operands.
Successive adjoints are regenerated from the current stored graph; swapping
cached forward/inverse entries alone loses the source ordering of independent
bookkeeping. Three-control and negative/grouped combinations cover full public
complex columns, arbitrary borrowed spectators, all-history erasure certificates
and zero private work. Small directional predicate images also exhaust raw
histories against the original classical callback, including packed words.

An actual mixed constructor runs through normal append and the CPU trajectory
runtime with source SDK imports disabled. Disabling SDKs restores only the
patched module entries, preserving PyTorch's valid lazy registrations.

## Complete-file constructor closure

The former positive-only guard is removed. Explicit negative, array,
integer-word and heterogeneous total-control parents now retain the original
per-child control choices. Existing signed-phase predicates merge the new
clauses; lookup and CZ children use their original selected predicate and
positive-control components. The parent still traverses the stored calls. It
does not substitute one whole-oracle predicate for this source parent.

An explicit encoder control owner supplies the custom encoder's selected
definitions. The resolver never infers that choice from an ABI, and rejects a
missing owner. Fresh adjoints preserve these owners. Twelve mixed and repeated
constructor words verify control before/after inverse and existing controls.
The four descriptor families cover precision zero, one and three, at library
depth zero and one. Their root and available predicate child graphs retain
source operands. Complete complex columns include both borrowed spectator
states and all-history erasure certificates. The small negative-control and
its inverse exhaust all 128 measurement histories on a complex superposition.
Actual mixed-word execution also passes ordinary append and CPU trajectories
with all source SDK imports blocked.

This completes the previously identified Q-0564 constructor gap. Together with
the published original test, wide-word lookup, private encoder, named stage,
exact cleanup and model evidence, the file is eligible for faithful-source
acceptance. Source limitations below remain separate; no original primitive
body is invented for opaque arithmetic or directional controlled-And atoms.

The shared stored-call transform now accepts ordered quantum control layouts,
including negative scalar, shaped-bit, packed-word and heterogeneous child
owners. It carries original register elements without splitting nominal words,
repacks only at explicitly supplied child interfaces, and restores each root
shape. The selected child owns activation semantics; the graph transform does
not infer them. Default scalar control remains unchanged.

Two source-selected Hadamard calls verify each of the four layouts against the
unchanged total-control parent: exact signatures and call operands, every
complex operator column, every small measurement history, and zero private
work. Actual measurements are zero, two, two and four respectively; actual
T/T-adjoint counts are zero, eight, eight and sixteen. Original model And and
measurement categories agree separately. The existing controlled-H primitive
is retained; these rows do not claim a primitive decomposition for it.
The shared-control and local integration cohort passes 113 cases, followed by
the four resource-model comparisons. The subsequent constructor batch binds
the phase constructor's actual nondefault selected children as described above.

Symbolic precision is outside the source class's declared int field and its
parent/model fails on p or p+1. The raw library codec still preserves those
values. SymPy Integer precision also retains its recorded raw-object Split
failure; its original wire projection canonicalizes it to a Python integer.
Source default-32 SDK accuracy, 63/64-bit scalar codec overflow, source control
and junk ABI limitations, and failed controlled-And estimates remain separate.
No source file is changed and no unavailable body receives a zero estimate.

## Verified publication evidence

The affected dependency/constructor batch passes 445 cases; independent Cirq1.6
passes 281 constructor/stage/predicate cases. The 244-case existing component
and local integration cohort also passes. Strict typing covers sixteen changed
Python files, with formatting, architecture, IR, API and interop contract checks.
All original dependency files remain unchanged. Reference mode requires actual
Qualtran0.7.0 and Kickmix0.1 with Simulator; no missing native reference silently
skips. Constructor resolution blocks Qualtran, Cirq and Kickmix imports after
capturing the explicitly supplied encoder definitions. A mixed negative and
positive constructor then runs through ordinary append and dynamic trajectories
with all three SDKs blocked. Module blocking restores only changed keys, so
PyTorch's lazy registrations survive the test boundary.

`g2-phase-native-dependency-resources-20261129.json` separates measured native
instructions from original model results. The named Bloq profile has these
representative rows; private peak excludes the public ports.

| Profile | Precision | Actual T/T-adjoint | Actual measurements | Actual private peak | Original model |
|---|---:|---:|---:|---:|---|
| Forward | 1 | 4 | 1 | 4 | Measurement1, peak5; opaque ArcTan multiplicity remains symbolic |
| Forward | 3 | 16 | 4 | 6 | Measurement4, peak13; opaque ArcTan multiplicity remains symbolic |
| One positive control | 3 | 72 | 18 | 7 | Default controlled-And model refuses |
| Two positive controls | 3 | 168 | 42 | 8 | Default repeated controlled-T model refuses |
| Controlled grouped predicate | 1 | 88 | 22 | 7 | Default source model refuses |

Existing independent native estimates match all seven original categories and
peak for the successful precision1/3 queries with explicitly supplied encoder
estimates and SDK imports blocked. These matches do not equate the native
lookup's physical work with the original opaque arithmetic estimate.

Sixty direct stage comparisons cover both directions, zero through two external
controls and magnitude indices0/1/2/7/31. In particular, the source's high-index
zero-sign stage calls a named CZPow; the native stage is matched literally to
that shared measured component, not to its equal-unitary raw SDK cphase view.
The complete original generator gate profile stays in its existing owner.

## Zero-precision source estimate follow-up

The original precision-zero query succeeds for the whole phase and its mean
consumer. Native estimates now admit that case and omit the nonexistent
phase-And scratch from their peak expression. Three original widths agree in
all seven categories and peak; the original peak is twice the encoder width
plus one. Signed mean powers at precision zero pass the same original-model
comparison. The combined source-stage/direct-consumer cohort passes139cases.
No physical lookup body or emitted gate was changed in that model follow-up.
The subsequent constructor closure above supersedes its open transport gap.

## Nondefault constructor verification and resources

The concentrated existing constructor/stage/control cohort passes 331 cases.
The final new family/nested/ownership cohort passes 37, with two exhaustive raw
branch cases and two actual append cases. The independent Cirq 1.6 profile
passes all 41 affected cases. The existing component and local integration
cohort passes 244. Factoring the common phase-atom owner preserves all 60
published stage Programs literally. Strict typing, formatting, architecture,
IR and API checks pass; all twelve locked dependencies remain unchanged.
The existing dependency-policy backlog remains 576 findings in 367 files;
the comparison against the published test source adds no findings or waiver.

Actual native inventories are separate from original estimates:

| Explicit controls | Precision | Actual T/T-adjoint | Actual measurements | Actual private peak | Original modeled total peak |
|---|---:|---:|---:|---:|---:|
| Negative scalar | 0 | 8 | 2 | 3 | 4 |
| Negative scalar | 1 | 28 | 7 | 5 | 7 |
| Negative scalar | 3 | 72 | 18 | 7 | 14 |
| QBit array | 0 | 24 | 6 | 4 | 6 |
| QBit array | 1 | 52 | 13 | 6 | 9 |
| QBit array | 3 | 112 | 28 | 8 | 16 |
| Unsigned word | 0 | 24 | 6 | 4 | 6 |
| Unsigned word | 1 | 52 | 13 | 6 | 9 |
| Unsigned word | 3 | 112 | 28 | 8 | 16 |
| Word plus QBit | 0 | 40 | 10 | 5 | 8 |
| Word plus QBit | 1 | 76 | 19 | 7 | 11 |
| Word plus QBit | 3 | 152 | 38 | 9 | 18 |

At precision one and three, original QEC category queries refuse the opaque
controlled-And model. At precision zero they succeed: all four estimate two
Toffolis; negative scalar estimates eight Cliffords, array/word estimates four
Ands, four Cliffords and four measurements, and heterogeneous estimates eight
Ands, forty Cliffords and eight measurements. Other categories are zero.
These original opaque arithmetic estimates are not prices of the native lookup
realization. Actual private peaks exclude public ports; original total peaks
include them. Source refusals are not zero estimates or primitive-count matches.
The full gate counters, original estimates and source errors are in
`g2-phase-nondefault-resource-rows-20261129.json`.

## Toffoli control-selection dependency correction

A subsequent dependency review found that the source Toffoli control getter
merges its existing positive two-bit clause with newly supplied control clauses.
The native phase ownership context previously treated that case as a separate
predicate. The shared X-family owner now preserves the original array clause,
prepends additional scalar clauses in source order, and delegates selection to
the existing exact predicate owner. This changes internal ownership only; no
Core instruction, public entry point or source file is changed.

Twelve direct cases cover two through four existing controls with negative,
array, packed-word and heterogeneous extra controls. Root calls and operands,
all complex operator columns, all-history erasure certificates, zero private
work, actual T/measurement inventories and separate source And/measurement and
peak models agree. Two complete phase constructor cases exercise the same
dependency through the ordinary resolver and exact inverse. These fourteen
focused cases pass, with strict typing on all three changed Python files.

An additional bounded intake records NN, NNA, NG, NGA, NCN, NCNA, NNC and NNCW
wrapper paths separately in g2-phase-nested-predicate-intake-20261129.json.
Seven source-success paths match native root calls. NCNA fails in the unchanged
source with a missing ctrl1 Soquet; it is not counted as native execution proof.
Root intake is distinct from the complete amplitude and branch certificates.
This dependency correction does not add a second acceptance of Q-0564.

The final combined constructor/stage regression passes all 330 cases in
266.44 seconds. Strict three-file typing, Black/Ruff, ecosystem scope and
architecture checks pass. Thirty-five frozen reference blobs remain identical;
the dependency-policy comparison retains the same 576 findings in 367 files
without adding diagnostics or changing a checker. Original serialization
deprecation warnings remain visible.
