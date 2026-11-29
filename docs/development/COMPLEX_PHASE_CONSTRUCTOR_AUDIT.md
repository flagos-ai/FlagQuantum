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

## Remaining complete-file gap

Q-0564 remains open. Explicit `Controlled(phase, ctrl_spec)` transport currently
requires one scalar positive QBit. Original noncanonical explicit negative,
array, integer-word and heterogeneous total-control parents can have available
stored decompositions; their source per-child control-system choices must be
bound before accepting the whole file. The ordinary ControlledViaAnd predicate
constructor is implemented and cannot substitute for this different parent.
No parent count is added for this dependency batch.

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
the four resource-model comparisons. This removes the shared layout obstacle,
but does not yet bind the phase constructor's nondefault selected children.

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
No physical lookup body or emitted gate is changed. The remaining total-control
transport gap above stays open.
