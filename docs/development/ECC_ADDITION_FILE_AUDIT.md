# Reversible elliptic-curve addition

The reference is the immutable Qualtran v0.7.0 commit
`bcb17bb25360ed68ce3bc084645db3e929799389`. The batch covers
`ec_add.py`, its tests and tutorial, and their direct arithmetic dependencies.

## Stored constructor and direct dependency closure (2026-11-27)

All seven original constructor identifiers now resolve through native typed
owners. The six stages retain 20, 24, 24, 28, 16 and 61 literal calls at width
three; the ECAdd root retains its six calls and bystanders. Actual original
libraries at levels 0, 1 and 2 resolve with SDK imports blocked. The unchanged
symbolic example remains a declaration; the original five-bit/modulus-seven
example has the complete six-call body. Extra constructor fields and incorrect
signatures reject. A registration is not full source-file acceptance.

Compiler owns one module per stage and the root, with one shared source word-copy
loop. Algorithms continues to own the seven signatures. Ecosystem translates
foreign fields and configures existing predicates, arithmetic and exact inverses.
The required adjoints were added to the existing linear-comparison, modular-add
and modular-double owners. Nine complete forward Programs remain identical to
the pre-batch snapshot. Both signed and unsigned exact comparator inverses have
source evidence, including the complete signed three-bit complex operator.

Coordinates are MSB-first Montgomery words without an embedded modulus in the
outer declarations. Stage one transfers five RIGHT flags; stage two transfers
RIGHT lam. Stage five consumes LEFT lam, and stage six consumes all five LEFT
flags. Kaliski and doubling may physically release and rebind data. Explicit
input-pool ownership and workspace-output transfer remain required; consumers
use the returned output layouts. No ownership guard or public operation signature
was weakened. The existing `circuit.append(op)` path stays available; the typed
replacement is also appended and executed with Qualtran, Cirq and Qiskit blocked.

### Complex channels, cleanup and resource scope

All 81 flag inputs, 243 slope inputs, 486 coordinate inputs, 72 product inputs
(including every dirty three-bit y), and 486 inputs satisfying the slope-release
promise pass. Flag cleanup and the complete root cover all 16 point pairs on the
recorded modulus-three curve. Actual primitive And obligations and lookup
outcome phase coefficients certify every erasure history on these domains.
Two sparse complex executions independently compare the complete output support.
The original control leaves additionally compare primitive operands and feedback
on all 1,024 dirty logical inputs each. Private work and consumed logical storage
return to zero on the recorded promises; logical RIGHT outputs remain live.

The source QROAM adjoint is model-only. Its native measured implementation adds
24 measurement events per width-three product versus the historical reverse
lookup route. The five products in the complete chain add 120 H, 120 measurements,
120 conditional X and 60 conditional Z and remove 60 CX, with unchanged T-family
and CCX counts. There is no asserted upstream physical stream through the absent
lookup-adjoint body. Comparable source calls and primitive dependencies are
checked at their actual boundaries. Lookup phases are retained until actual
feedback cancels them; missing or incorrect feedback fails the certificate.

The following counts are measured from the typed width-three/modulus-three
Programs, with multiplication window one. CCX remains an emitted primitive.
Source default T estimates use four T per Toffoli and CSwap; the literal exact
CSwap implementation uses seven T. Estimates are never substituted for emitted
counts. Source and native live peaks agree in these fixtures.

| Component | Emitted instructions | Emitted T/T† | Emitted CCX | Emitted measurements | Source default T estimate | Source measurements | Native/source peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flags | 665 | 112 | 0 | 28 | 112 | 28 | 21/21 |
| Slope | 13,742 | 3,056 | 6 | 494 | 2,576 | 470 | 55/55 |
| Coordinates | 3,174 | 544 | 0 | 160 | 544 | 136 | 35/35 |
| Products | 3,257 | 572 | 0 | 191 | 572 | 143 | 27/27 |
| Slope cleanup | 13,529 | 3,016 | 3 | 484 | 2,524 | 460 | 54/54 |
| Flag cleanup | 1,949 | 340 | 10 | 85 | 380 | 85 | 26/26 |
| Complete root | 36,316 | 7,640 | 19 | 1,442 | 6,708 | 1,322 | 58/58 |

### Retained failures and verification

The original modulus-five infinity witness still releases f1=1. A direct sparse
execution preserves the correct coordinates and that dirty physical flag; the
source final-stage classical graph rejects its Free. The lease is located using
the actual flag binding, not the scheduler's release order. The five-bit/window-
five reduction witness still produces y=27 where the one-level callback gives
1. These are retained failures, not successful cleanup. Other original coordinate,
release, parameter, larger-input and symbolic aggregate-model boundaries below
remain unwaived; Q-0457 and Q-0460 stay open.

The final concentrated snapshot passes 175 cases in each actual Cirq 1.7.0 /
Qiskit 2.5.0 and Cirq 1.6.1 / Qiskit 2.0.0 profile, with the real Qualtran 0.7.0
and Kickmix 0.1 Simulator asserted. Local integration passes 145 cases. Twenty
Python files pass strict typing, formatting, owner scopes, language, architecture,
IR and public API checks. Twenty-seven frozen source/test and direct-dependency
blobs match the locked inventory. Prior full
original tests, slow classical matrices and notebook receipts are reused rather
than rerun. `g2-ecc-complete-resources-20261127.json` records all seven inventories;
`g2-ecc-forward-compatibility-20261127.json` records unchanged complete Programs.

## Stage one

The operation reads four big-endian Montgomery residues `a, b, x, y` and
returns them unchanged. It owns five zero-initialized outputs in source signature
order: `f1, f2, f3, f4, ctrl`. The predicates are `a == x`, `b == -y mod p`,
the two zero-coordinate pairs, and all-zero `(f2, f3, f4)`. The temporary negation
and restoration of `y` follows the source order. The caller separately provides
`2n` zeroed scratch qubits and `2n - 1` reusable measurement slots. The
source's all-ones modulus still fails the `p+1` constant load.

The original full test file and unchanged 11-cell notebook have executed. All six native stages and the composed primitive trace have evidence below. The implementation and test rows remain open for the listed source defects and wider-window physical boundaries.

### Stage one evidence

- Bound all seven operation bodies from their locked Soquet connections, including
  the negation/restoration of `y` and both all-zero coordinate checks. Compared
  wire order, gate operands and feedback slots at widths 2, 3, and 5. The
  reference graph permits independent operations to move; the native circuit
  follows source construction order while reusing one workspace.
- At width 3 and modulus 3, all 81 residue quadruples agree with the source
  callback. The per-AND certificate proves equal normalized complex output on
  every erasure branch and zero scratch. Three complete sparse executions on
  reversed wire bindings reproduce the full complex state.
- At width 3 and modulus 5, the emitted stream has 225 CX, 136 X, 84 H,
  56 T, 56 T†, 28 S, 28 conditional CZ, 28 measurements and 28 resets.
  The source model reports 28 AND, 213 Clifford and 28 measurements, with
  a 21-qubit modeled peak. The fixed native layout reserves 23 wires,
  including the five result flags and six scratch wires. The model can
  schedule zero-state allocations at their first use.
- The focused dependency regression passed 1,248 tests. Strict typing,
  formatting, team scope and architecture, IR and public API checks passed.

## Stage two

The native slope stage consumes the two through flags and five big-endian
Montgomery words, and writes the fresh `lam` output. It follows the source
subtractions, Kaliski inverse, dirty windowed multiply, and the two slope
selection loops. The equality predicate stays live through slope selection and
the negative-control update of `f1`. The adjoints consume the original inverse
history and multiplication index/reduction outputs. The original `x` word is
restored to its physical port; integration tests check zero on every work wire.

At width 3 and modulus 3, composing the flag and slope stages on reversed
physical wire bindings matches the source's first two stages for all 243
coordinate/tangent combinations. The per-AND certificate verifies all 498
erasures on this domain; two complete sparse executions compare complex states
with phase-sensitive inputs. The negative-controlled equality was compared
independently for primitive order on each wire, operands and feedback. The
existing component regressions cover the two subtractions, both inverse and
both windowed multiplication directions.

| Width, modulus, window | Native emitted operations | Source model |
|---|---|---|
| 3, 3, 1 | 3,056 T/T†, 6 CCX, 470 measurements, 71 bound wires | 470 AND, 6 Toffoli, 168 CSwap, 3,175 Clifford, 470 measurements, 55 peak qubits |
| 5, 13, 5 | 8,296 T/T†, 10 CCX, 1,194 measurements, 131 bound wires | 1,166 AND, 26 Toffoli, 480 CSwap, 8,407 Clifford, 80 T, 1,166 measurements, 97 peak qubits |

The measured adjoint streams and static workspace reservation explain why
primitive counts and modeled counts need their own columns. The first row has
5,920 CX, 1,746 H, 1,062 X, 470 S, 470 conditional CZ and 470 resets in addition
to the listed T/T†, CCX and measurements.

Two observable source boundaries remain:

- For `n=3, p=3, window=1, f1=ctrl=a=b=lam_r=0, x=y=1`, the high-level callback
  reports `f1=0`; the original one-level decomposition and the native circuit
  both produce `f1=1`, with zero slope.
- For `n=5, p=13, window=5, f1=a=b=lam_r=0, ctrl=1, x=2, y=9`, the source
  Kaliski inverse supplies 5 to the multiplier. Its decomposed multiply on
  `(5,9)` reaches 27 via the locked +p final reduction, and the circuit selects
  27. The stage callback and the one-level graph invoking the high-level child
  method both report 1. The native stage preserves the decomposed behavior.
  This leaves full mathematical curve-addition parity open.

## Stage three

The controlled coordinate update computes the dirty Montgomery product
`x * lam`, subtracts it from `y` under `ctrl`, and consumes the product and
its retained indices and reduction bit in the adjoint. The same layout
helper now serves stages two and three. A second chain copies `a`, doubles
the copy, adds `a`, and conditionally adds the resulting `3a` to `x`.
Add-adjoint and double-adjoint clear the temporary before the final XOR.
The double result uses the source's rotated word. Its former most
significant bit is in the returned work tuple until the adjoint restores
the original ordering.

At width 3, modulus 3 and window 1, the complete gate dependency order,
operands, including the rotated word, and measurement feedback agree with
the locked component bodies. All 243 initial residue/tangent combinations
through the first three stages match the source composition. The channel
certificate checks all 634 measurement erasures and zero work; two sparse
executions check full complex amplitudes on permuted physical wires. At width
4 and modulus 5, 250 inputs exercise both control values and nonzero tripling
with the source slope relation. The zero-control branch preserves both
coordinates and the remaining inputs.

| Width, modulus, window | Native emitted operations | Source model |
|---|---|---|
| 3, 3, 1 | 544 T/T†, 1,454 CX, 408 H, 152 X, 136 S, 136 conditional CZ, 136 measurements and 136 resets; 40 bound wires | 136 AND, 910 Clifford, 136 measurements, 35 peak qubits |
| 4, 5, 1 | 824 T/T†, 206 measurements, 50 bound wires | 206 AND, 1,334 Clifford, 206 measurements, 44 peak qubits |
| 5, 13, 5 | 1,408 T/T†, 312 measurements, 83 bound wires | 284 AND, 16 Toffoli, 80 T, 2,348 Clifford, 284 measurements, 76 peak qubits |

For width 5, modulus 13 and window 5, `ctrl=1, a=b=0, x=5, y=1, lam=9`,
the locked multiplication's decomposed result is 27 with reduction flag 1.
This supplies an out-of-residue operand to the controlled subtraction.
The primitive execution returns `y=6`, while the source stage callback
returns `y=0`. The measured native branch preserves the amplitude and returns
all temporary wires to zero. This is a counterexample for the executable
arithmetic chain outside the multiplication-to-subtraction residue promise.

## Stage four

The native stage copies the slope into a separate word before squaring.
It subtracts the rotated square from `x`, runs the multiplication adjoint
with its original index and reduction outputs, and clears the copy.
A second paired multiplication uses the updated `x`; the product is XORed
into `y` before clearing the multiplication history again. The two products
share the same workspace, and the input slope is preserved.

At width 3, modulus 3, window 1, the locked source component bodies agree
with the complete emitted sequence on wire order, operands and feedback.
The certificate verifies all 72 width-3 and 400 width-4 inputs with residue
`x` and slope and arbitrary `y` against the source decomposition. Sparse
executions compare full complex amplitudes and zero workspace. The first
four stages also compose on permuted wires for all 243 small-domain input
tuples, with all 777 erasures certified and complete sample amplitudes.

| Width, modulus, window | Native emitted operations | Source model |
|---|---|---|
| 3, 3, 1 | 572 T/T†, 1,437 CX, 429 H, 103 X, 143 S, 143 conditional CZ, 143 measurements and 143 resets; 35 bound wires | 143 AND, 789 Clifford, 143 measurements, 27 peak qubits |
| 4, 5, 1 | 964 T/T†, 241 measurements, 45 bound wires | 241 AND, 1,300 Clifford, 241 measurements, 35 peak qubits |
| 5, 13, 5 | 1,964 T/T†, 411 measurements, 77 bound wires | 355 AND, 32 Toffoli, 160 T, 2,991 Clifford, 355 measurements, 65 peak qubits |

Two source behaviors are recorded separately. For `(x,y,lam)=(0,1,1)`
at width 3 and modulus 3, the source callback returns `(1,2,1)` and the
decomposition returns `(1,3,1)` because the final operation is XOR. The
native stream follows the decomposition. For `(12,0,9)` at width 5,
modulus 13, window 5, the physical square is 7 and the updated coordinate
is 5. The lowered product `(5,9)` is 27; the native state therefore has
`y=27` and zero work. The one-level source composition uses the child's
high-level result 1 and yields `y=1`.

## Stage five

The slope cleanup owns a consumed `lam` port and keeps `lam_r` through.
The Kaliski inverse and window multiplication retain their physical output
and history roles until the literal adjoints clear them. The first slope XOR
uses per-bit two-control X gates. The tangent XOR uses a shared predicate
with the scalar control first and the big-endian inverse word second,
active on `(1, 0...0)`. The source then frees the slope. After both
adjoints, the circuit applies controlled negation, adds `a` and conditionally
subtracts `b` in source order.

The source implementations of both slope selectors agree with the native
primitive dependencies, operands and feedback at width 3. The first five
stages were appended on reversed wires for every point pair of
`y^2=x^3+x+1` over fields of size 3 and 5, including infinity and encoded
tangents. All 16 and 81 pairs respectively match the source decomposition.
The channel certificate establishes zero slope and work on every erasure
branch. Four sparse executions also compare the full complex state.

| Width, modulus, window | Native emitted operations | Source model |
|---|---|---|
| 3, 3, 1 | 3,016 T/T†, 3 CCX, 5,842 CX, 1,716 H, 1,040 X, 460 S, 460 conditional CZ, 460 measurements and 460 resets; 69 bound wires | 460 AND, 3 Toffoli, 168 CSwap, 3,121 Clifford, 460 measurements, 54 peak qubits |
| 4, 5, 1 | 5,200 T/T†, 4 CCX, 768 measurements, 88 bound wires | 768 AND, 4 Toffoli, 304 CSwap, 5,190 Clifford, 768 measurements, 69 peak qubits |
| 5, 13, 5 | 8,224 T/T†, 5 CCX, 1,176 measurements, 129 bound wires | 1,148 AND, 21 Toffoli, 480 CSwap, 80 T, 8,307 Clifford, 1,148 measurements, 96 peak qubits |

For `ctrl=1, a=0, b=1, x=y=lam_r=0, lam=2` at width 3 and modulus 3,
the slope promise fails. The source decomposition rejects `Free(2)`. The
bound native wires retain the slope 2 and the primitive execution preserves
its complex amplitude while clearing scratch. The classical stage callback
omits the consumed slope; it cannot certify that it was erased.
The arbitrary-residue intake independently found 32 such rejected tuples
out of 243 after the first four stages.

## Stage six and the composed operation

The last stage unsets the common control, applies the four ordered
three-word zero predicates and restores the right-infinity coordinates via
controlled XOR. Two independent `f1 & f2` conjunction lifetimes control
the coordinate subtraction and addition. The source equality and final
fanout-and-erase sequence act on the five logical flags. The primitive
comparison covers all four three-word predicates and their first-use
control order and feedback. The controlled arithmetic, concatenated
equality and multi-And use the previously verified component bodies.

The user-facing operation appends all six steps with one
`circuit.append(op)`. It binds five Montgomery through registers in source
order and reserves the five flags and slope beside the largest local
scratch requirement. It preserves the actual source release operands when
a source promise fails. The one-level symbolic signature and all six
weighted call-graph edges were independently checked against Qualtran.

The curve (y^2=x^3+x+1) gives two independent input sets. At modulus 3
all 16 point pairs match the affine point formula and clear the flags,
slope and scratch. At modulus 5 the 81 native outputs match the staged
source decomposition, including its actual flag values at `Free`.
The source rejects 18 pairs because a flag reaches `Free` nonzero, and
its staged coordinates disagree with the high-level callback for 12
pairs. For example, infinity plus `(2,1)` returns the right coordinates
and retains `f1=1`. Adding `(0,1)` to `(2,4)` produces `(2,4)`
in the staged source and `(4,3)` in the affine callback. Width 4 has
Montgomery factor 1 modulo 5 in this example. The native primitive
certificate covers all 97 pairs across all erasure branches. Sparse
executions additionally check full complex amplitudes on permuted wires.

| Width, modulus, window | Native emitted operations | Source model |
|---|---|---|
| 3, 3, 1 | 7,640 T/T†, 19 CCX, 15,590 CX, 4,638 H, 2,781 X, 1,322 S, 1,322 conditional CZ, 1,322 measurements and 1,322 resets; 74 bound wires | 1,322 AND, 19 Toffoli, 336 CSwap, 8,783 Clifford, 1,322 measurements, 58 peak qubits |
| 4, 5, 1 | 12,864 T/T†, 24 CCX, 26,048 CX, 7,672 H, 4,109 X, 2,152 S, 2,152 conditional CZ, 2,152 measurements and 2,152 resets; 93 bound wires | 2,152 AND, 24 Toffoli, 608 CSwap, 14,143 Clifford, 2,152 measurements, 73 peak qubits |

## Tutorial and acceptance

The [native tutorial](../../examples/notebooks/register_elliptic_curve_addition.ipynb)
preserves the two source declarations, graphical signatures, one-level call
graph and leaf counts. It also binds the verified small example and reports
emitted operations. The six executable cells and both SVGs pass in a fresh
kernel with reference packages forbidden. This closes the tutorial row.
The implementation and test rows stay open for the observed source defects, wider-window physical arithmetic, independent symbolic aggregate resources and external execution boundaries. The original slow matrix is now covered as described below.


## Complete classical callback file closure — 2026-11-21

The top-level operation and all six stage owners now provide `classical_values`
in source right-port order. Their Montgomery conversion, slope selections,
coordinate overwrites, consumed slope and final flag overrides follow the frozen
`on_classical_vals` methods. The callbacks reuse the native point and Montgomery
owners. Physical `make_on`, signatures and workspace requirements retain their
independent execution path and source release promises.

The original slow matrix supplies all 504 input tuples at widths 7 and 8,
modulus 17 and every dividing window. Each tuple compares all seven native
callbacks against the unmodified source methods and the original one-level
composition. A separate example runs with reference imports forbidden. Both
source files are checked by Git blob identity before the matrix runs.
The unchanged original suite reports 1,099 passed, one notebook deselected and
one expected failure. The expected failure is the original serialization fixture
policy for ECPoint, not a demonstrated serialization error. Existing native
complex-state, measurement-history, workspace and primitive/model evidence is
reused. Numerical callbacks emit no physical gates or workspace, so they add no
primitive count and do not certify erasure.

Actual ECAdd, ECAddR and ECWindowAddR factory intake covers forward, adjoint and
additional-control objects. All nine shallow declarations enter the owned
component library. Deeper paths expose the original NumPy uint8 serializer,
controlled-And decomposition and missing scalar physical decomposition. The
controlled window graph also exposes distinct Montgomery Split/Join source
objects that serialize to the same owned declaration. This is a separate
Ecosystem dependency with a recorded reproducer, not accepted physical execution.
Receipts are `g2-ecc-foreign-intake-20261121.json` and
`g2-ecc-live-collisions-20261121.json` in the reference evidence directory.

Q-0457 and Q-0460 remain open. The callback matrix completes the original slow
logical domain. It does not remove the modulus-5 dirty-release and coordinate
counterexamples, wider-window primitive differences, independent symbolic
aggregate model gap or external graph execution boundaries.

## Parameterized source resource declarations, 2026-11-28

The Algorithms-owned `elliptic_curve_addition_model.py` now implements all seven
build_call_graph responsibilities. It preserves concrete versus HasLength control
patterns, Montgomery dtype metadata, separate moduli, multiplication windows,
forward/uncompute identities, exact Adjoint wrappers and complete structured
CtrlSpec array shapes/values. No new resource node class or IR schema is added;
the common SymbolicCallGraph owns traversal and aggregation. The existing
EllipticCurveAddition operation consumes this model through source_call_graph;
the label-only tutorial graph is preserved exactly.

Six concrete/symbolic profiles compare every ordered direct declaration for all
seven owners, including symbolic integer constants. Independent symbolic leaf
prices verify weighted aggregation. All seven QEC categories additionally agree
with original root/stage queries when their leaf price policy is explicitly
supplied. Those reference rates are declared conformance inputs, not a claim of
independent native default Montgomery pricing. Symbolic width/concrete window
one succeeds upstream; symbolic window itself currently raises TypeError in its
QEC query. An available source formula is not relabeled as an absent body.

Two complete existing flat append traces (n3/mod3 and n4/mod5) retain every
instruction and physical binding wire against published f765ed390. Typed
Compiler bodies and Ecosystem constructors are unchanged, so their 175/165 SDK,
145 integration, all-branch complex/cleanup, 27 frozen dependency and nine exact
Program receipts remain applicable. New graph queries emit no physical gates,
measurements or workspace. Existing typed primitive and declared category tables
above remain separate.

The complete controlled ECWindow root has five source calls, but its generic
controlled RIGHT-output QROAM child explicitly refuses decomposition. Scalar
ECAddR has no source body or QEC decomposition. These refusals were re-observed
without reference edits in g2-ecc-complete-refusals-20261128.json. They cannot
certify a clean controlled gate stream. Parent closure still requires individual
review of native invocation breadth and any successful source numerical domain;
this resource module alone does not automatically accept the source parents.

## Numerical invocation and symbolic root gaps found during closure

Read-only source-success/native-failure probes found numerical callbacks at
n2/mod3, n3/mod5 and n3/mod7 blocked by the physical CurveWindowProduct constructor.
Simulation now owns all seven pure value functions plus shared affine point
addition, independently of those gate-width promises. Existing operation classes
reuse these functions; their physical guards remain unchanged. The point wrapper
retains the original identity-object returns and inconsistent-curve diagnostic.
All source right-port orders, consumed fields, numeric casts and inverse failures
are retained. These numerical paths emit zero primitives and measurements and
carry no private quantum workspace.

The existing504 original callback tuples still pass for all seven owners. New
narrow-word profiles compare every point pair on the recorded small curves,
all seven actual source callbacks and SDK-free evaluation. An explicit failed
inverse is preserved. Complete existing flat physical traces and binding wires
remain equal against f765ed390 after delegation. Point lookup/constructor,
classical, parameterized model and package regressions are concentrated together;
unchanged large quantum channel certificates are reused.

A second source probe found that symbolic n has a valid six-call ECAdd root even
though each of its six stage decompositions explicitly refuses symbolic n. The
Ecosystem root factory now retains those six typed calls and the six truthful
stage declarations instead of replacing the whole root by an empty header.
Original serialized depths0/1, operand predecessors, body refusal and SDK-free
resolution compare directly. This creates no physical symbolic execution.

The broader symbolic probe also identifies available stage bodies for fixed n
with symbolic modulus or symbolic multiplication window. Existing factories
still leave those stage declarations bodyless. Their20/28/28/34/18/65available
calls need native logical dependency closure. Those are real native gaps, not
upstream defects or a basis for parent acceptance. Q-0457 and Q-0460 therefore
remain open while this batch publishes the completed value and model owners.
The source controlled window root has available calls above a non-THRU QROAM
refusal; preserve available logical layers separately from absent physical leaves.

## Available symbolic flag stage

For concrete n and symbolic modulus, `_ECAddStepOne` has an available 20-call
source body. The constructor now composes the existing flag owner and shared
logical ModNeg dependency. Source depths 0/1 and n=3/5 compare all available
nested calls and operands; the shared unknown controlled constant is genuinely
source-refused and blocks physical lowering. Logical output flags belong to the
caller, while each negation's nonzero flag and predicate work remain private.
MSB word order, finite append behavior and measured cleanup are unchanged.

This closes the flag-stage constructor gap only. Remaining symbolic slope,
coordinates, products, cleanup and finish stages expose 28/28/34/18/65 source
calls at n=5 and still need complete dependency intake; symbolic ECWindow's
available five-call root is separate. No ECC parent is accepted from this slice,
and supplied reference leaf prices do not establish native default pricing.

## Symbolic multiplication-window dependency interface

For fixed n and modulus with symbolic multiplication window w, the source
slope, coordinates, products and cleanup stages still expose 28/28/34/18 calls
at n=5. Their port directions and MSB order do not change. The multiplication
history port has exactly `((n+w-1)//w)*w` bits and the original forward RIGHT /
inverse LEFT ownership; target and reduced follow the same directions. The
unchanged Montgomery multiplier and its specialized inverse both refuse
decomposition through the private implementation for this profile. These leaves
must remain explicit declarations. Concrete modular, comparison and inverse
dependencies retain their existing complete owners and their acceptance evidence.
No symbolic-window primitive inventory, amplitude or physical cleanup is inferred
from this logical interface. The complete-file parent remains open until the
other actual symbolic-modulus dependencies are closed.
## Complete fixed-width symbolic modulus stage composition

All five remaining ordinary stage constructors now retain their available
source bodies at fixed width with an unresolved modulus: slope, coordinates,
products, cleanup and finish. At width 5 their root call counts are
28/28/34/18/65, followed by the same six-call ECAdd root. Flags retain their
previous twenty-call implementation. Stage wiring reuses shared modular
addition/subtraction/negation, doubling and Kaliski owners; it introduces no
separate numerical algorithm. An independent constructor-call observer checks
the actual kind, width, modulus, multiplication window and exact direction
against the locked source child constructors.

Every unchanged child is certified against its complete finite counterpart
only when the original child constructors are equal. Changed arithmetic and
inverse children require complete shared-owner certificates, including the
original codec metadata view where applicable. The exact symbolic ModAdd
adjoint has its own source-parent proof. New symbolic multiplier declarations
retain recoverable live modulus metadata and exact history width; both source
directions genuinely refuse decomposition. Kaliski's actual sixth-step and
constant refusals remain at their real descendants, not at its available root.
No physical state, all-history cleanup or primitive count is fabricated for an
unbound modulus.

The existing format guard incorrectly rejected a live Split/Join whose
Montgomery bit width was concrete but modulus was symbolic. Approved Proposal
130 permits this raw-storage view; the qualifier now matches the original
bit-size rule. Full source identity operators, entangled complex states,
reversed wires, zero workspace and normal append verify the view, while the
original fixed-point/bounded and unknown-width constructor refusals remain.

Complete finite ECAdd Programs with 7649/7761 definitions and window Programs
with 7675/7715 definitions are unchanged from the publication baseline. Their
existing complex amplitudes, applicable measurement branches, zero work,
primitive inventories and model comparisons therefore remain authoritative.
Source model estimates for symbolic graphs remain separate from unavailable
emitted primitives. Full ECC parent acceptance still requires its available
higher controlled contexts and remaining constructor boundaries in NEXT_G2.md.

## Controlled arithmetic stages and six-call root

The coordinate and product controllers use the original canonical stage layouts
with explicit controlled child owners. At width three they retain 24 and 28
calls; the general counts are 2n+18 and 3n+19. Original word-copy CNOT calls
become atomic Toffoli under the new outer scalar control. Modular add/subtract,
doubling, their exact supported inverses and comparison dependencies reuse the
accepted source-faithful owners. Complete Always(Add/inverse) definitions are
certified before their existing phase/feedback evidence is reused; independent
inverse Split schedules inside that unchanged owner are not claimed globally
ordinal-identical.

Original controlled IntState and dirty Montgomery outputs genuinely refuse
non-THRU ports. They retain exact live modulus, rounded index history and
LEFT/RIGHT direction. Temporary ordinary declarations only supply the canonical
stage layout and are removed after control propagation. Every reachable missing
body is checked against an actual original decomposition failure. The control
constructor catalogue separately carries unused ordinary constructor references
as metadata; it does not claim plain forward bodies or physical execution for
those references. The existing forward catalogue remains their execution owner.

Concrete dirty-multiplier preconditions preserve the original assertion order:
odd modulus greater than one, 2p-1 < 2**n, then divisibility of n by the window.
Zero windows retain the original division failure. Valid tests include multiple
windows and a whole-word window, plus the original symbolic window expression.
Concrete nondivisible windows are not presented as successful source bodies.

The controlled ECAdd root retains six calls and threads its outer control
separately from stage-local flag ports. Four controlled directional stages
remain actual source refusals. Symbolic n and failed child constructors retain
this available parent even when coordinate/product stages themselves cannot
expand. Fixed n with symbolic p is different: the original controlled arithmetic
stages still expand, so their current missing native composition is explicitly
open and is not relabeled an upstream refusal. Constructor transport covers
source depths zero/one, SDK-free reconstruction and the original negative
outer predicate wrapper.

Full controlled ECC primitives, amplitudes and work-zero cannot be claimed
while these source-refused leaves remain. Accepted shared finite arithmetic,
exact adjoints and atomic Toffoli phase/feedback evidence are reused separately.
For n=3,p=3,window=1 the original QEC gate-model queries also fail on controlled
And/And-adjoint. The independent original qubit-model estimates are 37 for
coordinates, 29 for products and 44 for the root; these are model estimates,
not measured physical peaks or a complete gate inventory. Windowed controlled
addition and symbolic-modulus composition remain open source-success bindings.

### Controlled windowed parent and symbolic target predicates

The available ECWindowAddR control retains all five calls: address Join,
controlled lookup, controlled ECAdd, controlled matching erasure and address
Split. The ECAdd child must match the complete accepted six-call owner before
its arithmetic/refusal certificates are reused. Outer scalar control and inner
address/flag ports are distinct. Finite point-table construction uses the existing
source-faithful owner, including modular-inverse failures and retained bank
shapes. Symbolic n with finite address width uses the original zero-block shape.

Positive and negative scalar outer controls preserve this available parent for
symbolic data words. The compiler predicate catalogue allows an explicit logical
owner opt-in for symbolic targets, with concrete controls; default catalogues
still retain unresolved declarations. This does not admit physical symbolic
binding. Source address-window symbols themselves fail during array allocation.
Original depth-one serialization of symbolic table object arrays fails with
allow_pickle=False; depth-zero transport remains available. Symbol assumptions
lost by the original codec are not silently claimed to round-trip.

Controlled QROAM lookup and erasure genuinely reject non-THRU ports. Full quantum
primitive inventories, amplitudes and work-zero remain unavailable at this
source frontier; no synthetic physical certificate replaces those refusals.
Fixed-n symbolic-modulus arithmetic composition and remaining constructor
contexts still prevent full ec_add.py/ec_add_r.py parent acceptance.

### Fixed-width unresolved-modulus control composition

The available symbolic ModAdd/CModAdd/ModSub/CModSub/ModDbl control roots retain
17/14/5/5/15 calls in both directions and both inner polarities. The shared
finite arithmetic specialization and generic inverse controllers are reused.
Unresolved AddK, its inverse and nested controls remain declarations only where
the original actually refuses symbolic constants. Named load/unload roles are
bound separately: two empty declarations with equal ABI do not prove equal
expressions or directions. Constructor observers retain -p, p and p+1, and
inverse selection without replacing symbolic expressions by numerical values.

Controlled coordinate/product stages and the six-call ECAdd root compose those
real owners at fixed n with unresolved p; the earlier native gap is removed.
Finite Programs require full equality against the preceding published head
before their physical phase, feedback, work-zero and resource evidence is reused.
No whole-symbolic physical execution or primitive count is inferred. Remaining
word-width and constant-SymPy constructor contexts still need source audit.

### Constant SymPy classification and transport boundaries

Direct constant SymPy moduli retain the source's symbolic AddK declarations and
all available modular/ECC parents. Having no free symbols does not turn a SymPy
Integer into a Python int in the original decomposition classifier. Python
integer numerical paths remain unchanged. Integer SymPy point coordinates also
retain the ordinary and controlled five-call window parent with the complete
same definitions and point data as their Python-coordinate counterpart.

The original recursive term decoder changes a serialized SymPy Integer argument
into Python int. Direct-object and wire-round-trip evidence are separate: the
native transport is compared to the actual decoded source constructor. The
original whole resolver additionally lacks ModSub/CModSub registrations. Those
failures are reproduced without modifying its registry; its standalone argument
decoder supplies the fields for an explicitly constructed reference class. No
successful original full subtraction round trip is claimed.

A symbolic point modulus, including Integer(p), still triggers the original
uint_to_montgomery assertion after its first coordinate conversion. It is not
coerced to bypass that failure. Nested positive controls remain a source-success
native gap. Full parent acceptance is still open; source failures are recorded
separately from physical primitive, phase and cleanup certificates.


## Nested scalar-control composition (2026-11-29)

The curve control context now retains generated roots and their scalar-control
count within each compilation. Two independent controls preserve all available
source parents: 24 coordinate calls, 28 product calls, six ECAdd stages and five
window calls. Compiler owns prefix threading and the ordinary window emitter;
Ecosystem owns only constructor arguments and explicit dependency selection.
Existing flag names and the window address array remain distinct from the
source-ordered outer scalar controls.

Original source libraries at depths zero and one round-trip byte-for-byte and
resolve with Qualtran, Cirq and Kickmix imports blocked. Every available call,
operand and reachable dependency compares with the unchanged source. Only the
original directional, symbolic and forward nested CModAdd failures remain
opaque; the parent layers remain explicit. Both source SDK lanes pass all eight
new constructor cases and 82 local integration checks pass. Strict typing,
format, architecture, protected API, compiler/ecosystem scope, language and link
checks pass. The earlier invalid n=3/modulus=7 window input reproduces the source
dirty-multiplier width assertion; the complete positive case uses modulus three.

All four previous single-control Programs and the ordinary address-width-one
and address-width-five window Programs remain exactly equal to 3670adffd.
Previous complete primitive, complex-amplitude, measurement-history, work-zero
and resource certificates therefore remain attached to unchanged owners. Full
controlled quantum execution is still unavailable where the original refuses
those leaves; no new whole-circuit physical certificate is asserted.

| Owner with two controls | Stored root calls, native/source | Logical signature width, native/source | Original peak-qubit and QEC models |
| --- | --- | --- | --- |
| Coordinates | 24 / 24 | 18 / 18 | Refuse nested controlled children |
| Products | 28 / 28 | 11 / 11 | Refuse nested controlled children |
| ECAdd | 6 / 6 | 17 / 17 | Refuse nested controlled children |
| Point window | 5 / 5 | 9 / 9 | Refuse nested controlled children |

Signature width is not physical peak allocation. The unchanged qubit estimator
raises RuntimeError around an original nested array-index TypeError; the QEC
estimator raises DecomposeTypeError on atomic controlled And/And-adjoint. These
are reproduced upstream model failures, not zero gate or zero workspace costs.
Actual executable primitive counters remain separately documented above.
Resource receipts: g2-nested-curve-resource-evidence-20261129.json.

### Verified remaining source-success gap

A fresh inherited-protocol audit finds four ordinary adjoint constructors whose
source parents do decompose: inverse ECAdd has six calls, inverse coordinates
24, inverse products 28 and inverse window five. Current native factory resolution
raises No native factory for qualtran._infra.adjoint.Adjoint. This is a real
missing native call path, not an upstream refusal or a performance follow-up.
The ECC parents remain open until those complete source adjoint paths and their
explicit exact leaf ownership are connected. The next batch must reuse the
existing exact-adjoint framework and must not reverse measurements or infer an
unknown inverse from an ABI. Receipt: g2-curve-inherited-protocol-intake-20261129.json.


## Ordinary exact adjoint constructor closure (2026-11-29)

The next implementation binds the original Adjoint wrapper through the existing
compilation-local constructor recipe owner. It does not infer an inverse from a
signature. Concrete ordinary stages retain 20/24/24/28/16/61 calls and ECAdd six.
Compiler selects full literal arithmetic pairs, derives the remaining typed call
hierarchy, and reuses authoritative Cast, Split/Join and lifetime inverses.
Opaque source constructors require explicit named inverse owners; equal through
signatures never imply a self-adjoint declaration. The immediate-call path now
preserves a nondefault entry name when embedded in a surrounding constructor.

Source Add-adjoint places two independent Split calls in the opposite order to
the existing native Add owner. Its complete native definition must match that
already certified owner before its numerical/gate evidence is reused. No source
operand, edge, computational call, measurement or feedback difference is waived.

New primitive execution of the coordinate and product inverse constructors
covers the complete 486/72 input images of the recorded valid forward domains.
All certified raw erasure histories return the correct columns with zero work;
separate coherent executions retain absolute complex amplitudes. This is an
image-domain inverse certificate, not a universal claim for arbitrary dirty or
out-of-range inputs. Existing forward defect witnesses remain applicable.

| Product inverse, n=3/p=3/window=1 | Observed primitive | Original model |
| --- | ---: | ---: |
| Instructions | 3257 | Not a primitive instruction estimate |
| T/T-dagger | 572 | 572 from 143 modeled ANDs |
| Measurements | 191 | 143 |
| Stored root calls | 28 | 28 |
| Qubits | Pool depends on binding; no new peak claim | 27 |

The extra 48 measurements are the two native measured lookup cleanups; the
source QROAM adjoint does not provide a primitive decomposition. Estimates and
actual emissions remain separate. See g2-curve-adjoint-resource-evidence-20261129.json.

Profiling found repeated whole-library verification in every generated child
adjoint. Hierarchical child construction now verifies only its reachable exact dependency
closure; the final complete module is still verified. Standalone reversal retains
its previous caller-validation boundary and refusal diagnostics. This changes verification
work, not generated SSA, dependency selection or physical instructions.

The parent files remain open pending finite-width symbolic-modulus/window
inverse dependency owners, composition of inverse and control constructor
contexts, and the remaining full-file audit. Symbol assumptions in old source
wire metadata are not newly preserved by this batch. No new public API, frozen
reference change, G3 work or PR merge is included.


The ordinary adjoint batch completes 14 changed source/constructor/numerical
cases per SDK across the concentrated and symbolic-window tiers, plus 270 final
Compiler/local-integration checks per SDK in Cirq 1.7 and 1.6. Original byte
round trips and SDK-blocked resolution cover shallow and expanded roots.
The first combined runs exposed a retained-caller refusal-message regression;
the corrected standalone validation preserves the old behavior and both final
270-case tiers pass. An oversized intake reached its time bound, and a separate
profiling process crashed while collecting repeated interpreter stack dumps;
neither is counted as successful acceptance. Final scoped source paths and
numerical reruns completed without the profiler. Strict four-file typing,
formatting, ownership, architecture, IR/API, required/Cirq and documentation
checks pass. Frozen source blobs and a real Kickmix 0.1 Simulator are required.
See g2-curve-adjoint-final-cirq17/16-20261129.log,
g2-curve-adjoint-compiler-retained-callers-cirq17/16-20261129.log and the
symbolic-window/numerical-final receipts in the reference evidence directory.

The next literal-source intake confirms five still-missing native symbolic
modulus inverses with 24/24/28/16/6 calls. These are implementation gaps, not
waived upstream defects; g2-curve-symbolic-inverse-frontier-20261129.json records
the exact source successes and native failures. The parent checkboxes stay open.


## Symbolic-modulus ordinary inverse closure (2026-11-29)

The five previously missing symbolic-modulus inverse parents are now bound.
All seven ordinary source constructors retain 20/24/24/28/16/61 stage calls
and the six-call ECAdd root with n=3, mod=p and multiplication window one.
Original source transport at depths zero/one and SDK-blocked native resolution
retain complete available call/operand graphs. The second transported Program
must match the complete first root before reusing its traversal evidence.

Compiler factors the old ModSub/CModSub symbolic shell without changing any
forward Program. Its two constant roles bind explicitly: p+1 load and its exact
unload; the same word ABI never establishes their inverse identity. Both outer
control polarities retain their source calls. Ecosystem pairs only the known
dirty-multiplier constructor directions with identical n/mod/window, and binds
the named controlled p+1 correction from ModNeg/CModNeg to its explicit inverse.
Other unknown declarations still fail. Source-refused leaves remain declarations;
physical binding rejects the reachable unbound Program rather than emitting an
empty circuit. No numerical phase/workspace guarantee is made for unresolved p.

The symbolic Kaliski dependency reuses complete, exactly matched first-five-step
owners whose primitive, phase, erasure and work certificates already exist.
Every observed matched owner must have the exact original step class, width and
inverse direction. Remaining bodyless observed source children are required to
refuse original decomposition. An exploratory deeper ordinal trace found an
independent CNOT/Split schedule difference in the accepted parity inverse;
it is not reclassified as a source bug or waived without full owner equality.

Twelve complete symbolic forward Programs equal d34c3e8f0 for unsigned and
Montgomery words, p and 2p+1, ordinary subtraction and both control polarities.
The complete finite coordinate/product/ECAdd inverse Programs also remain equal;
the finite window inverse has its own complete equality receipt after the
combined four-case process reached its time bound. Their measured primitives,
complex branches and zero-work evidence is therefore reused without rerunning
unchanged large grids. See g2-symbolic-subtraction-inverse-forward-equality,
g2-symbolic-curve-inverse-finite-equality and the scoped window-equality receipts.

Seven changed ECC constructors pass per SDK, with four shared dependency cases,
21 old constructor cases and 82 local integration cases covered by the combined
accepted tiers. Strict four-file typing, formatting, scopes, architecture, IR/API,
required/Cirq and documentation checks pass. Original protobuf deprecation
warnings remain visible. No reference or protected API is changed.

| Original inverse model, n=3/mod=p/window=1 | Available QEC model | Qubit model | Actual primitives |
| --- | --- | --- | --- |
| Flags | 28 AND / 28 measurements | 21 | Unbound constant leaf |
| Flag cleanup | 85 AND / 10 Toffoli / 85 measurements | 26 | Unbound constant leaf |
| Slope, coordinates, products, slope cleanup, ECAdd | TypeError: NoneType is not iterable | RuntimeError around p>=8 relational truth | Unbound constant/multiplier leaves |

These are observations of the unchanged source, never zero-cost estimates.
See g2-symbolic-curve-inverse-resource-evidence-20261129.json. Inverse/control
constructor composition, symbolic multiplication-window inverse acceptance and
the final complete-file review remain open; Q-0457/Q-0458/Q-0460 stay unchecked.


## Directional traversal and inverse-control disposition (2026-11-29)

The earlier generic leaf utility stopped at directional ECC parents. Its passing
constructor checks alone therefore did not establish the internal parent call
graphs. The curve-specific comparison now expands those parents explicitly.
Exact source self-adjoint XOR, controlled XOR and MultiControlX bodies are
selected by full-definition matches, including double-width cleanup words.
Five symbolic-window inverse constructors, seven ordinary inverse constructors
and both complete numerical image/complex/cleanup cases pass in both SDK
profiles. Seven symbolic-modulus inverse constructors pass the corrected main
profile with original byte transport and SDK-blocked reconstruction.

Source-ordered one/two-positive-control product, coordinate, six-stage ECAdd and
five-call window inverse roots now have all available call/operand comparisons.
The eight main-profile constructor cases are covered by the completed original
six-case prefix and the separately completed two-root tier. Negative/grouped
controls and constructor-context validation pass separately. The initial broad
control command reached 900 seconds with six cases complete; the scoped root
and window tier completed both cases. A repeated wide modular regression also
reached its command ceiling; its completed prefix is not a whole-suite result.
The separately scoped local integration tier passes all 82 cases.

The constructor catalogue owns one compilation-local inverse dependency context.
Keys retain source fields and their exact Python numeric types, directions,
activation and scalar count. Complete double-controlled product Programs are
literally identical before/after dependency reuse (5741 definitions). The source
verification helper reuses the existing complete-definition matcher and retains
all comparisons. No global cache, SDK execution, or resource inference is added.

Opaque controlled source leaves remain genuinely unavailable, so no complete
physical controlled channel or emitted primitive count is invented. Existing
ordinary numerical and resource evidence retains its promised input domain.
The main source primitive/model rows remain separate. Explicit
Adjoint(Controlled(...)) now has production constructor binding through stored
source graphs and exact arithmetic adjoints. Product, coordinate, root and window
constructors retain their original Montgomery storage metadata and child-adjoint
protocols. Further positive controls preserve the stored graph, and double
explicit adjoints restore the complete original owner. The Compiler helper uses
the actual named entry rather than assuming main. Main-profile constructor,
expanded stage and mixed-control evidence, plus independent old-SDK stage cases,
are recorded in the g2-explicit-control-reversal receipts; the final expanded
root/window tier has a separately bounded log. No source-refused child receives
an invented physical implementation. These parents remain open for final
inherited-protocol and unresolved-parameter file audit. Frozen source remains
unchanged.

The independent flag inverse at n=3,modulus=5 now compares all available layers
without constructing an unrelated dirty multiplier. Exact controlled constant
addition pairs retain source XOR loader order. This removes an accidental
native restriction without changing multiplication's accepted domain. The final
local integration tier passes 84 cases, and strict17 plus architecture, IR/API,
format, scope and contract checks pass. See ECC_ADJOINT_BINDING_DESIGN.md.

## Final faithful-source responsibility review (2026-11-29)

This review applies the explicitly approved
[G2 faithful-migration closure rule](G2_FAITHFUL_MIGRATION_CLOSURE_PROPOSAL.md).
It supersedes the historical open dependency findings above only where the
specific delivery below supplies their missing implementation and evidence.
It does not classify a defective arithmetic result as correct.

| Complete source responsibility | Native owner and acceptance evidence |
| --- | --- |
| Seven classes and seven signatures | Existing Algorithms signatures, seven Compiler stage/root owners and Ecosystem constructors; source depths0/1/2, MSB operands, direction and retained-history ownership are recorded above. |
| Seven `on_classical_vals` methods | Shared affine/Montgomery numerical owners; all504 original slow callback tuples compare across all seven owners, including returned-port order and failure behavior. |
| Seven `build_composite_bloq` methods | Literal typed stage/root Programs; complete available calls, operands and feedback, corrected directional traversal, exact owned adjoints and explicit refused children. |
| Seven `build_call_graph` methods | Existing parameterized declarations plus `elliptic_curve_resource_cost.py`; default native terminal prices now compose the shared arithmetic, comparison, Kaliski, Montgomery and control models without supplied reference rates. |
| `_ec_add`, `_ec_add_small`, doc specification and tutorial | Existing source-shaped examples, symbolic declarations, complete small constructor and accepted Q-0456 notebook/signature/diagram receipts. |
| Inherited invocation paths | Published ordinary/explicit adjoints, one/two scalar controls, negative/grouped predicate inverses, mixed stored-graph control and symbolic width/modulus/window contexts; constructor transport and SDK-blocked binding retain genuine source failures. |
| `ec_add_test.py` | Unchanged original1099passes/one expected failure/one notebook deselection, native callback replacement, constructor/trace checks and scoped full-complex branch/work certificates. Original assets and29 direct-dependency blobs are reverified. |

Native default pricing is checked independently at each terminal, each of six
stages and the root. Concrete widths, full-width multiplication windows,
symbolic widths, a symbolic width divisible by four and SymPy integer widths
match all seven original QEC categories. Fixed-width symbolic-modulus and
symbolic multiplication/address-window queries retain original constructor
failures. Unknown terminals fail rather than receiving a zero price. This closes
the previous supplied-price-only gap; no reference SDK is used by native queries.

Run `python -m examples.algorithms.elliptic_curve_resource_estimation` for the
existing `circuit.append(op.make_on(...))` workflow. At n=3,p=3,w=1 the public
append path emits7640T/T-dagger,19CCX and1322measurements. The independent source
model reports1322AND,336CSwap,19Toffoli,8783Clifford and1322measurements. The typed
Program's separately specified measured-lookup path retains its previously
reported inventory; these native physical routes and abstract estimates are
not combined into a fictitious single gate stream. Resource queries make no
claim about physical peak width or work cleanup beyond their own evidence.

The execution owners are unchanged by this pricing batch. Their previous full
complex-support checks, exhaustive small histories, local all-history erasure
certificates, valid-image cleanup, dirty-input coverage and literal primitive
comparisons are reused with their original scopes. Source model-only QROAM
adjoints and controlled directional leaves still have no invented gate action.
No complete physical controlled channel is claimed through those source refusals.

The modulus-five dirty-f1 release, noncanonical coordinate and full-width-window
reduction witnesses remain source defects with their original inputs and native
impact recorded above. Symbolic/controlled default estimator failures retain
explicit dispositions. These are retained source/correction follow-ups under the
approved rule, rather than missing native implementations. Q-0457 and Q-0460 can
close as faithful migrations after the local checks and this batch's verified
publication; neither closure certifies all-input mathematical correctness.
