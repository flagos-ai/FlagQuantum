# Fixed-point and windowed elliptic-curve addition

The frozen reference is Qualtran v0.7.0, commit
`bcb17bb25360ed68ce3bc084645db3e929799389`, files
`qualtran/bloqs/cryptography/ecc/ec_add_r.py` and `ec_add_r_test.py`.

## Fixed point

The unsigned through coordinate words and scalar control match the source.
Control zero preserves the raw affine pair. A set control adds the same
constant point on the original curve, including the infinity sentinel.
Concrete and symbolic signatures are separate from gate binding. The source
reports signature width (2n+1) and raises `DecomposeNotImplementedError`
for decomposition and gate count. The native fixed-point object exposes
the classical map. There is no locked fixed-point gate stream to compare.

## Windowed addition

The ordered address is a big-endian bit array. The native table uses the
locked repeated addition order starting from row 0 (infinity and zero
tangent), converts all three outputs to Montgomery form, and preserves the
source forward bank width. Active cell zero from each bank feeds
`a,b,lam_r` of the reversible six-stage addition. Retained bank cells
remain live until measured erasure. Address, coordinates, and table slots
bind through `circuit.append(op)`. All bound bank outcomes occupy distinct
slots from arithmetic and traversal.

The original one-level call graph contains QROAMClean, ECAdd and
QROAMCleanAdjointWrapper once each. The implementation reuses the
exact source forward decomposition and the verified measurement-assisted
native erasure for its matching banks. The source adjoint leaf has a
resource declaration with no gate decomposition. Its cost is kept
separate from actual measurements and conditional phase gates. Address
widths 1 and 5 verify source data, block size, boundary operands, forward
gates, and feedback slots. Two sparse executions per width compare
complex amplitudes over all 136 address/point combinations at modulus 3.
The entire output support is compared, including the slope, flags, QROAM
banks and shared scratch. The shared erasure regression checks all outcomes
on small signed-bank cases. The modulus-5 address-zero witness preserves
all output data and returns the bank to zero while retaining the underlying
`f1=1`, as previously observed in [six-stage addition](ECC_ADDITION_FILE_AUDIT.md).

| Width, modulus, address width | Native emitted operations | Qualtran model |
|---|---|---|
| 3, 3, 1 | 7,640 T/T†, 19 CCX, 1,331 measurements, 75 wires | 1,322 AND, 19 Toffoli, 336 CSwap, 8,787 Clifford, 1,322 measurements, 59 qubits |
| 3, 3, 5 | 7,824 T/T†, 19 CCX, 1,368 measurements, 88 wires | 36 T, 1,336 AND, 27 Toffoli, 336 CSwap, 9,048 Clifford, 1,336 measurements, 72 qubits |
| 4, 5, 1 | 12,864 T/T†, 24 CCX, 2,164 measurements, 94 wires | 2,152 AND, 24 Toffoli, 608 CSwap, 14,148 Clifford, 2,152 measurements, 74 qubits |

For the first row the lookup adds nine bank measurements over the
six-stage child. The blocked five-bit address has 18 bank outcomes and
uses the same traversal for load and phase correction.

## Test-file disposition

The complete original test file, including its slow selection, ran with
153 passes, seven source skips and three expected failures. Native tests
compare all 132 fast and slow numeric callback inputs, all 16 call-graph
parameter combinations and table block choices, the source's width-16
table fixture, the fixed metadata and the smaller physical windows above.
The numeric callback is independent of construction admission to cover the
source's four-bit and modulus-17 cases. Local regression completed 100
tests plus both tests of the original call-graph parameter matrix.
Q-0459 closes as a test file. Q-0458 retains executable boundaries for the
opaque fixed-point operation and symbolic lookup metadata, and inherits
the coordinate and release gaps from Q-0457.

## Stored constructor and direct dependency closure

The complete `ec_add_r.py` now has owned Ecosystem constructors for ECAddR and
ECWindowAddR. Scalar ECAddR and symbolic windows retain typed declarations when
the source provides no concrete body. Ordinary concrete windows compose the
literal five calls, including three optional junk banks, through existing
Compiler QROAM and six-stage ECAdd owners. Algorithms remains authoritative for
point arithmetic, signatures and table generation; Compiler performs no numerical
evaluation and imports no SDK or Algorithms implementation.

The original source connects nominal QAny/unsigned lookup words to Montgomery
ports without converting their bits. Existing loose source-compatible word
consistency admits these direct links. A follow-up removed the initially added
ten-Cast wrapper and eleven helper definitions after checking complete physical
IR and all returned layouts against published `dec49fcad` at address widths one
and five. No primitive, measurement, output or physical pool changes. The root
now calls the six-stage ECAdd directly, retaining a/b/x/y/lam_r source order.
The root still has five comparable source calls. Original serialized libraries
at depths zero and two resolve without Qualtran, Cirq or Qiskit imports. The
unchanged `_ec_window_add_r_small` example (16 bits, modulus 7, address width 4)
constructs 8,507 definitions and the same root graph; no dense execution is
claimed for that fixture.

Default source resolution retains the original QROAMCleanAdjoint declaration,
so whole physical binding refuses. The execution conformance test explicitly
replaces its wrapper with `qroam_measurement_erasure_program`, leaving every
consumer unchanged. It verifies all 136 address/point columns across address
widths one and five, absolute complex amplitudes, every applicable raw erasure
history, returned coordinate leases and zero private work. Independent sparse
executions use coherent complex weights and two outcome seeds with SDKs blocked.
The forward table child is definition-identical to the existing owned lookup,
whose original gates, operands and feedback are compared on these exact tables.

The shared history checker recognizes a relative-swap block only if every
primitive matches the literal source sequence. It retains the minus sign on
each dirty 111 triple. Complete small complex maps for widths one, two and three,
both directions, and missing-rotation counterexamples ground this lemma.

| Address width, n=3, modulus=3 | Explicit native instructions | T/T-dagger | CCX | Measurements | Live peak / pool | Source default T estimate | Source measurements / peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36,351 | 7,640 | 19 | 1,451 | 59 / 59 | 6,708 | 1,322 / 59 |
| 5 | 37,476 | 7,824 | 19 | 1,488 | 72 / 72 | 6,832 | 1,336 / 72 |

The earlier table describes the existing flat operation. This table describes
the typed root with explicitly selected native bank erasure and exact arithmetic
adjoints. Five inner measured lookup cleanups add 120 H, 120 measurements,
120 conditional X and 60 conditional Z, and remove 60 CX, compared with the
old reverse-forward cleanup. The outer bank erasure is also explicitly native.
Source CSwap/Toffoli model conventions remain distinct from actual T/CCX gates.
No full original primitive stream exists through the model-only erase leaf.

Previously accepted original test-file, 132 classical callback and 16 model-case
receipts are reused. Q-0458 stays open: scalar opaque quantum execution, symbolic
lookup execution, the generic controlled RIGHT-output QROAM refusal and the
inherited mod-5 release, coordinate and wider-window defects are not waived.
This batch does not repair or edit the frozen source and does not claim the
small valid curve domain covers arbitrary coordinates or larger curves.

## Symbolic-width window dependency correction

With symbolic n, finite modulus and concrete address width, the original window
has five root calls. All available dependencies are now retained: its clean
QROAM forward has three actual symbolic-width Allocate calls and one shaped
QROM call; ECAdd has six calls; the erasure wrapper has one bank-shaped call.
The earlier intake described shape-only QROAM forward itself as unavailable.
That was incorrect: the genuine refusal is its parameterized QROM child.
Every stopped child in the new traversal is required to refuse decomposition in
the unchanged reference. Join, Split and Allocate are genuine source atoms;
six symbolic-n arithmetic stages and both parameterized lookup leaves refuse.

The source selects forward block log zero here. Shared lookup metadata and
Compiler allocation/reshape owners preserve MSB ordering, RIGHT loaded words,
scalar-to-singleton views and LEFT erasure consumption. No point samples, dummy
arrays, primitive gates or prices are invented. Symbols in point coordinates and
curve parameters are unused by the source shape-only path and remain unused
natively. Root metadata roundtrips and SDK-free reconstruction are checked.
Physical binding still refuses the eight unavailable source bodies. There is no
new symbolic amplitude, physical cleanup or concrete resource claim.

Two original finite erase-wrapper Programs and ordinary address-width-one/five
window Programs are compared in full against the published baseline. Reused
finite complex-channel, all-history, work-zero and measured/model resource
receipts apply only to definition-identical Programs. Source scalar ECAddR
absence, generic controlled RIGHT-output refusal and inherited arithmetic
failures remain explicit. Fixed-n symbolic multiplication-window stage bodies
remain a genuine direct-dependency gap; this slice does not close Q-0458.

## Fixed-width symbolic multiplication window

The original window root also has five calls when only the multiplication
window is symbolic. It now composes the same finite point table and the literal
six-stage addition with its four available changed stage bodies. At n=5 these
contain 28/28/34/18 calls. Every unchanged modular, inverse, comparison and
control dependency is compared in full with the finite accepted Program;
only the actual source-refused symbolic Montgomery forward/inverse stay opaque.
Both arithmetic root and point-window root retain all available higher calls.
No physical multiplication, cleanup or gate price is inferred for that leaf.

### Complete source member ownership

| Original definition | Authoritative native responsibility and evidence |
| --- | --- |
| `ECAddR` | Algorithms fixed-point data and Ecosystem original constructor declaration; original quantum body is absent. |
| `ECAddR.signature` | `fixed_point_addition_signature`, including symbolic widths and scalar control. |
| `ECAddR.on_classical_vals` | Fixed-point classical map and shared affine-value owner; original callbacks and control-zero alias preservation. |
| `ECAddR.wire_symbol` | Drawer `elliptic_curve_addition_wire_symbol`, exact scalar/coordinate glyph tests. |
| `_ec_add_r` | Original symbolic example, source signature/glyphs and stored declaration. |
| `_ec_add_r_small` | Original five-bit example, complete callback and stored declaration evidence. |
| `ECWindowAddR` | Algorithms window operation and Ecosystem complete available constructor contexts. |
| `ECWindowAddR.signature` | Shared shaped control/unsigned coordinate signature, both concrete and symbolic. |
| `ECWindowAddR.qrom` | Native repeated-point table and shared symbolic lookup metadata; forward/erase models separately tested. |
| `ECWindowAddR.build_composite_bloq` | Compiler Join/load/add/erase/Split graph; source RIGHT/LEFT banks and explicit native erasure replacement. |
| `ECWindowAddR.build_call_graph` | Three-child source graph and parameterized ECC/lookup model owners; no primitive/model conflation. |
| `ECWindowAddR.on_classical_vals` | Raw Montgomery callback, all original fast/slow callback inputs; quantum domain remains separate. |
| `ECWindowAddR.wire_symbol` | Drawer callback, exact root/array-control/coordinate glyph tests. |
| `_ec_window_add_r_small` | Original sixteen-bit example, 8,507 definitions and five root calls; no dense execution assertion. |

### Remaining controlled higher-layer gap

Fresh unchanged-source probing corrects another overly broad historical refusal
note. Positive Controlled(ECWindowAddR) has five available calls, its negative
control wrapper has three, and its Controlled(ECAdd) child has six. The generic
controlled QROAM forward and erasure children really refuse non-THRU registers;
that does not make their available parents bodyless. Controlled coordinate and
product stages additionally expose 24/28 calls at n=3. These higher controlled
contexts still require native constructor/dependency binding. Q-0458 stays open
for that implementation gap; the source refusal is recorded at its actual leaf.
Symbolic address windows still fail original QROAM construction with a NoneType
iteration error. Bare ECAddR, symbolic point conversion and inherited finite
arithmetic defects retain their independently reproduced source dispositions.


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


## Ordinary window inverse binding (2026-11-29)

The native inverse adapter uses the source's explicit pair: QROAMClean.adjoint()
returns its adjoint wrapper, and that wrapper.adjoint() returns the original
QROAMClean. It reverses the five-call window root using that exact pair and the
owned six-stage ECAdd inverse. It never reverses measurement/reset instructions
or manufactures a body for the model-only erasure leaf. The original loaded-bank
input promise and RIGHT/LEFT ownership remain attached to the corresponding
calls. The existing source constructor recipe owner preserves the direction
through serialization without SDK imports at resolution.

The finite-width symbolic-modulus/multiplication-window inverse owners and
inverse/control context composition remain real implementation gaps. The parent
is not accepted merely because the five-call inverse shell is available. Prior
forward bank, complex branch, scratch and resource certificates apply only to
unchanged complete dependency definitions; they do not establish a universal
whole-window inverse measurement channel.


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

The complete source has two classes, nine source methods and three examples;
the member-ownership table above assigns every definition. ECAddR retains its
signature, exact classical callback and wire symbols, both examples, and its
original absence of a quantum body/default QEC decomposition. No physical
scalar addition or gate price is invented for that source refusal.

ECWindowAddR retains the repeated-point/tangent table, shaped signature, complete
five-call forward/inverse hierarchy, three-child model, numerical callback and
wire symbols. Its original sixteen-bit example, blocked tables, original test
matrix, native complex address/point support, all-history lookup certificates
and explicit underlying dirty-flag witness remain the existing evidence.
Ordinary/explicit inverses, positive/nested controls and symbolic target/modulus
contexts now reuse the delivered curve and lookup dependency owners. Historical
parent-level opacity is replaced by the actual available graph, stopping only
where a source child refuses decomposition.

`elliptic_curve_window_addition_qec_cost` now composes the existing native point
lookup formulas with the independent native ECC default query. Six profiles
cover the ordinary and blocked fixtures, modulus-five input, symbolic width,
SymPy integer width and the original sixteen-bit example. Every default QEC
field matches the unmodified source with SDK imports blocked. The original
symbolic address-window omitted-log failure is independently reproduced; it
receives no fabricated successful estimate. The physical measured erase and
the source model-only erase remain distinct.

Under the approved [faithful-source closure rule](G2_FAITHFUL_MIGRATION_CLOSURE_PROPOSAL.md),
Q-0458 can close after this batch's verified local checks/publication. The source
scalar refusal, dirty cleanup/reduction witnesses inherited from ECAdd and
unsupported symbolic physical execution remain explicit limitations. They are
not labeled clean work or missing source-defined native bodies. Original test,
notebook and source assets are preserved; no reference file or public API changes.

## Scoped arithmetic dependency reuse (2026-11-29)

A point-window catalogue reuses an immutable ECAdd Program only for the exact
width, modulus and multiplication-window scalar types and values within that
catalogue's lifetime. Distinct point tables are still constructed independently.
An actual repeated-point request checks one arithmetic construction, verifies
both complete Programs and compares each with a fresh independent catalogue;
the entire Programs are equal. No global cache, cross-resolution context,
physical execution change or resource-model substitution is introduced.
This removes redundant arithmetic construction from composed phase parents.
