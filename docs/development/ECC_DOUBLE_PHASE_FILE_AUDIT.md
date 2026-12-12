# Elliptic-curve double phase estimation

## Original constructor and direct dependency closure

The complete `find_ecc_private_key.py` constructor now binds through the shared
typed phase roots. Its exact six calls are two raw base-coordinate IntStates,
base-point phase estimation, public-key phase estimation, and two dirty Frees.
The original symbolic example retains this graph, with symbolic initialization
and phase children declared rather than assigned numerical bodies. The source
point fields survive the owned source library; no automatic Montgomery
conversion or classical output was added.

Source shallow libraries and the complete call graph round-trip with optional
SDKs blocked. Original modulus and curve consistency checks remain properties
used by the grouped model. They are not silently promoted into constructor or
graph guards: a mismatched-modulus direct graph still has the source six-call
shape, while the source model property rejects it. The existing numerical
Algorithms operation keeps its separate admission rules.

The root inherits scalar ECAddR opacity, model-only QROAM erasure and the original
MeasureQFT unused-CBit failure. Whole physical primitive counts, all-branch
execution and private-state cleanup are unavailable, not zero. Concrete grouped
windowed source QEC cost additionally fails when the generic point requires an
integer conversion. These failures are retained alongside the existing explicit
readout workflow and its independently verified joint terminal projections.

The source-shaped roots share MeasureQFT through an independent Ecosystem owner,
not the RSA adapter. Whole old RSA and three shim records remain exactly equal
after that move. Selected actual window-child conformance checks all 32 small
complex columns, every applicable erasure history, returned layouts and clean
private work. This does not certify the unavailable whole double-phase root.
See [the phase audit](ECC_PHASE_ESTIMATION_FILE_AUDIT.md) for the shared boundary.
Q-0466 remains open; the original dirty coordinate exits are never reported as
zero-work promises.

The locked reference is Qualtran v0.7.0,
`bcb17bb25360ed68ce3bc084645db3e929799389`. This batch covers
`qualtran/bloqs/cryptography/ecc/ecc.ipynb`, `find_ecc_private_key.py`
and `find_ecc_private_key_test.py`.

## Source calls and physical binding

The symbolic source signature is empty. The source requires common
modulus and curve coefficient and declares two calls to phase estimation
at a generic point. Its concrete graph initializes the two data words
from the raw base coordinates, estimates at the actual base point and
then at the actual public point, and dirty-releases both data words.
The test independently checks the initializer values and the shared
Soquet operands at the two calls and releases. The native append binding
makes the caller's data, phase storage and both ordered readout words
explicit. It reuses clean arithmetic scratch and preserves dirty data for
inspection at the end.

The source initializer preserves the stored unsigned words. At width 3
and modulus 3, its initial `(0,1)` is interpreted as `(0,2)` by the
windowed Montgomery child. This encoding behavior is visible in the
joint state check. The one-bit fixed-point branch remains a source
declaration because ECAddR has no gate decomposition. Both points'
phase operations must satisfy the inherited arithmetic cleanup domain.

## Joint projections and resources

For (P=(0,1)), (Q=(1,0)=2P) on (y^2=x^3+x+1) over the field of
size 3, the native circuit uses two three-bit address windows.
The complete joint state is computed independently from frozen
windowed coordinate maps and two positive-exponent DFT sums.
The test projects each first readout before executing the second
stage, using its actual measurement slot and physical basis order.
It checks all 64 joint projected states including zero-probability
branches, exact complex amplitudes and all arithmetic-work qubits.
Previous window and QFT tests independently check component gate order
and measurement feedback.

| Scope | Resource evidence |
|---|---|
| Native emitted circuit | 80 bound wires, 17 reusable arithmetic slots, 6 readout slots, 15,376 T/T†, 38 CCX, 31,362 CX, 9,378 H, 6 CP, 2 SWAP, and 2,692 measurements |
| Two concrete source phase child models | Combined 2 T, 42 Toffoli, 672 CSwap, 2,662 AND, 17,626 Clifford and 2,668 measurements |
| Full source model | Top-level gate count fails when its generic symbolic point is converted to a concrete row; QubitCount fails at the unused MeasureQFT results |

The child numbers give a comparison of two concrete calls. The source
top-level declaration itself counts two generic calls.

## Tutorial and test-file disposition

The locked 39-cell notebook runs in its source kernel. The
[native tutorial](../../examples/notebooks/register_elliptic_curve_cryptography.ipynb)
retains all four sections, symbolic and concrete source declarations,
signatures, call graphs, the initial-state and dirty-release diagram,
and the 20 fixed-point examples. A concrete append example reports both
measurements and the physical wire requirement. All 12 code cells
and nine SVGs run in a separate native kernel with reference imports
forbidden.

The full source test file reports three passes, one source skip and
two expected failures. Its symbolic construction and notebook checks
have native counterparts, plus the physical joint projection test.
Q-0465 and Q-0467 close. Q-0466 stays open for the source's scalar gate
decomposition, resource-query and basis-encoding boundaries, and the
inherited wider-domain cleanup issues.

## Parameter-preserving model traversal

`source_callees(allocator)` follows the original fresh `Rx`/`Ry` allocation and
returns two calls to one generic point phase operation with the complete width,
curve, addition-window and multiplication-window parameters. The allocator is
caller owned, so names already allocated in an enclosing query are respected.
`source_call_graph()` expands that phase declaration through the existing
symbolic graph engine. Its terminal multiplicities are twice the representative
phase child's counts. Repeated queries are deterministic. `cost_attrs()` retains
the source width column. The module-level grouped graph is still available.

The regression compares both declaration levels against the unchanged source,
including preallocated symbols and two window settings. The generic point is
kept distinct from the two physical execution points. The full physical joint
projection regression above is rerun with this batch. No additional primitive
counts are inferred from these model edges, and the source resource-query,
scalar decomposition and clean-domain boundaries remain open.

Batch validation on 2026-11-21 passed 44 concentrated cases and 29 integration
cases, strict typing for all three changed Python files, formatting, Algorithms
scope, architecture, IR and public API checks. The Cirq 1.6.1 lane passed all
20 selected model and physical phase cases with the native Kickmix extension
present.

## Exact inverse and forward control constructor ownership (2026-11-29)

The native phase catalogue now binds explicit Adjoint constructors for scalar
phase, window phase and the double-phase parent. Each parent reverses its actual
stored calls through explicitly selected state/effect, point-addition and dirty
allocation owners. Named opaque roles are never selected by equal signatures.
The original MeasureQFT inverse remains a declaration, as do source-refused
scalar additions and PlusEffect bodies. No measured instruction list is reversed.

Forward positive controls propagate through the original ordered calls, retaining
non-THRU controlled-state and measurement refusal declarations. Existing curve
control owners supply available window bodies. Raw initialization remains raw;
dirty Free calls retain the original control-pass-through rule. Two different
point tables receive distinct controlled identities even when their available
opaque bodies have equal shapes. A full parent/dependency comparison caught and
fixed an initial accidental merge of these two roles.

Eight inverse constructor transports at depths zero/one and six controlled
parent/phase comparisons pass. Four scalar inverse/control transports also pass
independently with Cirq 1.6. The existing forward and local integration selection
passes 96 cases. Frozen source files and actual Qualtran 0.7.0/Kickmix 0.1 Simulator
are verified. Reuse the previously accepted selected-window complex columns,
applicable measurement histories and private-work certificates: no execution
owner changed. Whole physical phase channels and primitive counts remain
unavailable at the original refused terminal, independently of model estimates.

Negative and two grouped predicate controls additionally pass their complete
wrapper and available phase-child comparisons. Their positive helper uses a
distinct name, retaining the original unmodified child declaration.

The scalar protocol intake records concrete remaining work: reverse-of-control,
control-of-inverse and second controls.
Default phase-model bridging and complete file disposition remain open. These
native gaps are not waived as source defects. Evidence is recorded in
`g2-phase-remaining-protocol-intake-20261129.json`, alongside the inverse,
distinct-control-role, Cirq 1.6 and integration logs with the same date.

## Independent native default phase category models (2026-11-29)

The existing Algorithms resource owner now composes default single-phase queries
from the representative-point window-addition owner and the independently owned
Fourier-measurement model. Seven QEC categories are compared without importing
SDKs into the native query or supplying original leaf prices. Concrete, symbolic
and SymPy-integer widths retain their original dispatch. The original grouped
model omits PlusState and uses floor division even on a nondividing window;
these analytical rules do not extend physical constructor admission.

Double-phase defaults query two phases at an original generic symbolic point,
rather than substituting the two supplied concrete points. Modulus and curve
consistency remain model properties. Symbolic widths with a concrete modulus
have matching default prices. Concrete generic-point lookup, symbolic-modulus
integer conversion, scalar ECAddR and omitted symbolic-window log-block failures
remain explicit. No unavailable default is replaced by zero or an alternate
algorithm. The existing selected-window physical receipts remain separate.

These native models remove the previously open default phase price bridge.
The three remaining available constructor protocols are reverse-of-control,
control-of-inverse and repeated control; full file acceptance still awaits those
owners and the final source-member review.

## Complete source-member disposition and shared protocol context

| Original member | FlagQuantum owner and evidence |
|---|---|
| signature | Empty `source_signature` and the source-shaped root; caller-owned execution wires are explicit in `make_on`. |
| mod, curve_a | Existing native consistency checks and default query properties. Source-shaped construction deliberately does not promote these model guards into graph admission. |
| ec_pe_r | Native phase constructors at the actual base/public points; generic-point `source_callees` preserves both window parameters. |
| build_composite_bloq | Exact raw IntState pair, actual base/key phase calls and dirty Free pair. Context transformations retain source operands and allocation ownership. |
| build_call_graph | Caller-owned symbol allocation and two generic-point phase calls; successful defaults and original conversion failures are independently matched. |
| cost_attrs | Existing native n-width resource column and member regression. |
| _ecc | Symbolic constructor, original source tests/notebook and the executed native tutorial receipts. |

The shared private source context records actual callee ownership instead of a
separate flag for every mixed inverse/control expression. Composite transformations
use existing Compiler SSA operations; point transformations reuse the existing
curve owner, and raw states use their exact state/effect pair. Dirty release is
never converted into a reset or clean-work promise. Distinct base/key identities
survive native helper imports, including opaque controlled point declarations.

The full ordinary forward Program remains literally equal to the previous root
for scalar and windowed profiles. Available inverse/control root calls and both
phase children are compared independently against the unmodified source, with
SDK imports blocked during native construction. Three-operation scalar orders,
negative/grouped predicate inverses, nested controls and mixed window coverage
exercise the same shared owner without operation-order substitution.

Source-only failures remain boundaries: scalar ECAddR opacity, non-THRU controlled
states, model-only erasure, unused terminal CBits, generic-point conversion and
the wider-domain arithmetic defects already recorded by the accepted dependency
files. The separate 64-joint-projection and loaded-window histories/work proofs
are reused at their original domains. They are not whole-source physical-channel
certificates. Historical open statements above describe earlier deliveries; final
file disposition follows the current complete-member and protocol/model receipts.

## Current complete-file acceptance evidence

The final actual-window protocol cohort passes all seven cases in 524.32 seconds,
including both double-phase children and the distinct-point ownership checks.
The qualified ACA/CAC window cases separately include the available point layer.
Complete forward Programs remain equal in six profiles; the double-window root
retains 15,388 definitions. These are logical graph sizes, not primitive counts.
Shared regression, local integration/models, the independent older SDK profile
and all mandatory strict/architecture/API/scope checks pass. All 37 locked source
and direct-dependency blobs are reverified unchanged. Receipts are grouped under
`g2-phase-context-*` in the reference evidence directory.

Every source member and available parent protocol above now has a native owner.
Under the explicitly approved faithful-migration closure rule this completes the
file responsibility. Source-refused physical paths, abstract erasure, inherited
arithmetic counterexamples and generic-point model failures remain independent
follow-ups. This acceptance makes no whole-source physical-channel or all-input
mathematical-correctness claim. Prior selected-column, branch/work and primitive
receipts are reused only at their recorded domains.
