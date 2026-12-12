# Register example testing source audit

## Example reporting boundaries, 2026-11-30

Count and serialization example checks now report unexpected factory, provider
and equality exceptions as ERROR with the original example-name diagnostic.
Codec-stage failures remain FAIL and unavailable counts remain MISSING or
UNVERIFIED. Cancellation propagates. The existing report consumer runs all five
checks with a stored hierarchy and real JSON roundtrip. No primitives, workspace
allocations or model costs are emitted by these inspection helpers.

| Frozen source definition family | Native owner |
| --- | --- |
| Parent registers and valid decomposition | _component_graph_checks and Program verifier |
| Dangling registers, connection compatibility/types, membership, uses and valid composite | _component_connection_checks |
| Wire symbols | _wire_symbols and Drawer |
| Caller-relative execute_notebook | notebook_execution |
| BloqCheckResult and BloqCheckException factories | Existing CheckStatus/CheckResult and pytest adapter |
| Assert/check example make | _example_make |
| Assert/check example decomposition | _example_protocol_checks |
| Assert example counts, convenience counts and check example counts | _component_count_checks |
| Assert/check example serialization | _example_serialization |
| Assert/check example quantum typing | _component_type_checks and _example_protocol_checks |
| Consistent classical action | _classical_action |

Q-0937 is closed under the approved faithful-source migration rule. The final
typing check uses the existing verified stored-entry boundary and scans actual
SSA register identities, including primitive leaves, typed calls, owned
measurement, classical access, explicit casts and Split/Join. It reuses Core
port flattening and compatibility rules. No Compiler traversal contract changes.
The successful mixed Hadamard/call fixture and three-bit signed/unsigned
UNVERIFIED fixture cover the former gap. Original one-bit compatibility accepts
all nominal types, so the initial one-bit mismatch expectation was discarded.
Complete 100-case native/unchanged-source regression, strict typing on both
changed files and architecture/IR/API checks pass. Existing shaped CNOT full
complex-operator, count, source decomposition and real notebook execution
evidence is reused. The definition map above supersedes historical open-status
notes below. Native result records, explicit adapters and verifier diagnostics
remain the documented architectural adaptations. Upstream vacuous use checks,
negative-index acceptance and typing-wrapper behavior remain separately recorded.

The reference is Qualtran v0.7.0 at
`bcb17bb25360ed68ce3bc084645db3e929799389`. The frozen files are
`qualtran/conftest.py` (`9699d1a2feb3497898606342ef711f94f2a8f596`),
`qualtran/testing.py` (`e06e8f1f785390053dfea68da8178132d38185a1`),
and `qualtran/testing_test.py` (`5f34d93ee9c226abf03331b2c47dee6ab1221ad6`).

The test-only register example fixture uses an owned program factory, an
explicit lowering function, and a separate instruction-count declaration.
The five checks follow the order of the source pytest wrappers.

| Check | FlagQuantum owner and behavior |
| --- | --- |
| Make | The fixture checks that the factory returns a register program. |
| Decompose | The program verifier checks the signature, value producers, operands, uses, and returns before validating the lowered circuit. An atomic fixture may omit physical lowering. |
| Counts | The declared counts must agree with the lowered instruction stream. Missing independent evidence is reported explicitly. |
| Serialize | The existing circuit codec restores wire and instruction data through a JSON roundtrip. |
| Quantum typing | The program verifier and register compatibility checks cover structural validity and loose, any, and strict compatibility. A loose mismatch fails and stricter-only disagreements remain unverified. |

The reference wrapper for quantum typing can consume a failure result and
return normally. A probe against the frozen source reproduces this behavior.
The owned pytest adapter surfaces the failure. The source count and serialization
expected failures stay in the reference tests, including the legacy serializer,
EC point, and XOR instance exception groups. Owned tests use explicit imports.
The existing notebook runner remains responsible for notebook execution.

## Verification

The unchanged source suite passes all 14 cases. The native fixtures cover
the original parallel decomposition, parent and boundary signatures, graph
membership and value reuse, factory outcomes, all four dtype combinations,
and valid and invalid classical action. A three-wire append fixture compares
all eight complex basis columns and independently asserts the three X
instructions. The synthetic source atom's opaque cost declaration is separate.

The signed three-bit adder checks all 64 input pairs against the original
classical callback and independently against its physical decomposition.
The four complete measurement histories preserve the expected complex
amplitudes and leave the two reserved work wires in zero. The physical stream
contains eight T or T-adjoint instructions and two measurements. The source
model declares two And operations and two measurements.

## Open scope

The generic source testing helper remains open for arbitrary source typed-graph
fixtures. The native checks cover owned register programs, the explicit circuit
serialization contract and the format-owned object check described below.

## Complete register wire-symbol assertion dependency, 2026-11-30

The private Testing owner _wire_symbols.assert_register_wire_symbols ports the
complete source assertion using existing Core registers and the existing Drawer
callback and symbol records. Scalar callbacks receive (0,), shaped registers
use row-major indices, empty axes produce no calls, surplus expectations are
ignored, and missing expectations raise IndexError at the first shortage. Text
checks retain exact source mismatch messages. Full symbol checks compare native
Drawer records, an explicit representation adaptation. No foreign symbol class
or generic component reflection enters Testing.

Differential tests call the unchanged source assertion for scalar, vector,
matrix and empty layouts, record every register/index visit, and exercise
surplus/shortage and text mismatch behavior. Actual Hadamard presentation passes
through its existing Drawer owner. The complete new helper and existing testing
file regression pass 28 cases. Strict typing covers both complete new Python
files. This assertion emits zero primitives and owns no quantum work. Existing
testing-file complex/measurement/work/resource evidence runs in the same batch.

The complete Q-0937 parent remains open for its other original generic graph
and example-object serialization responsibilities. This closes the recorded
wire-symbol assertion gap without changing the five-check or execution APIs.

## Complete example-object serialization assertion dependency, 2026-11-30

The private `_example_serialization.check_component_serialization` ports the
complete original assertion with existing ComponentExample and CheckResult
records. Explicit format-owned byte codecs replace the original implicit Bloq
protobuf codec. The native component-library codec exercises actual complex
argument metadata. Encoding and decoding failures retain exact source stage
messages. Equality uses the original assertion semantics, including an
AssertionError raised by equality. Factory errors and cancellation propagate.
Object names in equality diagnostics use native representation names.

This dependency produces no primitives, model cost or quantum work. Existing
complete testing-file execution evidence covers complex states, measurement
histories and cleanup. Generic graph assertion coverage remains a separate
Q-0937 obligation. No parent is closed by this module alone.

## Native graph assertion entry, 2026-11-30

The private `_component_graph_checks.assert_component_decomposition` invokes an
explicit factory, compares the complete ordered parent register declaration,
requires a stored entry body and reuses verify_program_record. The verifier
owns connection typing, value membership, returns and linear resource uses.
No parallel graph model is added. It returns the unchanged record and propagates
factory exceptions. Native ValueError diagnostics replace original BloqError
records, an explicit representation adaptation.

The actual original parallel component passes the unchanged source assertion.
Native fixtures cover parent mismatch, missing values, duplicate producers,
invalid returns, missing entry, absent body and atomic factory failure. Existing
complete complex-state and measurement/work/resource evidence is reused. This
entry produces no primitives or model estimates. Arbitrary source graph
translation and the full helper-by-helper graph audit remain open for Q-0937.

A live shaped two-bit source graph now passes the unchanged source structural
assertion, the existing Ecosystem graph importer, the new native assertion,
register binding and normal circuit.append(op). All four complex operator
columns match the original tensor. Its measured stream is one CX with no work
events. This exercises the existing importer without extending its supported
source domain. Seven complete graph assertion cases and strict typing pass.

## Independent component count assertion, 2026-11-30

The private `_component_count_checks.check_component_counts` closes the missing
component-multiplicity comparison responsibility. Explicit independent providers
replace source method-override introspection. Compiler's existing ordered
generalizer handles merging and omission, and the existing symbolic integer type
retains model expressions. The original self-only declaration exclusion, empty
maps and all four evidence statuses are preserved. Conflicts report both maps
and calls missing from either side, using native component terminology. Provider
failures propagate to the caller rather than becoming missing evidence.

Tests compare all status decisions against the unchanged source helper and
exercise symbolic merging/omission and a stored two-level three-repeat Program
graph against nine independently declared calls. Stored calls, model expressions
and physical primitives retain their separate owners and meanings. This checker
emits no quantum instructions. Existing graph/complex/measurement/work evidence
is reused. Q-0937 remains open for its complete generic graph audit.

## Actual graph edge type checking, 2026-11-30

The private `_component_type_checks.check_component_types` reads actual call
predecessor and output bindings from existing Compiler traversal. It also checks
the entry return edges. Core register compatibility supplies all three severity
decisions. This closes the separately supplied type-list limitation for the
existing finite typed-call graph profile, without adding a graph representation
or changing RegisterExample. Invalid graphs retain traversal refusal. Native
status messages use native type records rather than foreign connection reprs.

Nine cases cover same type, loose integer compatibility, opaque compatibility,
scalar and shaped ports, empty arrays and missing entries. Decisions compare
against unchanged source type checking. Strict typing covers both complete
files. No quantum instructions or model estimates are emitted. Existing full
complex and measured workspace evidence is reused. Mixed primitive bodies and
arbitrary source graph adaptation remain explicit Q-0937 audit boundaries.

## Shared classical action assertion, 2026-11-30

The existing Cartesian helper now belongs to Testing's private _classical_action
module. The pytest adapter re-exports that exact function, preserving existing
callers and optional reference dependency policy. Generic type parameters
replace the helper's unrestricted Any annotations. NumPy retains array-aware
equality. Input declaration order, empty domains, the zero-argument singleton
product and callback failure propagation are verified. Existing complete
signed-adder source/classical/physical and measurement evidence is reused.
This move emits no quantum instructions or modeled resource estimates.

## Complete interchange connection assertions, 2026-11-30

The private _component_connection_checks module ports all six individual
connection assertions and the original four-stage composite assertion using
existing ComponentPort/Connection/Declaration records. Boundary membership and
duplicates, positive quantum width, loose/severity dtype compatibility, port
direction, indexed rank/bounds, internal declaration membership and duplicate
producers/consumers retain their source order. Native diagnostics use ValueError
and existing neutral records. There is no new graph representation.

An actual unchanged TestParallelCombo decomposition serializes through its
original codec and passes the native assertions on the resulting full table.
Negative fixtures exercise every graph fault category. Original testing accepts
missing boundary endpoints and negative indices because it only checks observed
boundaries and upper bounds. Those behaviors are retained by this inspection
helper, separately from stricter executable Program admission. The source's
final produced/consumed difference checks subtract the union of all observed
endpoints and therefore cannot fail; no invented completeness guarantee is added.

These assertions emit no primitives and own no workspace. Existing exact
append/complex-state, measured-branch and cleanup evidence is reused. Complete
Q-0937 still requires the final definition-by-definition audit of all wrappers
and supported source-to-native graph contexts.

## Complete native example make check, 2026-11-30

The private _example_make.check_component_example_make checks the actual lazy
factory result against ComponentExample.component_type. The native declared
class replaces both the foreign Bloq base and bloq_cls checks. There is no
common native component base because Program, model and format records have
different domain owners. PASS, wrong-class FAIL and factory ERROR outcomes
compare against the unchanged source checker, including the exact factory
error message. Cancellation propagates. No public export or RegisterExample
behavior changes. This reporting helper emits no primitives or model costs.

## Caller-relative notebook execution, 2026-11-30

The existing notebook_execution owner now includes execute_notebook(name),
resolving the path from the actual caller filename and retaining the original
600-second/python3 defaults. It reuses execute_notebook_node and Jupyter kernel
ownership. Original and native helpers read the same caller-relative fixture
and invoke identical executor options. Missing notebooks propagate read errors.
The complete 23-case notebook regression includes actual kernels, complex-state
append and process cleanup. Its first sandboxed run failed local socket binding;
the complete elevated rerun passes. Strict typing covers both complete files.

## Example decomposition and typing wrappers, 2026-11-30

The private _example_protocol_checks owner accepts explicit signature and
decomposition adapters for ComponentExample and composes the existing graph
assertion and actual-edge type checker. Atomic declarations return NA, absent
decomposition returns MISSING (NA for typing), existing missing-expansion or
NotImplementedError returns MISSING, structural graph failure returns FAIL,
and unexpected factory/protocol errors return ERROR. Cancellation propagates.
No new component base, exception type or graph representation is introduced.

Eleven source-differential scenarios compare valid, atomic, unimplemented,
invalid-connection and unexpected-error paths in both modes. The corrected
source fixture returns its CompositeBloq directly and injects a real type
fault; the initial fixture incorrectly called CompositeBloq.decompose_bloq and
supplies no acceptance evidence. The corrected joint regression passes32cases,
and strict typing passes both complete files. The finite typed-call profile
remains explicit. This adapter emits no primitive instructions or model costs.
