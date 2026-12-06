# Frozen reference inputs for local and hosted tests

## Complete Cirq register boundary consumers, 2026-12-01

Six complete register-export/import, gate-metadata, testing, qubit-manager and
controlled-Y files now use the existing unavailable_reference boundary for all
eight reported optional imports. Mandatory missing dependencies retain their
original exceptions, and optional collection reports absence. The complete79
cases pass with strict typing on all six files. The unchanged global policy
scan decreases533to525 findings, and remaining findings still fail the gate.

The complete export regression also exposed an obsolete expectation that
static sdg/tdg conversion must fail. Approved Proposal123 already admits those
operations. The test now verifies lossless conversion and the exact complex
operator against register placement. Source-triggered notebook markers are
registered by the external verification entry without changing repository
marker policy. Initial marker-registration failures provide no acceptance
evidence. Existing physical ownership, full matrix and feedback checks remain.
Black/Ruff, scope, architecture, IR and API checks pass. No runtime resource
model, gate implementation or source decomposition changes.

## Complete controlled lookup dependency consumers, 2026-12-01

Both complete controlled-QROAM SDK-boundary and indexed-component files now
guard all twelve reported Cirq/NumPy imports using the existing mandatory and
optional missing-dependency boundary. Actual source refusal probes, bounded SDK
matrix columns, indexed source gate order, all complex measurement branches
and workspace assertions retain their implementation. The complete88cases
pass, including the seven real dependency-mode cases. Strict typing passes
both files after explicit Pauli literals, gate callback return, complex phase
annotation and preserving the DynamicCircuit receiver across append.

The unchanged global policy scan decreases545to533 findings. Remaining533
findings still fail the global gate. Black/Ruff, Integration scope and whitespace
pass; architecture/IR/API from the same batch are reused. No resource convention
or source behavior changes. Physical primitives and source model evidence stay
with the existing tests. Git publication is pending after two preceding push
transport timeouts; local evidence alone does not close a source parent.

## Shared classical check collection boundary, 2026-11-30

The complete shared classical-action consumer now guards its NumPy and typing
imports through unavailable_reference. The current full policy scan was547
findings before this correction and545 afterward, with no added findings. The
two new unguarded imports came from the shared-check migration and are resolved
here. Historical545 observations predated those imports. Nine complete
consumer/dependency-mode cases pass without skips, including real optional and
mandatory subprocesses. Strict typing, Black/Ruff and scope pass. Existing
100-case source/testing closure and architecture/IR/API evidence is reused.
The global policy still fails on the remaining545 findings. No policy rule,
comparison assertion, resource model or numerical path is weakened.

Integration owns source acquisition and validation through
`tools/ci/ftqc_source_inputs.py`. Verification consumers read the existing native
`docs/development/ftqc_source_inventory.csv`; it is the sole source of file IDs,
paths, revisions and Git blob identities. The personal migration-progress CSV is
not a test dependency. Its 1,280 ordered ID/path/blob rows compare exactly with
the native inventory before consumer migration.

## Interface and ownership

`read_inventory` validates every declared source record without filtering on the
historical availability labels. `SourceFile` is an internal validated CSV row,
not a runtime or public program contract. `prepare_sources` consumes one source
archive per declared revision and a destination. `verify_sources` requires every
declared file's exact Git blob. File bytes and source executable bits come from
the original archive; no reference code is patched or normalized.

The two source revisions are Qualtran v0.7.0
`bcb17bb25360ed68ce3bc084645db3e929799389` and its later Kickmix subtree at
`9a0c11a4ee7697c082fbf8f2e1e8bf4a71fcb453`. Both archives come from the public
`quantumlib/Qualtran` repository. Downloading uses no credentials, a bounded
request and a 64 MiB archive limit. Staged declared sources have a 512 MiB limit.
Final copying must leave at least 1 GiB free. Existing destinations are verified
read-only; changed or incomplete ones refuse rather than being repaired.

New snapshots are checked in private staging, copied into an exclusively created
destination and verified again. A failed new copy removes only that newly owned
destination. Unsafe paths, duplicate identities/archive entries, nonregular
source members and changed hashes refuse. Archives are read as data; no archive
member executes during preparation. Standard-library code keeps this step
independent of Torch, Qualtran, Kickmix and optional developer SDK installation.

From a prepared source checkout, the standalone command is:

```console
python tools/ci/ftqc_source_inputs.py \
  --archive-cache /tmp/fq-reference-archives \
  --destination /tmp/fq-reference-sources
```

It prepares source files only. Reference tests' normal sibling directory is
`../ftqc-reference-env`; use that destination only for a fresh CI checkout.
The existing local G2 reference environment contains independently owned SDKs
and evidence and must not be replaced. Standalone C++ oracle generators use
`--inventory docs/development/ftqc_source_inventory.csv` where they accept an
explicit inventory. They retain their direct-script invocation and numerical
source bodies.

## Acceptance boundaries

This source owner supplies the complete declared source snapshots. It does not
install a scientific environment or create a substitute for missing Jupyter
templates, multiple SDK profiles, compiler toolchains or local helper artifacts.
Those consumers must be audited and supplied before the complete nightly and PR
parents Q-0009/Q-0011 can close. Missing references must not be hidden by marker
exclusions or silent skips. No hosted workflow, notebook refresh, security scan,
upload or G3 gate is run by source preparation.

The CSV migration changes only equivalent provenance inputs. Original reference
bytes, mathematical test bodies, gate/operand/feedback assertions and stored
numerical corpora remain unchanged. Source comparison imports use each object's
defining module with runtime identity checks against the original reexports.
Tests that intentionally exercise runtime acceptance beyond external annotations
retain those original inputs at an explicit dynamic SDK boundary. Concrete
constructor unions and shape/type assertions preserve exact oracle calls.
Tests exercise snapshot verification,
unchanged existing trees, late corruption, refusal/rollback, exclusive ownership,
download limits and low-space refusal. Source bytes and operational environment
qualification remain distinct evidence.

The module has no quantum registers, bit order, complex amplitude, primitive
stream, analytical gate model, measurement history or work-qubit ownership.
Algorithm and runtime owners retain those responsibilities and their evidence.

## Installed notebook template data

`tests/unit/notebook_data.py` owns the three test consumers' template location.
It reads the installed nbconvert distribution's RECORD and resolves its declared
Markdown template root, covering both pip prefix and target layouts. Reading
RECORD directly preserves evidence of missing declared files that
`Distribution.files` can filter out. Missing, absent or ambiguous declarations
refuse; templates are neither copied nor synthesized.

Notebook execution, command-line export and widget conversion use this same
installed data owner. Existing kernel isolation, cleanup, subprocess deadlines,
complex-state/append checks and local documentation rebuild consumers remain
unchanged. This establishes data location, not a substitute SDK version/profile
qualification. No scientific packages, hosted job or ReadTheDocs build are
installed or launched by this helper.

## Isolated source format and lint profiles

The existing dependency policy owns `ftqc-reference-format` and
`ftqc-reference-lint`. Their exact versions reproduce the already qualified
source-tool consumers: Black 24.8.0, flynt 0.78, isort 5.10.1 and astor 0.8.1;
Pylint 3.3.9 with astroid 3.3.11, dill 0.4.0, mccabe 0.7.0, platformdirs 4.5.1,
tomlkit 0.13.3 and isort 5.10.1. Installed license notices were inspected for all
eleven profile entries. These are test tools, not runtime dependencies or new
production extras. Upstream format and Pylint requirement bounds and locked
versions remain unmodified. Existing complete command/diagnostic comparisons
qualify these selected tools; this does not install the entire upstream
scientific `format.env.txt` or `pylint.env.txt` environment.

The reusable `prepare-ftqc-reference-inputs` composite action first prepares the
verified 1,280-file source snapshot, then installs the two small binary-only tool
profiles into separate sibling targets. Both the FTQC comparison lane and CPU
nightly caller use it after their native base dependencies. Explicit `--no-deps`
is limited to these enumerated test targets, with common utilities supplied by
the qualified CI interpreter. It never replaces the primary quality toolchain,
uses source builds or changes production dependency installation.

The existing source-aware consumers read `format-command-deps` and `lint-deps`
and retain actual check/apply output, status propagation, failure combinations,
source copyright edge behavior and original diagnostic equality. Other SDK
profiles, wheel/cache inputs, external graphics tools and complete hosted-suite
execution remain separate prerequisites before Q-0009/Q-0011 can close.

## Open optional-reference collection prerequisite

The complete native dependency/CI regression also runs the existing optional
reference guard. It reports 759 unguarded optional imports across the current
checkout after removing three needless NumPy imports from oracle shape checks.
The same 759 findings occur under the preceding dependency policy: declaring the
two new tool profiles neither introduces nor exempts these findings. The guard,
its test, marker selections and refusal rules remain unchanged. This is an open
G2 integration check, not a passing hosted-suite result or a grandfathered
exception. Full Q-0009/Q-0011 and G2 acceptance require its actual resolution.

## Missing-dependency contract for collected comparisons

`tests/_reference_dependencies.py` is a test-only boundary for literal optional
imports. A guarded import catches only `ModuleNotFoundError` and delegates the
same error object to `unavailable_reference`. Ordinary optional collection
explicitly reports the unavailable dependency as a module skip. When
`FLAGQUANTUM_REQUIRE_FTQC_DEPENDENCIES` is set to any value other than `0`, the
original error and cause are raised. An unset value is equivalent to `0`.
Unrecognized settings therefore cannot silently enable optional behavior.
Other import errors, numerical errors and source failures are not caught.

The shared FTQC input action sets mandatory mode for both reference CI and CPU
nightly. New absence guards must use this boundary, retain their original
imports/types/math and prove that available SDKs execute unchanged. No marker
selection, source bytes or dependency checker rule is relaxed. Real subprocess
checks cover both presence/absence modes: a required missing SDK fails collection,
while a present SDK runs the comparison in both modes without skips. Migration
of the 759 actual guard findings remains required; this contract alone does not
close that check or certify unrelated historical skips.

## Arithmetic and alias collection dependency closure — 2026-11-30

Nine complete Add, modular-control, alias-preparation and And reference files
now route each reported NumPy, Cirq and Matplotlib import through the existing
ModuleNotFoundError boundary. Available packages execute the original test
bodies and assertions. Missing dependencies explicitly skip optional collection
and retain the original failure in mandatory mode. The guard implementation,
policy scan, markers and numerical comparison logic are preserved.

The complete nine-file regression passes 310 cases with 20 existing warnings.
The existing real subprocess dependency-boundary suite passes seven cases,
covering available/absent packages in optional/required mode and exact exception
identity. Strict typing passes all nine files after resolving pre-existing
annotations in alias tests and the invariant dictionary key type in the Add
tensor comparison. The complex initial phase uses an explicit complex type.
No model, arithmetic formula, gate comparison or assertion is weakened.

The unchanged full dependency-policy scan reports 580 findings before this
batch and 569 afterward. All eleven removed findings belong to these nine
files. This actual current baseline supersedes earlier historical 576/578
counts. The remaining findings keep Q-0009/Q-0011 open. Full source workflow
and environment-lock acceptance remain independent of this collected-file
closure. Architecture, IR and protected API checks pass. Primitive/model,
measurement and complex-branch evidence remains with the unchanged domain
owners and complete reference regressions.

The direct Pylint input probe finds all eight distributions installed, but its
openfermion resources extra still lacks PySCF, JAX, JAXlib and ASE. Their
previously declined installation is not retried. Q-0100 therefore remains open.

## Fourier and phase dependency collection closure — 2026-11-30

Eight complete textbook/approximate/phase-gradient QFT, controlled-phase,
programmed-phase, window/QPE, scalar-phase and Rz source comparison files now
use the same required/optional import boundary. Nine previously unguarded
imports are resolved. The unchanged global scan decreases from 569 to 560
findings. Remaining findings still prevent complete CI parent acceptance.

The complete batch passes 205 cases with 15 retained source warnings. After
final fixture typing, all 86 window/catalogue cases pass independently. Strict
typing passes all eight files. Quibit indices derive from the explicit source
wire tuple, and original child classes are checked before reading their typed
attributes. Existing gate order, source models, complex branches and clean work
assertions remain intact. Black/Ruff, Compiler scope, architecture, IR, API and
whitespace checks pass.

Initial complete execution found four setup errors because the retained source
catalogue imports its notebook marker under native strict-marker policy.
The window file now registers that existing source metadata marker in a
module-scoped autouse fixture before catalogue construction. A first attempted
registration in the test body ran after fixture setup and did not fix the
errors. Final acceptance uses the earlier fixture registration. Marker
strictness and test selection are preserved. No original reference is edited.

## Hubbard diagram, stored graph and LP14 collection boundary — 2026-11-30

Five complete Hubbard hopping/interaction/SELECT-symbol, stored PREPARE graph
and LP14 channel files now guard six optional imports through the existing
required-reference boundary. Their strict typing passes as complete files.
The diagram tests retain their declared X/Y symbol domain, and the source text
lookup verifies string values before using string operations. No gate stream,
model formula, measurement branch or workspace assertion is removed.

The unchanged global dependency-policy diagnostic count decreases from 560 to
554. Other Hubbard PREPARE/SELECT/walk/GQSP/catalogue files retain their original
content and open dependency findings. An initial ten-file strict run reported
52 pre-existing typing errors. Those files need their own complete typed
closure. The initial broad regression was interrupted through its owned session
and supplies no acceptance result. Only the final five-file run is evidence.
Architecture, IR and public API gates pass. No parent is accepted from an
optional-import correction alone.

The final scoped regression passes all 67 cases in 99.10 seconds, including
the seven real subprocess dependency-boundary cases. Black, Ruff, whitespace
and Compiler scope checks pass for all five complete files.

## Complete field reference dependency boundaries — 2026-12-01

The complete addition and square audits and the multiplication, inverse and
linear factory snapshot files now guard their optional NumPy, Cirq and Galois
imports with the existing required-reference boundary. Required runs preserve
the original missing-module error. Optional runs report an explicit skip.
The unchanged five-file regression passes 167 cases without skips, retaining
literal gate streams, complete complex states, workspace assertions, source
adjoint defects and separately reported resource models. Ten actual missing-SDK
subprocess probes verify both dependency modes. No parent acceptance is inferred
from these import corrections.

The global dependency diagnostic decreases from 525 to 513 findings and still
fails. Strict typing, Black, Ruff, team scope, architecture, multilevel IR and
public API checks pass. Execution uses the existing proposal083 Python environment
and locked reference paths because the older interpreter lacks pytest. Plugin
autoload is disabled after an unrelated installed platformdirs pytest entry point
fails to import. No dependency was installed and no reference source was changed.

## Complete logical-basis and argument dependency boundaries — 2026-12-01

The complete logical-basis descriptor, logical-vector and proto-argument audit
files now use the existing optional-versus-required reference boundary. Required
execution preserves missing NumPy/SymPy errors. Optional execution explicitly
skips unavailable inputs. Five module/dependency pairs are exercised through
both modes with actual subprocess import interception, all ten cases passing.
All three complete files pass together in mandatory mode,290cases without skips.
Strict mypy covers the three files and shared subprocess fixture. Black/Ruff,
Compiler scope, architecture, IR/API and diff checks pass. No reference source,
checker rule or exclusion changes. Quantum gate/work/model evidence is unchanged.

Current global dependency output contains514findings and remains failing.
A direct comparison using the unchanged checker on the three touched files finds
one HEAD diagnostic, for unguarded NumPy in logical vectors, and zero afterward.
The earlier513receipt predates newer changes and is not a current HEAD baseline.
SymPy's mandatory behavior is verified by real imports even though the static
optional-root rule does not diagnose that root. These corrections do not accept
Q0898 or the whole workflow/dependency parents. Proposal134 separately awaits
approval for preserving the original symbolic one-bit constructor width.

## Complete integer-basis reference boundaries — 2026-12-01

The complete register integer-vector source audit now routes missing Qualtran
and Cirq through unavailable_reference. Its existing optional mode explicitly
skips, while mandatory mode preserves the missing-module error. Both concrete
bit-order/complex-action and symbolic/empty source-boundary paths are tested.
The complete basis-factory file similarly guards missing SymPy at collection.
Eight real subprocess cases exercise all four missing-module/entry profiles in
both modes. All four related complete files pass71cases without skips, retaining
source gates, operand order, full complex amplitudes, clean release, normal
append and separate source-model resource assertions. Strict typing passes all
three changed files. Black/Ruff, Compiler scope, architecture, IR/API and diff
checks pass. No source reference, production algorithm or checker rule changes.
This closes the two files' required-reference failure behavior. Whole G2 parents
remain subject to their existing source-role and constructor-width obligations.

## Complete classical-array and conjunction tensor dependency batch — 2026-12-01

Four complete source comparison files now guard NumPy through the established
required-reference owner. These files cover directional classical arrays,
original classical tensor disposition, explicit component tensor providers and
measured conjunction tensors. Eight actual missing-NumPy subprocess cases pass
in optional and mandatory modes. The complete116case regression passes without
skips, retaining48source numerical warnings in And tensor contractions. Complex
states, source call order, measurement branches, work cleanup, provider
replacement/gradients and separate primitive/model assertions are unchanged.

Two invariant label-map annotations now match the shared source-binding owner.
The conjunction fixture imports its Program constructor from its authoritative
Compiler module instead of an incidental example re-export. Strict mypy passes
four files under normal configuration. The classical-array fixture additionally
uses the locked source as MYPYPATH with follow-imports=silent so its real Bloq
base class is resolved; it passes separately. This is a scoped five-file receipt,
not whole-repository type certification. No cast, ignore or checker suppression
is introduced. Black/Ruff, Simulation scope, architecture, IR/API and diff pass.

The unchanged global dependency scan now reports510findings, down from514.
The four removed findings are exactly the four touched source comparison files.
The global check still fails. This dependency closure does not accept the whole
workflow parent. Production numerical functions and frozen references remain
unchanged. Original warnings remain visible.

## Complete sampling and measured-phase consumers — 2026-12-01

The complete classical-distribution and measurement-phase verification files
now share the optional/mandatory NumPy/SymPy import boundary. Six fresh actual
absence probes pass in0.68s. Required mode retains the original missing-package
exception. Optional mode explicitly skips the unavailable reference consumer.
No original phase, random-state, fixed-value precedence, exception-order,
complete complex branch, copied-work erasure or primitive/model assertion is
removed. The fixed-signature callback remains an intentional external callback
boundary so surplus measurement ports retain the actual Python arity failure.

Both complete files pass147cases without skips/warnings in1.70s. Strict typing
covers all three changed Python files. Black/Ruff, Simulation scope,
architecture, IR/API and whitespace checks pass. Global dependency findings
decrease476to474, and the unchanged global gate still fails. This verification
batch emits no quantum primitives and adds no analytical cost model. Existing
G2 parent acceptance remains1258/1280 with22open and9active. Proposal135 is a
separate pending standalone relational argument contract; Proposal134 remains
pending. Scientific installation remains declined and ReadTheDocs deferred.

## Complete sampled-output binding consumer — 2026-12-01

The complete output-distribution consumer now uses the same optional/mandatory
NumPy/SymPy boundary as its accepted sampling and measurement dependencies.
Four actual missing-dependency probes pass in0.71s. The complete three-file
sampling/measurement/binding chain passes190cases without skips or warnings
in2.00s. Original scalar-only sampling, array refusal without RNG consumption,
value identity, symbolic validation order, full leaf phase and random-state
assertions remain intact. Strict typing covers both changed Python files.
Black/Ruff, Simulation scope, architecture, IR/API and whitespace pass.

Global dependency findings decrease474to473 and the unchanged global gate still
fails. Existing full-complex measurement, feedback, clean copied work and
independent observed/model receipts are reused from the complete dependency
files in this same regression. The binding verification adds no primitive or
analytical model and closes no incomplete G2 parent. The prior147-case sampling
commit595f7630b is locally accepted but its publication was pending after two
bounded low-speed push timeouts at intake. Proposals134/135 remain pending.

## Complete register output assembly consumer — 2026-12-01

The complete register-output assembly file now shares the optional/mandatory
NumPy/SymPy boundary. Four actual absence probes pass in0.53s. Existing exact
scalar identity, missing-entry errors, row-major collection, contiguous array
layout, signed/unsigned storage thresholds and65-bit XOR roundtrips remain
active. Array results are explicitly narrowed before dtype/layout assertions.
Four complete assembly, binding, measurement and sampling files pass290cases
without skips or warnings in2.19s. Strict typing covers both changed Python
files. Black/Ruff, Simulation scope, architecture, IR/API and whitespace pass.

The unchanged dependency checker decreases473to472findings and still fails.
Existing measurement complex channels, copied-work cleanup and independent
primitive/model assertions are reused by the same complete regression. This
consumer introduces no quantum primitive or model. It closes no incomplete G2
source parent. Prior595f7630b/b11622404 publication remains pending at intake.
GitHub API requests and local credential resolution succeed, while Git reference
advertisement reads time out. Diagnostics expose no credential values. Protected
Proposal134/135 and declined scientific dependency installation remain separate.

## Complete register input binding consumer — 2026-12-01

The complete input-binding consumer now uses the shared optional/mandatory
NumPy/SymPy boundary and precise function annotations. External raw fixture
values and source callback values retain their original types. Scalar identity,
masked subclasses, row-major order, range-only arrays, exception causes and
symbolic refusal assertions remain active. The normal circuit append path still
checks all complex amplitudes of four two-bit XOR words, a spectator wire,
exact inverse restoration and separately queried source resources.

Five complete input/output/sampling/measurement consumers pass408cases without
skips or warnings in2.48s. Four new actual missing-package probes are included
in six selected passing probes in0.67s. Strict typing covers both changed Python
files. Black/Ruff, Simulation scope, architecture, IR/API and whitespace pass.
Global dependency findings decrease472to471; the global gate still fails.
This verification closure adds no primitive or model and closes no incomplete
G2 parent. The previous three pending commits are now published, independently
verified throughbc0a284283a92a32145dd7d4ba7a7802d339fe91. Proposal134/135
remain pending. Scientific installation remains declined.

## Complete integer validation consumer — 2026-12-01

The complete scalar/array integer validation consumer now shares explicit
optional/mandatory NumPy/SymPy handling. All functions are strictly annotated;
raw external width fixtures retain their original diagnostic types. The source
range-only array behavior, noninteger diagnostic values, zero/symbolic widths
and NumPy width overflow are preserved. Six complete validation, binding,
assembly, sampling and measurement consumers pass453cases in2.44s with no
skips. Two original/native overflow warnings are retained. Four actual missing
package probes pass in0.48s. Strict2, Black/Ruff, Simulation scope, architecture,
IR/API and whitespace pass. Existing complete complex-state, feedback, clean
work and independent primitive/model receipts are reused in this regression.
This consumer adds no quantum primitive/model and closes no incomplete parent.
Global dependency findings decrease471to470 and the global gate still fails.

## Complete integer encoding consumer — 2026-12-01

The complete integer encoding consumer now guards SymPy alongside NumPy with
the shared optional/mandatory boundary and is strictly annotated. Callback and
raw diagnostic fixtures are explicit external boundaries. Scalar and array
encoders retain the source's different zero/symbolic/large width, shape, dtype,
broadcasting and invalid-value behavior. Array return types are narrowed before
dtype assertions. Seven complete codec/validation/register/measurement/sampling
files pass842cases in2.68s with no skips and five retained source/native/NumPy
warnings. Four new absence probes are included in six selected passing probes
in0.68s. Strict2, Black/Ruff, Simulation scope, architecture, IR/API and whitespace
pass. Global dependency findings remain470; the checker already recognized the
NumPy guard and this change does not claim a diagnostic reduction. Existing
complex-state, work cleanup and separately queried resources are reused. No
new primitive/model or incomplete parent closure is claimed. Two bounded pushes
of164bd5b20 failed low-speed timeouts; independently observed remote remains
bc0a284283a92a32145dd7d4ba7a7802d339fe91. Subsequent local commits are pending
publication, not delivered to that remote.

## Complete vectorized integer encoding consumer — 2026-12-01

The complete Montgomery/default-vectorizer consumer now guards SymPy alongside
NumPy and strictly annotates source diagnostic fixtures and replacement
callbacks. Replaceable encode/decode helpers retain concrete ndarray inputs,
integer widths, signed flags, output identity and call order. Source default
vectorization remains distinct from optimized unsigned masking. Eight complete
vectorized/codec/validation/register/measurement/sampling consumers pass982cases
in2.84s with zero skips and five retained diagnostic warnings. Four new actual
absence probes are included in ten selected passing probes in1.03s. Strict2,
Black/Ruff, Simulation scope, architecture, IR/API and whitespace pass. Existing
append, full complex-state, inverse, feedback, clean-work and resource receipts
are reused. No primitive/model or parent closure is added. Global findings
remain470, including the previously measured unchanged integer-codec gate.


## Complete block-encoding UI dependency boundary — 2026-12-01

The complete block-encoding UI comparison now routes missing NumPy through the existing optional/mandatory reference boundary. Original26factories, all signatures and nested metadata, actual source sections, fresh interfaces and refusal scenarios are preserved. The complete file passes29cases. Eight selected real absence probes and related shared cases pass, for37total cases. Strict two-file typing, Black/Ruff, Ecosystem scope, architecture, IR/API and whitespace pass. The unchanged global dependency scan decreases470to469findings. This workflow dependency emits no quantum primitives or new estimates and does not close either CI parent.

The initial combined intake also ran the complete Chebyshev external file and found an existing stale physical-count assertion (observed568versus520). Its30strict diagnostics and that execution discrepancy remain independently actionable. That file is unchanged by this accepted UI commit. The first six missing-SDK probes passed before it was separated; the final published selection preserves only the UI change. Original source code, comparison mathematics and checker policy remain unchanged.


## Complete chemistry UI dependency consumer on 2026-12-01

The complete chemistry catalogue consumer now guards its optional NumPy import through the existing unavailable_reference boundary. All43complete consumer cases and two actual optional/mandatory absence profiles pass45cases. Strict2, formatting, Ecosystem scope, architecture, IR/API and whitespace pass. All40original factory metadata comparisons and existing programme/encoding assertions remain active. This dependency adaptation emits no quantum instructions and introduces no resource model. Global dependency findings decrease461to460, with the remaining gate failure retained. Receipts use g2-chemistry-ui-dependency-20261201 in ftqc-reference-env.


## Complete remaining UI catalogue consumers on 2026-12-01

Miscellaneous, Basic Gates and rotations complete consumers now use the shared optional NumPy boundary. All119existing consumer cases and six real optional/mandatory absence profiles pass125cases in143.64seconds. The complete rotations export finishes normally. Strict4, Black/Ruff, Ecosystem scope, architecture, IR/API and whitespace pass. Three source drawing imports use their defining module with identical object identity. Complete original factories, register metadata, parameters, deterministic encodings, recursive child files and score geometry assertions remain active. The global dependency gate remains failed with457findings, reduced from460. Existing physical complex-amplitude, clean-work and separate gate/model receipts are reused. No parent G2 acceptance is inferred. Receipts use g2-ui-catalogue-dependencies-20261201 in ftqc-reference-env.

## Complete classical-simulation replacement consumer, 2026-12-01

The complete test_classical_sim_source_replacement.py consumer uses the shared NumPy dependency guard. Two real missing-dependency profiles distinguish optional skips and mandatory failure. Defining-module imports, array narrowing and explicit dynamic upstream fixture boundaries repair strict typing without changing original source or assertions. The complete consumer and absence profiles pass 39 cases. Strict typing, Black/Ruff, Simulation scope, architecture and IR/API checks pass. Full complex append isometry, clean spectator and separate primitive/model evidence are retained. This verification repair adds no algorithm implementation or parent acceptance.
