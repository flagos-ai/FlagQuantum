# Developer distribution extraction

Extract the complete main-owned validation and benchmark implementations into
separately installable repository distributions. No incoming-only implementation
is copied from the unpublished PR 1084 rehearsal. Preserve algorithms, scientific
assertions, schemas and all frozen artifacts. Update maintained imports, module
CLI invocations and source-layout configuration atomically; remove old internal
files without forwarders.

Validation owns correctness helpers and evidence validators. Benchmarks owns
workload runners and measurement/report generation. Neither belongs in the
production wheel. Install both with pip install -e tools/validation -e benchmarks.
Repository pytest uses their src directories directly; command-line tools and CI
must install the developer distributions before invoking their module CLIs.

## Finite public compatibility

Runtime owns PhaseAwareWatchdog, ProgressSnapshot and StallDiagnosis. Retain their
historical flagquantum.testing.watchdog serialization locator and parent exports:
tests/fixtures/runtime_watchdog/original-public-types-v0.4.json and the existing
public-payload tests prove released pickle paths, including method locators.
Removal requires an approved versioned payload migration and release window.

Keep only a lazy require_general_mps_capacity binding for the exact-byte workload
benchmarks/internal/evidence/general_mps_capacity_16.py. Its release manifest
binds the original file digest. The implementation belongs to the separate
validation distribution and is loaded only on explicit access. Removal requires
an approved successor workload and manifest. Frozen workload bytes and manifests
remain unchanged. Internal consumers must use the authoritative new owners.

## Acceptance

Pending source, installed-wheel and published CI qualification. Verify original
correctness and certification tests, benchmark registry/CLI tests, API and
architecture checks, all maintained consumer imports, product wheel exclusion,
standalone developer wheel installation and retained serialized payload locators.
No broad passing claim is made by this preregistration.

## Local qualification checkpoint

All 45 main implementation files move from the production package. After
normalizing namespace strings and removing import declarations, 43 of the 44
Python modules have identical ASTs. The one executable adjustment is the QEC
runner repository-root depth (parents[2] to parents[3]) required by the new src
layout; its complete benchmark contract file passes. README is the other move.

Original certification, correctness and serialization compatibility: 268 passed.
All 21 affected benchmark-contract files: 335 passed, three optional skips.
CLI/registry/report selection: 102 passed. Additional runners and training
example: 16 passed. Offline CI, supply-chain and native-gradient contracts:
94 passed. These selections overlap and must not be summed as unique tests.
Ruff, Black, protected API and architecture gates pass. Vocabulary and layout
qualification remains running; full published CI and product wheel are pending.

Both separate developer wheels build offline, install into a fresh target and
import from that target. The benchmark registry exposes 23 runners. Neither
wheel contains production flagquantum package members. Frozen MPS workload,
manifest and original watchdog fixture bytes equal the current main baseline.
The product retains only __init__.py and watchdog.py in testing; benchmarking
has no directory or forwarding module. Seven finite public bindings are listed
in developer-distribution-public-compatibility.csv.

CLI installation now belongs to the benchmark distribution. CI offline
editable installation and hosted development installations include both developer
distributions. The dedicated Linux performance workflow installs their local
packages before invoking the benchmark module. Scientific schemas and command
arguments remain unchanged.

The complete vocabulary/layout selection finished with 112 passing and three
failing cases in 472.47 seconds. Failures were historical renamed-definition
locators after whole-file relocation. Resolve their paths through the existing
whole-file source mapping when the former symbol has already been renamed;
contracts and test assertions remain unchanged. All three failing cases pass
on complete retry in 133.24 seconds. Existing source-relocation tests pass 9/9.
Repository hygiene passes, with existing repository-growth notices retained.
No full-suite repeat is claimed after the one-line locator correction.

## Published offline bootstrap correction

The first published runtime jobs exit before test execution because the locked
image manifest still contains the former benchmark CLI. Normalize only the exact
historical flagquantum-benchmark entry; unknown scripts and all dependency/build
requirements remain compared. Remove the now-empty product scripts table.
The actual checkout versus main baseline manifest comparison passes, and all
41 offline-environment tests pass, including positive and negative script probes.
No image dependency exception, contract update or scientific test relaxation.

## Published documentation link correction

The relocated benchmark README retains two relative links based on its former
package depth. Correct their repository-relative depth before requalification.
Preserve both target documents and their scientific baseline content. Run the
complete documentation-link gate after editing; do not exclude the moved README.

Qualification: all 1,990 Markdown files pass the full local-link and anchor
gate. The native macOS arm64 product wheel builds offline in 12.29 seconds
(4,266,631 bytes), and the sdist builds in 2.31 seconds (3,198,879 bytes).
Both pass artifact policy and exact Python source membership/byte comparison.
The wheel contains no retired benchmarking modules and only the two documented
public testing compatibility files. A fresh target installation, with the
existing PyTorch dependency placed beside it using a symlink, loads the native
extension, executes a Bell-state circuit, round-trips the historical watchdog
type through pickle, and confirms the retired benchmark module is absent.
The initial split-directory target probe failed to locate PyTorch OpenMP; its
receipt is retained, and no wheel or library-path code was modified.
Published CI and execution-duration qualification remain pending.

## Verification ownership relocation

Published coverage shard 111 detects the deleted benchmarking ownership glob.
Move verification ownership to the actual developer distribution source roots,
keeping the finite public testing package assigned. Run the complete ownership
policy tests, including tracked-path coverage and dead-pattern checks.

All 18 ownership policy tests pass in 0.97 seconds, including complete
tracked-path classification and owned-pattern existence. No test was changed.

## Core shard wall-time correction

Current commit core-3-12 shard zero succeeds but takes 659 seconds: 531 seconds
inside pytest plus 128 seconds source/environment/report overhead. Preserve the
complete tier selection and deterministic partition, increase this matrix from
four to eight shards, and assign each to an existing validation runner label.
No source assertions or duration hints change. Runtime shard wall-time remains
separately pending; published execution must be measured again.

Partition qualification: 55 tests pass on initial grouped selection; one
parallel timing case fails because the local environment lacks pytest-xdist.
After installing the declared test plugin, all nine partition/timing tests pass
in 0.51 seconds. CPU-budget and dependency-policy tests already pass unchanged.
All four added runner labels preexist in the workflow. Published timing remains
unproven. Runtime shard38 includes one206.47-second case and setup overhead;
it remains a measured gap rather than receiving an unqualified shard increase.

## Eight-shard routing witness reconciliation

Coverage shard 234 fails because the routing witness still requires four core
shards after the measured wall-time correction. Update the explicit expected
matrix to eight and recipient cardinality to ten (two older-Python jobs plus
eight Python 3.12 shards). Retain qualified-slot membership, runtime exclusion,
coverage exclusion and six distinct host checks: added slots use the same four
qualified core hosts. Run the complete runner-routing file and partition tests.

Complete routing verification exposes a real slot collision: the four newly
selected labels already belong to runtime jobs. Replace only those core routing
entries with qualified, unused slots on the same six existing core hosts:
14/cpu01, 14/cpu16, 17/cpu16, and 11/cpu02. Preserve the eight-way partition and
all separation assertions. Qualification ledger and workflow/coverage ownership
were inspected before selection.

Qualification after slot correction: all 36 runner-routing and deterministic
partition tests pass in 1.83 seconds. Ruff, Black and diff whitespace checks pass.
This verifies routing membership and separation; published wall-time and full
CI acceptance remain pending.

## Strict audit and hardware policy consumers

Published54a40core shard2 exposes the hardware policy witness retaining the old
four-shard literal. Reconcile its exact trusted routing constant with the eight
qualified unused recipients; preserve fork rejection checks. Supply-chain fails
because new repository-owned developer distributions are not PyPI projects.
Exclude only the exact three repository-owned distribution names from the
third-party pin snapshot; continue auditing all installed transitive dependencies
and similarly prefixed external names. No vulnerability ignore or strict-mode
change. Add a synthetic mixed-owner snapshot witness and run audit/routing/security
policy tests.

Qualification: all62audit snapshot, hardware reachability, supply-chain and
runner routing tests pass2.50s. RuffBlack/diff checks pass. Exact owner exclusions
retain similarly prefixed external packages and transitive dependencies.
Published full audit and CI remain pending.

## Incremental build removal ownership

The incoming migration rehearsal observed95deleted modules reincorporated from stale build/lib Python output. The same setuptools build command packages this extraction. Preregister removal of generated product .py outputs absent from the build_py declared output set after current sources are copied. Retain native extensions and non-Python resources. Add a real temporary package build witness preserving current sources, resource bytes and native sentinel while removing a retired module. No incoming production code is copied. Rebuild current wheel/sdist and compare exact source membership before publication.

Qualification: complete package-policy file28passed1.05s; RuffBlack/diff checks pass. An intentionally stale generated product module is automatically removed by the real wheel build. Wheel4,272,640bytes and sdist3,204,800bytes both pass artifact policy and contain exactly1216current product Python files, byte-identical with zero missing/stale/different members. Current native binaries/resources remain included. Published CI remains required after this correction.

## Older-interpreter integration partition correction

Current07c3d8d199 full job evidence shows eight Python3.10/3.11 integration jobs
pass but take745–953seconds; smoke/unit steps take636–837seconds. Increase each
older-interpreter suite from four to eight deterministic partitions, retaining
complete selection and qualified recipients. Each existing runner receives two
separate jobs through its queue; this does not add physical capacity. Preserve
required checks, fork routing and environment checks. Verify complete partition
coverage, recipient reuse and existing routing/policy tests before publication.

Routing consumer initially55passed1failed because its older-Python witness still
requires four partitions. Reconcile that witness to sixteen matrix entries and
eight qualified recipients, preserving runtime/coverage separation assertions.

Qualification: complete workflow/partition76passed11.46s; corrected complete
routing/hardware56passed2.33s. Ruff, Black and diff whitespace pass. Remote job
wall times remain unqualified until the changed head executes.

## Distributed contract partition timing correction

Before edits, record currentf568 job142837229861 passing but exceeding the600s
wall objective at606s. Test execution492s plus preparation and54s between-step
gaps leaves inadequate margin. Increase command1 benchmark_contract/release_gate
selection from2to4deterministic partitions, retaining complete markers, command0
four partitions, the sole two-rank probe and strict distributed-cpu aggregate.
Use the existing qualified generic CPU pool and trust/fork guards. No tests are
removed, filtered or weakened. Update the explicit matrix witness and run the
complete workflow, partition, routing and hardware policy files before commit.
Do not cancel the currently live run solely to make an observation disappear.

Qualification: complete workflow/partition/routing/hardware132passed13.69s;
RuffBlack/diff checks pass. Wall-time qualification requires changed-head CI.


## Older-interpreter sixteen-partition qualification

Exact c86d job142853863387 succeeds in768s, of which701s are the complete smoke/unit step and36s environment attachment. Three other completed recipients take614–651s. Increase only older-Python complete selections8to16deterministic partitions; each of eight existing qualified slots receives four serial jobs. Preserve full markers, environment absence checks and required aggregate names. Update complete-set/recipient-count witnesses and run partition, tier and routing policies. No new physical capacity or timing success claimed before changed-head CI.

Qualification:119partition/tier/routing/hardware policy tests pass12.60s; RuffBlack/diff pass. Complete32matrix pairs cover both older interpreters and all16partitions on the same8qualified recipients. Remote timing pending.

## PR 1084 merge integration

Merge main 0fe0536a1a2ed9e7ef9c327414861d8b224ed0b7 into the integration
branch. Incoming component validation and physical fuzz helpers follow the
validation distribution. Incoming timing helpers follow the benchmark
distribution. Update their maintained consumers and source relocation ledger.
The shared optional notebook executor belongs to Ecosystem, so SDK execution
and development validation consume the same implementation without a production
dependency on the validation distribution. Preserve the finite public watchdog
and frozen capacity-workload compatibility bindings.

Local qualification includes 312 complete offline, packaging, relocation,
timing, component and operand cases, plus 128 notebook execution, component
checks and physical fuzz cases. The first notebook invocation was blocked by
sandbox socket permissions. The same full selection passes with local kernel
ports available. Architecture and public API gates pass. Focused strict typing
passes for five relocated or shared execution files. Ruff and Black pass on the
touched developer implementation selection. Published full CI remains required.

## Published reference and development command corrections

The first merged-head checks identify eight consumer import-order changes and
one optional NumPy import in the relocated classical comparison helper. Keep
that dependency lazy with an explicit missing-dependency error. Full repository
Ruff and dependency policy pass after correction.

Reference shard 6 already matches every Kaiser coefficient exactly. Its extra
unit-norm check fails by one float64 epsilon on Linux, so retain exact source
coefficient equality and use four float64 epsilons for the independent reduction
residual. Reference shard 10 exposes a fanout example caller using the retired
qubit_symbols spelling; call the actual wire_symbols method. Its command fixture
also exposes a coverage configuration mismatch: collection uses coverage.ini,
whereas annotation discovers pyproject.toml with relative_files enabled. Pass
the same explicit configuration to annotation, retaining strict touched-line
rejection and cleanup. Isolate the fixture coverage data file as well.

All 294 complete reference, classical comparison and development command tests
pass locally, including real subprocess coverage and injected failure cases.
Black passes all 14 changed Python files. Full published CI remains required.

## Exact-head reconciliation checkpoint

PR #1084 is open and no longer a draft. At the last audited head before the
Graphviz notebook-import repair,
`a7384dcb55482b00741f8c1fbeceafd917677170`, all 19 destination files that the
incoming inventory previously marked as absent from main exist under the final
developer distribution paths. Their Git object IDs equal the recorded incoming
blobs: four Benchmarking timing/physical workload modules and fifteen
Validation component, physical-fuzz, example and notebook modules. None of
these files remains under a production `flagquantum/benchmarking` or retired
`flagquantum/testing` implementation path.

The maintained development and Ecosystem documentation now imports these
capabilities from `flagquantum_validation`; repository-wide searches find no
maintained executable example under the retired namespaces. The frozen public
bindings remain unchanged: Runtime owns the watchdog implementations behind
their released serialization locators, and the exact-byte MPS capacity workload
keeps only its approved lazy compatibility access. Exact-head CI is pending and
must pass before this checkpoint is described as published qualification.
