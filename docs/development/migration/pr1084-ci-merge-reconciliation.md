# PR 1084 CI and main reconciliation

The integration branch incorporates main at
`c2437d88c3b2e461ba8042f41d61e8cae1c179dc`. Construction, classical-control,
arithmetic, lookup and Fourier consumers use main's defining module locations.
The integration's exact adjoints, measured cleanup, component traces and resource
models are retained. The THC resource model moves with its SELECT owner.

## Reference failures

- Rotation-word generation squares magnitudes by multiplication, matching the
  source scalar operation at half-integer rounding boundaries. It retains the
  standard-library implementation and dependency-free validation.
- Permutation comparisons expand each source one-qubit matrix through its Cirq
  recipe and account for its connected scalar phases. Per-gate operands, complex
  matrices, final amplitudes and clean workspace remain checked.
- Tensor diagonal, column and rank reductions use their original Quimb 1.15.0
  in a scoped test environment. Qualtran retains Quimb 1.11.2.
- UI comparisons verify every source example root, every graph edge and every
  exported file. Archived diagrams are reused only for matching filenames;
  floating-attribute cache misses use the unchanged source diagram generator.

## Local verification

On 2026-12-03, the merged working tree passed 2,152 compiler and related scenario
tests, 402 CI/relocation/compatibility tests, Ruff, architecture and team-scope
checks, and strict typing of all 2,463 package source files. The reference fixes
also passed 349 tensor-reduction tests, 26 permutation/rotation tests, the full
UI export comparison and the real UI notebook. These are local CPU results.

## CI execution

The reference producer seals a run-bound wheelhouse and verified source inputs.
Parallel consumers verify and restore that exact artifact offline. Packaging
tools and the independently pinned tensor reference are included. Browser tests
run in their own minimal hosted job. Runner throughput, complete CI and GPU
results must be measured on the resulting remote revision before merge.

## Follow-up from the first merged CI run

The merged relocation ledger contained both intermediate and current owners for
density-matrix helpers, integrators and classical conditions. The ledger now
records the current destinations once, and a repository-level regression checks
all recorded owners. The Program scope audit was rerun after its lowering module
changed its classical-control import. Only that module's content hash changed.

The reference producer now resolves the project, reference libraries and locked
packaging tools in one pip invocation. Separate installations had downgraded
typing-extensions after installing newer Pydantic and AnyIO releases, causing
pip check to fail before reference collection. Existing package pins and the
dependency consistency check remain in force.

The follow-up passed 125 relocation/vocabulary tests, 85 CI policy and reference
handoff tests, and both native Program scope audit tests. Architecture, Ruff and
Black checks passed for the change.

## Runner isolation and current main

The branch also incorporates main at
`7c0394d0ba6319015ab8c5a54dbcf3701a54e379`, retaining independent reference
selection and main's module-atomic coverage scheduling. The merged CI planning,
runner routing and artifact policies passed 169 focused tests. The integer-square
replacement probe now imports its defining arithmetic module directly.

Run 47042972582 exposed two pre-test reference failures. Twenty shards reached
Graphviz installation, where systemd's no-new-privileges boundary prevented
sudo. Twelve stopped earlier when source restoration tried to inventory Docker
through an inaccessible socket. The coverage aggregator correctly rejected the
failed reference matrix. Single-GPU and required two-GPU checks passed on that
run's head, `7ade7fb687dd99de50d0ca8b0df74315f91c0940`.

Container cleanup now recognizes Linux accounts with no effective capabilities,
no privilege escalation and no access to the default Docker socket. Such accounts
cannot create the privileged leftover containers this cleanup owns. Explicit
Docker endpoints and contexts retain inventory checks, as do accessible sockets
and privileged accounts. The source/index ownership checks remain active. A
read-only inspection of the affected H800 service confirmed its dedicated account,
empty supplementary groups, no-new-privileges setting and inaccessible socket.
The cleanup change passed 87 source-restoration and transport tests, Ruff, Black
and strict typing of the changed tool. Graphviz runtime preparation is being
handled separately before the next complete reference run.

## Isolated Graphviz coverage producer

The integration branch now keeps real SVG rendering in the independent
`graphviz-render` job rather than installing the external binary in every
reference partition. That job uploads the same source-bound coverage database
as the other producers, and the final `coverage` job requires its success and
combines its database. The aggregation-policy regression and the documented
smoke/unit boundary were updated to include this producer while retaining the
dependency-free baseline and the `540s` execution deadline.

Run `47062733808` at `7d7f4e427d5c2719cdc03d875ecf1e18e2c0f0ef` exposed both
stale expectations in `cpu-core-3-12-tests (1)`. The source recovery retry
completed and the test lane executed 3,848 tests with 3,846 passing and 454
skipped; the two failures were these aggregation and documentation policy
assertions. The failed run remains failed evidence. The corrected tree retains
all source identity, coverage-count, Graphviz-rendering and external-binary
requirements and requires a fresh exact-head CI run.

## Reference consumer transport recovery

Run 47071081094 exposed three separate prerequisites. Reference consumers
timed out while downloading the 732,316,725-byte shared environment, several
runner toolcaches failed Python bootstrap because pip inherited a virtualenv
requirement, and the rendering lane reached a stale notebook drawer import.
The notebook imports were published separately in 7e96ed89c and all four
affected notebook kernels executed successfully in the local regression.

The shared environment now streams through bounded resumable curl transport
with TLS 1.2, certificate verification, safe HTTPS redirects and no API token
forwarded to blob storage. The exact artifact ID, current run/source/attempt,
full SHA-256 and safe archive members gate publication. Download uses a fresh
temporary destination and installation remains offline in the isolated Python
3.12 environment. The bootstrap-only pip override permits setup-python to
initialize an uncached interpreter before that isolation step.

An H800 probe downloaded and SHA-256 verified the complete environment using
curl in 189.23 seconds. Earlier Python range probes succeeded once in 158.06
seconds but failed subsequent TLS handshakes, including a reproduced failure
with curl on the same endpoint. The implemented resumable curl consumer then
completed download, checksum verification, offline installation, dependency
validation and native Qualtran/Kickmix imports in a clean Python 3.12 virtual
environment on H800 in 288.08 seconds. These probes
are transport evidence and do not qualify the PR's complete CI.

Source recovery now uses eight 4-MiB ranges under the existing 220-second
deadline. An A800 probe restored the exact 17,121,247-byte incremental source
artifact and verified its SHA-256 and source identity in 169.6 seconds. Range
resume, credential isolation, concurrency bounds and cold-Git corruption
fixtures exercise the changed block size. Full latest-head CI and GPU remain
required before merging.

## Graphviz notebook import repair

Run 47085177997 at `a7384dcb55482b00741f8c1fbeceafd917677170` isolated the
next independent prerequisite. Five `ftqc-reference` jobs failed before test
selection when the GitHub artifact service returned `ECONNRESET` and the
backup recovery ended with `URLError`; these failures provide no evidence that
their tests ran. The `graphviz-render` job reached the maintained notebook
catalog and exposed a real stale import in `register_sparse_chemistry`: it used
the retired internal
`flagquantum.algorithms.primitives.multiplexers.select_sparse` locator after
the implementation had moved to
`flagquantum.algorithms.chemistry.sparse.select_sparse`.

The executable notebook and the two maintained documentation examples now
import the canonical chemistry module. The notebook remains valid JSON, every
code cell parses as Python, no maintained executable reference remains at the
retired path, and `git diff --check` passes. The rendering job itself completed
in 346 seconds, below the 600-second shard target. This source correction
requires a fresh exact-head CI run; the preceding run remains failed evidence.

## Concurrent source-consumer recovery

Runs 47090215488 and 47093215962 exposed a remaining transport bottleneck.
Source recovery timed out before test execution when many jobs independently
downloaded the same 17-MB artifact. The previous single-consumer probe did not
cover that load.

Self-hosted Linux recovery now shares a content-addressed source archive in
/dev/shm using a cross-account file lock and immutable publication. Run, head,
attempt, size, SHA-256, safe members and Git identity checks remain mandatory.
Every consumer rehashes the bytes. The bounded self-hosted deadline is 400
seconds, with a 415-second outer command and seven-minute step limit. Hosted
consumers retain their 220-second internal deadline.

A BW1100 probe with sixteen concurrent consumers downloaded the 17,143,694-byte
archive once, verified every consumer and completed in 288.59 seconds. Separate
runner accounts fqbw02 and fqbw03 also populated and reused a checksum-verified
fixture. The source and transport regression suite passed 201 tests, including bounded network retries. These
probes qualify the recovery mechanism only. Latest-head full CI, GPU and branch
protection remain the merge condition.

## Bounded recent-history source packs

The 8ae137ebd run advanced more than two hundred jobs through tests, but
coverage-plan recovery still exhausted its deadline on several hosts. Its
incremental source union included the entire PR difference from main and
repeated approximately 17 MB of already published integration objects.
A resumable curl probe also failed the 400-second budget and was not retained.

The producer now unions its observed-cache difference with the most recent
eight PR revisions. Short PR histories use the merge base. Missing older
objects still enter the existing Git completeness check, bounded verified API
repair and complete-source fallback. A real synthetic merge pack measured
327,565 bytes, compared with the earlier approximately 17-MB incremental
archive and 94,814,258-byte full pack. Regression fixtures include a large
PR-only payload already cached by consumers and multiple unpublished changes.

Run 47096593820 also exposed four cold setup-python downloads rejected by
the runner proxy with status 503. These environment failures remain separate
from executed tests. The stale coverage retry timeout assertion was already
published independently in 0396af5b5 and is included in this baseline.

## Reference environment fanout recovery

Run 47103026462 on head 6db13b21d passed 363 jobs while reference consumers
repeatedly exhausted their 540-second transport deadline downloading the same
732,312,094-byte producer archive independently. The verified archive now uses
the existing cross-account artifact lock and an immutable per-host Linux cache.
Each consumer still checks current-run identity, archive length, SHA-256 and
safe ZIP members before independent offline installation. A failed first writer
publishes no archive, and every cache hit is independently verified.

A real H800 probe using artifact 15719530251 completed 32 concurrent consumers
with one network transfer, 261 restored entries per consumer and 504.46 seconds
total. This measures download, verification and extraction, excluding offline
installation and reference tests. The focused source, reference and retry suites
passed 190 tests. Ruff, Black, strict typing of the three changed Python files,
architecture and dependency checks passed. The resulting revision still needs
its own complete CI and GPU checks before merge.

## Concurrent native source-package tests

The Python 3.11 core job in run 47103026462 exposed a race between native sdist
construction and the documentation vocabulary census. Setuptools temporarily
created flagquantum-0.4.0 in the checked-out source tree while another worker
listed its README and attempted to read it after the directory was removed.
Both native sdist consumers now build from separate temporary project copies.
Their actual archive, metadata and source-byte comparisons remain active.
Two concurrent workers passed the real manifest and vocabulary reproducer.
The separate Twine consumer passed using the existing packaging reference path.

## Artifact transport fixture isolation

Coverage shard 127 on 04d4851a0 reused a valid host archive while exercising an
intentionally corrupted mock transport. This prevented the corruption branch
from running. Transport fixtures now clear the inherited runner environment;
cache-specific tests explicitly enable caching and keep their private cache.
Production cache verification and corrupted-byte refusal are unchanged.

## Reference pool qualification

On published head 04d4851a0, first-writer reference transfers still exceeded the
540-second bound on generic BW1100/H800 runners. Some jobs failed before their
first step when the configured proxy returned CONNECT 503. Host caching alone
did not establish a reliable cold-start path on those hosts.

The existing A800 CPU pool is selected for the 32 trusted reference shards.
A800-171 restored artifact 15727090247 in 157.72 seconds for one consumer and
219.60 seconds for 32 concurrent consumers with exactly one network transfer.
Every consumer restored 261 entries. A800-172 restored the same archive into a
fresh Python 3.12.15 virtual environment, installed all wheels offline, completed
pip check and imported Torch 2.13.0+cpu, Galois, Kickmix Simulator and Qualtran.
Download, verification and extraction took 107.75 seconds. The cumulative
restoration and installation time was 229.52 seconds.

The focused local routing and artifact suite passed 165 tests. The capacity
policy test file has 69 pre-existing strict mypy errors on both the parent and
modified revision. No strict-typing pass is claimed for that file. Ruff, Black,
architecture, dependency and team scope checks passed for this change.
Latest-head full CI, GPU checks and protection remain required before merging.

A fixed candidate snapshot subsequently passed all 248 remote Linux acceptance
tests, including the complete fifteen-to-one source file, artifact transports
and the A800 routing policy. Its fresh offline restore took 129.97 seconds
using the verified host cache. An earlier probe changed routing fixtures after
pytest collection and was invalidated; its mixed-snapshot result is not cited
as candidate acceptance.


The first A800 routing revision retained the generic pool's concurrency prefix.
Two additional repository policies correctly rejected that inconsistent prefix.
The reference concurrency group now uses the existing self-hosted prefix with
independent run and shard keys. Both policies and the expanded routing, checkout,
offline and Graphviz suite passed locally (185 tests across the focused runs).
The fixed remote Linux candidate passed 275 tests including the complete CPU
routing policy. Additional MC550 failures in this run stopped during plan
artifact download and fallback API transport, before executing tests.

## Bounded artifact-upload attempts

Run 47143549834 at `73ba0dcb025a6c50f6985126ee4e73b6bf94a6d0` exposed the
remaining failure after successful test execution. Coverage job
`144389780860` passed 1,510 tests with 16 skips in 231.35 seconds. Its upload
attempts took 121.803, 192.911 and 45.281 seconds, then failed on
`CreateArtifact ECONNRESET`, `Upload progress stalled`, and the action timeout.
Coverage job `144389784204` passed its single test in 74.19 seconds; its upload
attempts took 276.131, 83.851 and 0.009 seconds and failed with the same
transport sequence. Neither job provides a test failure.

The vendored uploader's `ACTIONS_ARTIFACT_UPLOAD_TIMEOUT_MS` bounds an
individual chunk transfer rather than the whole action. Its internal retries
can therefore consume several minutes in one outer attempt. The composite
action now invokes the byte-for-byte pinned vendored uploader through
`.github/actions/upload-artifact/with-timeout`. Each attempt has a 100-second
wall-clock deadline, terminates the uploader process tree with a five-second
grace period, and reports exit code 124 when the deadline wins. The existing
three attempts remain: the first two may retry and the third remains required.
Successful uploader output fields are inherited unchanged, and later attempts
continue to replace a partially created artifact.

The focused regression exercises YAML input/output contracts, retry
conditions and real POSIX parent/child process-tree termination. It passed all
10 tests in 0.60 seconds at local source
`e92b85bbd4eca5e0108e50817ed4ba3a62288ac6`; Ruff, Black, `node --check` and
`git diff --check` also passed. This new revision requires its own exact-head CI
and real upload/download acceptance before merge.
