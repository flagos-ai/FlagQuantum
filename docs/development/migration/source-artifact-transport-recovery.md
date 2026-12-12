# Recover stalled source-artifact transfers without changing execution

Owner: Integration. Commit this declaration before the protected implementation.

## Observed failure and scope

PR #1360 head `cbf1d3a8cbfa6b9c5c76e8bff5095f4437252422`, first Main CI
`46213895746`: Runtime jobs `141195728158` and `141195728528`, on the admitted
BW1100 host-14/host-16 cpu12 recipients, failed before executing tests. Both
Node artifact transfers stalled on the same 2,787,542-byte incremental archive:
the initial one-minute step and independent two-minute retry both expired.
Keep their raw logs, metadata, original workflow and complete source artifacts.
This is a transport observation, not a numerical failure or a reason to change
recipients, resources, test inventories, scientific workloads or thresholds.

The existing bounds declaration requires identical Node actions for both
attempts and a byte-exact source-bootstrap body. This declaration supersedes
only those two implementation restrictions: retain the initial official action,
but use the existing standalone source owner for an independent standard-library
HTTP/1 retry. Source restoration remains the responsibility of
`tools/ci/ci_source_archive.py`; do not create another source owner or forwarding
entry point. Coverage aggregation keeps its existing distinct owner and behavior.

Implementation paths are `.github/workflows/ci.yml`,
`.github/workflows/local-gpu.yml`, `tools/ci/ci_source_archive.py`,
`tools/ci/README.md`, `tests/unit/test_ci_source_artifact_download.py`,
`tests/unit/test_ci_source_transport_bounds.py`, and
`tests/unit/test_artifact_download_retries.py`. This declaration is the eighth
path. The ownership check must pass for team `integration` before editing.

## Retry and identity requirements

Keep every initial source download, original selector, source-cache repair,
full-pack fallback, source verification, checkout, cleanup and downstream
scientific command. Replace only the retry transport and explicitly grant the
source-consuming jobs the read-only Actions permission required by the REST
artifact endpoint; preserve their existing Contents/Packages permissions.
No runner, service, registration, label, quota, scientific lease or parallelism
setting changes. No external dependency or product/public API changes.

Before checkout, obtain the standalone helper for the exact `GITHUB_SHA` through
the existing GitHub GraphQL blob interface. Check complete text, byte size and
its Git blob hash before execution. Bound this bootstrap and retry together to
110 seconds inside the existing two-minute step, with a bounded termination
grace. The helper has a 75-second total network deadline, bounded socket reads,
and at most two retries of transient HTTP/connection failures. Do not retry
identity, digest, authorization, archive-shape or filesystem refusals.

Select exactly one artifact by its exact original name in this run. Validate
run ID, attempt, head SHA, expiration, size and SHA-256 metadata. Require safe
HTTPS redirects and strip credentials on an origin change; never print tokens
or signed URLs. Hash the downloaded ZIP before reading it. Refuse duplicate,
encrypted, oversized, nested/traversal, special-file or malformed entries;
require the exact current source SHA and a nonempty Git pack. Coverage-plan
bundles additionally retain their original plan/shard files, which continue
through the existing source-bound plan checks. Never substitute a new plan,
empty shard set, partial archive, checkout or current-directory implementation.

Restore into a fresh directory and publish it atomically only after all checks
pass. Preserve the existing retry promotion and abandoned-first-directory
semantics. Existing output paths fail closed. Every Git commit/tree/blob and
complete-source check remains mandatory after transport.

GitHub documents the REST download endpoint and read-only Actions permission in
[the artifact API](https://docs.github.com/en/rest/actions/artifacts).
[Token permissions](https://docs.github.com/en/actions/tutorials/authenticate-with-github_token)
remain scoped to the source-consuming jobs and read-only operations.

## Required acceptance

Exercise a real Git pack through the transport and original independent Git
restoration; verify exact source and contents without cached Git objects. Cover
transient retry, persistent timeout, total deadline, invalid run/head/attempt,
wrong digest, wrong source, malformed/unsafe ZIP, partial transfer and existing
output refusal. Exercise both ordinary source and coverage-plan bundles.
Execute the actual pre-checkout helper-loader code and both promotion scripts,
including partial-first data and collision refusal; verify helper tampering is
rejected before execution. Update only obsolete transport-specific assertions
in the existing tests, preserving their identity, isolation, integrity, bounds,
failure gating and downstream verification requirements.

Compare expanded old/new workflows: after removing only the declared retry
steps and read-only Actions permission, all jobs, matrices, conditions, original
commands, environment, resources, precision, budgets, grids, draws and seeds
must be identical. Run the relevant existing source, transport, coverage,
permissions, routing and required-check tests, formatting, typing and
architecture checks. Revalidate the full original default selection by the
repository policy; keep every original outcome and skip reason. Qualify actual
new-head CI and its source/report/scientific/resource evidence, with every
executed job below 600 seconds including setup/upload/cleanup and excluding
queue. Retain every preceding failed, cancelled and over-target observation.

Apply the same complete repair to existing cumulative #1360 and dependent
#1361, preserving their source/migration differences and real dependency
history; do not create another PR. Merge only after the current required checks
pass under the user's explicit ordered-merge authorization. No force push,
protection bypass, scientific input/oracle relaxation, empty acceptance or Rust
execution is authorized by this repair.

## Additional observed fault: isolate source state per job

The complete first-run audit retains 25 failed jobs: 22 timed out in Node
source/plan transport; coverage jobs `141196885616` and `141196888432` successfully
retried but failed in the existing promotion because a previous
`ci-source-incremental-abandoned` directory remained on reused
`fq-bw1100-16-cpu11`; `141202639091` is the correct aggregate refusal of failed
Runtime dependencies. These failures occurred before numerical tests. Do not
publish the HTTP-only repair as covering these observed directory collisions.
Its 22,053-pass/864-original-skip complete default, 398 focused regressions,
30-case root loader, seven refusal probes and actual 6.98-second recovery are
retained as evidence for that exact intermediate source, not the amended head.

Before each source-consuming job's first handoff, allocate one fresh directory
with `mktemp -d` under `RUNNER_TEMP`. Expose the job's canonical source child
through a step output and `FQ_CI_SOURCE_DIR` via `GITHUB_ENV`. Rebind only the
source/plan transport and restoration temporary locators to that fresh child;
keep the original source-cache, repair, full fallback, Git verification, plan
staging, checkout, resource admission, scientific commands and evidence checks.
Reuse a standard YAML stage anchor once per consuming job. No merge keys or new
workflow/job/runner/parallelism entry points are needed. `RUNNER_TEMP` itself
must not be changed. Unrelated temporary files remain in their existing owners.

Keep the current retry and abandoned directory names inside this fresh job
area, and preserve every existing refusal for collisions inside that area. Do
not overwrite, delete or consume an earlier job's first/retry/abandoned data.
The standalone helper still refuses existing output. New executable Bash tests
must start with retained stale canonical, retry and abandoned directories and
prove two job allocations differ, the old bytes remain intact and a successful
retry is promoted only inside its own fresh area. Existing malicious-path,
partial-transfer and collision-refusal tests remain required. Workflow
comparison may normalize only the declared staging step, source temporary
locators, retry transport and explicit read-only source-job permission maps.
All non-transport commands, jobs, matrices, resources, thresholds, seeds,
budgets and tests stay identical.

Preserve all explicitly declared job permissions. Source consumers which
previously inherited unspecified repository defaults must explicitly request
only Contents/Packages reads needed by their existing operations and Actions
read for the new REST endpoint; the GPU workflow's inherited Contents read
remains read-only. No write permission is introduced. An unspecified default
must not be represented as an observed read-only grant in evidence: the failed
summary job log shows the repository can grant writes by default. That summary
job does not consume source and its permissions are outside this change.

The additional directory isolation adds only
`tests/unit/test_ci_source_artifact.py` to the original eight paths. Its existing
real source-restoration scenarios must use the actual new stage allocator and
its output, preserving all original Git bytes, exact-tree checks and refusal
assertions while proving old shared source directories are untouched. No
product capability, public contract, Native owner or developer distribution
changes. Commit this Integration amendment before implementing it. Then rerun
the affected existing/new tests, source/workflow equivalence, type/architecture
and complete default checks; prepare both exact existing-PR variants with their
Native paths and base triggers preserved. Retain the original 25 failures and
every later failure or over-target observation. Publish neither variant until
the complete two-fault transport repair is validated; only new-head all-green
CI permits the user-authorized cumulative merge.

## Existing manual-pool reader after source staging

The complete default at `915f2af43` preserved 22,054 passes and 864 original
skips but found one positional reader in `test_mc550_runner_pool.py`: it
assumed `steps[0]` was a download. The fresh allocator correctly precedes that
download. Add only `tests/unit/test_mc550_runner_pool.py` to the declared nine
paths and select the existing `source-incremental-download` step by ID before
asserting the same digest requirement. Keep all four hosts, sixteen exact
slots, opt-in condition/default, selector, source revision and event assertions
unchanged. No provisioning code, registration, label, quota, resource or
workflow change belongs to this reader correction. Preserve the first full
failure and rerun the reader plus complete acceptance; it is not a reason to
remove staging or relax the digest/physical-slot checks.

## BW range recovery after the first complete repair

The first parent repair `ba427712c`, run `46221967221`, preserves repeated
BW-only failures in the new recovery step: the initial action reaches its
60-second limit, then the HTTP/1 helper reaches the shared 75-second limit.
The existing logs do not identify which helper request consumed that limit;
local successful downloads do not qualify the physical BW route. Preserve all
original job logs, the full failure inventory and earlier timing observations.

Integration authorizes an amendment limited to this declaration, the existing
`tools/ci/ci_source_archive.py` owner, its README and
`tests/unit/test_ci_source_artifact_download.py`. Add fixed, credential-free
phase/progress messages and bounded ZIP byte-range recovery within the same
75-second deadline and original 110-second outer/2-minute step limits.
The current failed run's exact artifact was probed with first/last 64-KiB
ranges: both returned 206 with exact Content-Range and byte counts.
This local capability probe is not a BW performance qualification.

Use at most four in-flight ranges, reuse the first verified HTTPS redirect
without forwarding API credentials, and retry a failed range at most twice.
Verify range offsets, total size and bounded bodies, then the original whole
artifact SHA256 and all existing run/head/attempt/source/ZIP/Git checks before
atomic publication. Missing, overlapping, reordered, truncated or mixed bytes
must never be published. Preserve a correct whole response when a server
ignores Range. Keep the existing workflow order, admission, runner selectors,
scientific inputs and refusal checks. No new dependency, module, job, PR,
budget increase or same-source CI rerun belongs to this amendment. Validate
partial-body failure, exact resume/range assembly, concurrency/deadline caps,
credential stripping and malformed responses, then use the existing two PRs.

Protocol reference: [Azure Blob byte-range responses](https://learn.microsoft.com/en-us/rest/api/storageservices/specifying-the-range-header-for-blob-service-operations).

## Resume a partially received range at its first missing byte

The first physical BW range attempt is retained at parent `80367c9c9`,
run `46224610141`, job `141226861795` on `fq-bw1100-15-cpu08`. Metadata
selection and the first 256-KiB range succeeded. Most remaining ranges
completed, but a range received 261,005 of 262,144 bytes before timing out.
The helper discarded those bytes and retried that whole range; the final
retry exhausted the original shared deadline. This is direct physical
evidence that whole-range retry loses useful progress. The new logs must
remain intact; the prior local 11.45-second probe did not qualify BW.

Integration authorizes the same four-file owner boundary for byte-offset
resume. Keep collected prefixes across transient failures, request exactly
the missing suffix, check its Content-Range/length, and reuse the safe
redirect with cross-origin credentials removed. Prefixes remain untrusted
until the unchanged whole-artifact SHA256 and source/ZIP/Git checks pass;
atomic publication remains last. Keep at most four in-flight ranges, two
retries per range and all original shared/outer/step deadlines. Preserve
a successful whole response and every existing refusal.

Adjust the partial-read fixture to demand the exact resumed offset and
add the physical 261,005-byte-tail scenario. Keep all old scientific
inputs, resource admission, selectors, workflow steps and test node IDs.
This is a repair in the same PRs, not a new migration or CI rerun.

## Resolve the redirect without serializing the first payload range

Parent `62222de85` first-run jobs `141236773948` and `141236776262` preserve
the physical result of exact resume: missing suffixes completed correctly,
but the first 256-KiB range consumed up to 44 seconds before any other
payload range started. Later ranges then reached the unchanged shared
75-second deadline. These logs remain the observation; no successful whole
job or BW qualification is inferred from successful suffix reads alone.

Integration authorizes the same four-file scope to resolve the safe HTTPS
redirect with a single-byte request, then schedule every remaining payload
range through the existing four-worker pool. Keep byte zero and request the
rest of its block together with subsequent blocks. Preserve exact-offset
resume, whole-response compatibility, two retries and every original
shared/outer/step budget, identity/digest/ZIP/Git check and scientific input.
No matrix, runner, selector, resource or workflow change belongs here.

Add an executable slow-first-payload scenario that requires another payload
range to start concurrently, confirms the one-byte bootstrap and credential
stripping, and checks the exact assembled original bytes. Adjust only the
synthetic range-fixture partitioning for the additional bootstrap request;
keep the four-in-flight assertion and all original test node IDs.

### Parallel pre-merge verification

After focused regressions, parent-variant checks and all quality gates pass,
the complete committed-source local default and the existing PR's own first
CI may run concurrently. Bind both to their exact committed bytes and retain
the local running/terminal state explicitly; publishing a draft update does
not claim that its still-running default has passed. Keep the checkout
frozen throughout that invocation. Merge still requires both complete
acceptance results, every original selection/input/resource/skip observation,
source/science/phase verification and every executed CI job below 600 seconds.
A failure on either side requires a genuine source repair in the same PR,
not a favorable same-source rerun. This changes verification scheduling only;
no test, budget, disk guard, resource or merge requirement is removed.

### Preserve a healthy connection while it makes bounded progress

Integration amendment after first CI for parent d47262a85: source recovery
still fails on physical BW coverage jobs 141243656276 and 141243658986.
The failing object is the original 3,492,104-byte coverage-plan source handoff,
not the smaller incremental source ZIP. Their original logs prove one-byte discovery, concurrent payload starts and
exact suffix resume all work. They also show healthy partial streams being
interrupted by the helper's artificial 15-second per-attempt wall clock,
forcing additional TLS requests while the original 75-second shared budget
continues to expire. This is transport behavior, not a scientific workload.

Remove only that premature per-attempt wall clock. Keep the original
75-second shared recovery deadline, every socket/open/read timeout at most
10 seconds, four workers, 256-KiB ranges, at most two retries, original outer
110-second and two-minute step budgets, all metadata/range/length/digest/
source/Git validations and exact-offset resume. No scientific clock, test
selection, resource profile, admission or workflow budget changes. Check the
shared deadline before each read and after the final bytes; a healthy read
must not reopen solely because it has made progress for over 15 seconds.

Add a virtual-clock response that makes steady sub-10-second read progress
for over 15 seconds and proves one connection returns the exact bytes before
the shared deadline. The original partial-range/shared-deadline fixture keeps
its original bytes, eight-second clock increments, 20-second shared limit,
TimeoutError assertion and two observed opens; make its first connection
actually time out after partial progress instead of relying on the removed
15-second implementation detail. All original test IDs, scientific fixtures,
failure observations and actual whole-job under-600-second criteria remain.
Keep the current 780766 full invocation frozen and retain its terminal result
before applying or committing this amendment and its separate implementation.
