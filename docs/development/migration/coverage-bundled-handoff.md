# Coverage plan and source handoff

Owner: Integration. Commit this declaration separately before implementation in
existing PR #1360; this repair does not create another migration PR.

The original attempt for head 710491542 recorded coverage shard 21 at 603 seconds
(job 141022090941, run 46158710226). It passed the unchanged complete 1,070,000-draw
study. The test step took 515 seconds, while the job separately downloaded its
source and coverage plan and installed the exact checkout offline. Retain that
successful but over-target original observation; do not rerun the same source to
seek a favourable duration.

Remove the redundant artifact download from every coverage recipient. In the
coverage-plan producer, retain its verified initial incremental source.sha and
source.pack before any full-source fallback can replace them. Publish those exact
bytes beside the original plan.json and all 256 unchanged shard text files in the
existing coverage-plan artifact. The producer must reject a mismatched source
identity or empty/missing initial pack. Do not package a full fallback pack as the
incremental bootstrap.

Coverage recipients download that existing exact-source coverage-plan artifact
through the same bounded initial attempt and isolated retry used for source.
Retain digest-mismatch rejection, the same GITHUB_SHA check, complete-tree and Git
object verification, exact bootstrap helper, independent GitHub source repair,
full-source fallback and source checkout. Read the plan from that already
verified transfer; delete the second plan-download step. Keep all other source
consumers on their existing source artifact, without changing their expanded
steps. No YAML merge keys, new executable wrapper, second planner, or duplicate
source authority is needed.

Preserve every original test node, phase, fixture invocation, RNG draw, seed,
width, optimizer/sample budget, clock, result/status, scientific input, coverage
policy and timeout. Preserve the existing 128 Runtime and 256 coverage
partitions, all 83 scientific singletons, runner selectors and actual admitted
CPU/memory/worker/thread resources. No native compiler, runtime implementation,
image pin, dependency, runner service or source repair policy changes.

Exercise the real producer shell scripts with valid and invalid bootstrap
inputs, and exercise retry promotion with the complete bundled files. Verify
actual old-run source/plan bytes survive packaging, existing cold full-source
fallback retains the plan, and the plan parser rejects stale source identities.
Run all original source, transport, coverage-plan and offline-environment policy
consumers plus the static gates. Next-head own CI must independently verify all
original reports, call phases, resources and whole executed job times including
prepare/upload. Green checks and the under-600-second target are separate facts;
report both and retain every over-target observation. No merge, force push,
scientific reduction, Rust, or runner administration.

The same attempt failed coverage aggregation after verifying 208/256 databases
in its 180-second download window. Increase only the bounded artifact I/O worker
count from eight to sixteen. Preserve the 180-second overall deadline, fifteen-
second request timeout, at most two transient retries, exact run/head/attempt/
source/index set, HTTPS credential isolation, byte bounds, CRC/SHA checks and
atomic complete-set publication. CPU/memory admission and scientific workers
remain unchanged. Independently replay the failed run's immutable 256 artifacts
with observed active I/O, original ZIP/database hashes and SQLite integrity.
This is transport diagnosis, not a CI/test rerun or runner/hardware qualification.

## Existing temporary directories on a reused recipient

Own65 CI exposed a recipient with an existing RUNNER_TEMP/coverage-plan directory
(job141032922089). A fixed name must not assume prior job cleanup succeeded.
Use freshly created task-owned temporary roots for the producer bootstrap, the
producer plan and the recipient plan. The plan writer creates a child below its
fresh parent; publish only successful step output paths and keep source fallback
independent from the preserved plan. Do not remove or overwrite old directories,
relax Git/source/plan checks, or change original scientific inputs, selection,
resources, clocks or output identities. Exercise existing misleading fixed-name
directories in the real producer/recipient script regressions.

The core312 partition also exposed an unsynchronized policy consumer that still
looked for the removed second plan download. Synchronize that test with the
bounded initial/retry/promotion graph and successful fresh plan output, keeping
its digest, strict retry, path isolation and two-consumer assertions. Update the
stale eight-transfer tool documentation. These remain the same declared PR1360
handoff repair; preserve all current65 observations before another publication.

## Prefer verified API repair before slow Git negotiation

Own344 dependency-bound jobs succeeded but exceeded600seconds. Original job
141039929360 spent180seconds in Git fetch before the existing API helper
repaired four missing source objects in about12seconds. Prefer that unchanged
verified API helper, check the resulting complete Git object graph, then retain
Git fetch as an independently verified fallback. Keep one120-second API attempt
and one180-second Git attempt, exact requested commit/FETCH_HEAD/full-tree
verification and the complete SDK fallback; do not increase total repair time.
All dependency-bound matrix entries, Torch/development-floor versions, private
clean environments, installs, gates, scientific inputs and resources stay exact.

The existing policy-test node identifier is historical evidence and stays
unchanged. Document its current API-first/Git-fallback meaning, retain all five
original parameter cases and results, and explicitly verify whether each
transport ran. Add rejection of a nominal API success with incomplete objects.
Validate the original immutable warm-cache source with the unchanged API
materializer without invoking container cleanup or runner administration.
Original over-target logs and durations remain retained. This is the same1360
CI/source handoff closure, not an additional migration PR or a favourable rerun.

The same run's Torch2.11 lane had fast source repair but spent about280seconds
transferring the6.3MB SymPy wheel. Reuse the existing validated immutable-wheel
HTTP response seeder, already used by Qiskit wheel preparation. Add one explicit
opt-in input to isolated-python and enable it only for dependency-bounds. Default
false preserves other callers. Seed only when the provisioned HTTP wheel cache
exists, into the job's configured pip cache; preserve index/version-discovery
freshness, URL/hash/freshness checks, normal dependency resolution, all declared
version bounds and private clean environments. Never copy installed packages or
index responses, write to the public source cache, change the selected index,
provision runners, or add another dependency/downloader implementation. Retain
fail-closed behavior for a corrupt cached wheel and no-op behavior without the
optional cache. Exercise the actual action shell with valid, disabled, absent
and corrupt cache inputs and synchronize its exact workflow policy consumer.

## Complete pull-request object coverage across unpublished commits

Own4905 exposed a producer boundary error: its default incremental delta starts
at HEAD^2^, the immediate parent of the published PR head. A multi-commit update
can place a large validated migration before that last commit, while consumers
still cache the preceding published head. The coverage-plan consumer requested189 missing objects through GraphQL;
concurrent repairs exhausted the installation's shared quota. Original coverage-plan/distributed/dependency logs retain that
error and both120-second complete-artifact download failures. No favourable
rerun or successful coverage execution is claimed for this attempt.

Keep the original producer delta, explicit-base validation and non-PR/linear
fallback. For a real PR merge, also pack the exact tree delta against its first
parent, the PR target tree. The pack is the union of both object walks; existing
Git packing deduplicates shared objects. This carries all unpublished PR changes
and main-side additions without requiring deeper history or changing the source
identity. Preserve the forced bootstrap ancestry/helper, complete cold fallback,
all hash/tree/commit checks, deadlines, resources and scientific commands. Do not
add a per-consumer retry or another source/downloader authority.

Retain the historical producer-test name and all five original parameter cases.
The prior PR case must now contain its earlier PR blob rather than deliberately
omit it. Add actual multi-commit merge regressions with an older warm consumer,
with and without a valid but newer producer cache override; require the entire
requested tree without a remote/alternate/API call, and keep an unchanged large
blob out of the incremental transfer. Independently replay the original307
cache plus original4905 source with the candidate pack. Full source verification
and frozen data values remain independent from transport timing qualification.

The same run also exposed a missed reader in the dynamic unified-run API test:
its frozen contract records the historical benchmark artifact name. Resolve that
exact name through the existing relocation ledger before reading; preserve the
contract bytes, all budget/status assertions and every original test identity.
Enumerate the other frozen contract references to this retired root and verify
their actual readers. Run the complete affected API module, source/transport/plan
policy modules and static gates before the next own CI. The locally completed
asset ownership remains part of this same root closure; publish only after all
original4905 workflows are terminal, retaining every failure and missing report.

## Local evidence for the complete-PR repair

Both new real-Git warm-cache regressions fail the original producer on missing
objects, then pass the union producer. All 88 focused source/transport/plan/API
cases pass. All CI policy modules plus both complete frozen-contract reader
modules pass409 cases; eight static checks pass. Original policy node names,
signatures and all five parameter cases remain unchanged. All five historical
artifact values in the two frozen contracts resolve to their exact current
files; contract bytes and numerical/status assertions are unchanged.

An independent replay uses the original4905 incremental packet and original307
complete cache, both checked against their API digests. The old packet leaves
missing objects. The candidate union packet reconstructs all11975 original4905
source files and tree6bc0affd without an API, remote, or consumer object
alternate. It is3,110,159 bytes versus87,838 original incremental bytes and
77,426,311 full-pack bytes; generation takes1.07s locally. This is source/object
transport evidence, not a scientific test rerun or future CI timing result.

Original4905 finishes Main87 success/90 failure/1 skipped; four auxiliary
workflows pass. Across all workflows187 jobs execute:97 pass/90 fail;5 jobs
are skipped. All90 original failure logs are retained:85 have both the shared
GraphQL quota error and complete-source timeout, one has the missed frozen
Dynamic artifact read, and four are downstream gates. The failed coverage-plan
means the256 coverage partitions do not execute. Only53 original CPU reports
are available; missing/resource-only records are not passes. All observations
remain retained before the next publication.

The original full4905 source artifact is subsequently downloaded with its API
digest and cold-verified:11975 files,11122 unique blob hashes, all287 canonical
records and286 original scientific file bytes exact. The initial local ENOSPC
and an additional verifier's directory/file counting error are retained and
corrected without changing repository/scientific source. The current final
source still requires its own complete CI, selection, call/resource and timing
qualification; predecessor307 green results are not transferred.
