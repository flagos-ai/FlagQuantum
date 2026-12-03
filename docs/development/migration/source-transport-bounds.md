# Bound source transport and replace an offline serial recipient

Owner: Integration. Commit this declaration before the protected implementation.

## Recorded failure

PR #1360 head `d3a07915533f788cda501b42b5e35ea0400ac461`, Main run
`46142914625`, attempt 1: five jobs lost runner communication without usable
server-side step/test records. One remaining source download on
`fq-bw1100-12-cpu-pilot` stayed in the official incremental-artifact action for
more than twenty minutes; another job waited for the offline
`fq-bw1100-14-cpu16-validation` selector. The already failed owned run was
cancelled only after preserving job/annotation/state evidence. All failed,
missing, cancelled and over-target results remain unqualified. No other run or
runner was cancelled or administered.

## Complete source handoff

The actual consumer inventory contains 41 raw source-artifact download steps:
35 in `ci.yml` and six in `local-gpu.yml`, all lacking individual timeouts.
Bound incremental downloads to one minute and full-source downloads to two.
Allow exactly one independent retry, bounded to four minutes, in a clean,
different directory with the same exact artifact name and `digest-mismatch:
error`. The retry must fail the job if unsuccessful. Promote only a successful
retry to the original canonical source directory, preserving the abandoned
first directory separately for the job. Keep all original source SHA/tree/blob,
Git-object closure, cache/repair/full fallback, checkout and cleanup checks.
No test starts from an unverified partial transfer.

Reuse identical step definitions with standard YAML anchors and aliases,
supported by GitHub Actions, rather than duplicating the same definitions in
every job. Do not use merge keys. Expansion must preserve the exact per-job
conditions, artifact selector, destination and non-transport steps. See
[GitHub's workflow reuse reference](https://docs.github.com/en/actions/reference/workflows-and-actions/reusing-workflow-configurations).

Keep the source-bootstrap and distribution-verifier bodies byte-exact. Add no
new HTTP client, generic manager, remote self-repository action, package,
registry, old executable path or dependency. The earlier coverage REST transport
and its original-artifact proof remain scoped to their actual published input.

## Same-admission serial recipient

Change only the existing `_SERIAL_BW_RUNNERS` recipient for the complete
`test_invalid_singles_angles_fail_before_execution` workload from
`fq-bw1100-14-cpu16-validation` to `fq-bw1100-2-cpu16-validation`. The new recipient
is an existing qualified peer and is not pinned by another Runtime or serial
coverage workload. Keep four effective CPUs, 24 GiB, one worker/four numerical
threads and every original node, call, budget, seed, width and precision.
Do not rewrite historical qualification records or change a runner/service/label.
The independently committed Runtime35 same-admission replacement remains in
place, with its original 143-node hash unchanged.

## Acceptance

### PR1349 source recovery deadline correction

Run `46361582817`, head `cac0198def93b76702a4f31812889a95cabbbc76`,
has repeated source recovery failures before any scientific test starts.
Job `141659648958` recovers almost all 3,224,035 archive bytes, but its
75-second internal deadline expires while resuming the last missing range.
The existing outer shell limit is 110 seconds and the workflow step is two
minutes. Increase only the internal transport budget to 95 seconds, retaining
the outer bounds, ten-second socket bounds, three attempts, four concurrent
ranges, exact artifact identity, digest and verified source closure. This
uses the existing recovery window without changing any test or runner.
Run the existing source archive, transport and download policy regressions;
then require fresh exact-head CI. Retain the original failures as failures.

### PR1084 current-head recovery deadline correction

Run47061264294job144097425733athead
`d5b9ad841452787b0ce2a9a3edf923dfdf5a18aa`again hits the one-minute Node
artifact limit. The verified HTTP/1 retry recovers every range of the
18,642,798-byte incremental artifact except the final 161,308 observed bytes,
then the 110-second outer deadline terminates the helper before any test runs.
The CI workflow already uses a 235-second helper deadline inside a four-minute
step; use the same bound for Local GPU incremental and full-source recovery.
The helper's 220-second internal transport budget remains below the outer
deadline. No source identity, range concurrency, digest, closure, fallback,
checkout, cleanliness, runner or scientific-test assertion changes. Verify both
workflow anchors and rerun source archive, transport and capacity regressions
before publishing a new exact head. The failed run remains failed evidence.

Compare parsed/expanded YAML while normalizing only declared source transport
steps and Runtime35's recipient. Compare the complete planner AST while
normalizing only the one serial recipient string. Existing routing/source/
offline-policy cases must retain their assertions' meaning. Exercise real Bash
promotion with both source kinds, present/absent partial data and collision
refusal; validate same selector/digest, independent retry paths, bounded statuses
and no partial-success path. Run source quality and the existing static gates.
The next source must independently execute all original Runtime/coverage nodes,
scientific calls, resource checks, installed-source and complete CI gates with
all executed jobs below 600 seconds before qualification. Prior local default,
cold source and immutable-original-artifact proofs are not relabelled as that
new head's acceptance. No merge, force push, workload cut or Rust is included.

## Persistent runner Git index isolation

Follow-up before implementation: run46751914610 restores the exact source but
offline containers omit GIT_INDEX_FILE and read stale shared tracked paths.
Forward the already-mounted private index into offline-cpu containers; retain
all isolation, dependency, network and source assertions. Validate the actual
Docker invocation using the offline environment fixture.

PR 1374 head a671b84025d2aa26cce9c8d48ffc91de174504da has three failed coverage
shards on runner fq-mc550-121-cpu07. Each failed before tests at source restore;
the log reports that the shared repository .git/index.lock already exists.
Give each source-restoring job in CI and Local GPU a private FQ_CI_INDEX_FILE
under its already unique RUNNER_TEMP source area. Keep it unset for index-pack;
apply it to read-tree, checkout and clean, verify HEAD through that index, then
export it for the remainder of the job. Keep exact commit, tree, source-pack
verification and cleanup unchanged. Extend the
source-restore fixture to execute against a private index and prove the shared
repository .git/index is not used. Validate every affected YAML job and the
existing restore tests before updating the existing PR. Do not delete a lock or
change runner concurrency based on this evidence.

Local acceptance: source-artifact and transport-bound regressions pass all 62
cases in 15.75 seconds; shared-runner checkout and routing regressions pass all
32 cases in 1.75 seconds. All 22 expanded restore steps require the private
index. The executable fixtures preserve a pre-existing shared index lock across
two exact-source restores, sparse-checkout recovery, full source-byte checks
and wrong-commit refusal. Ruff and diff checks pass. Current-head CI remains
required; these local results do not certify the 600-second execution target.

## Docker inventory failure before source restore

Before implementation: run46869289051 jobs143420443508 and143420446370 fail
before tests because Docker inventory exits1. Captured stderr is absent from
the traceback, so daemon availability is not yet diagnosed. Retry the read-only
inventory once within its existing20second per-call bound, emit bounded stderr,
and refuse checkout if inventory still fails. Keep ownership filters, container
removal confirmation and all source/scientific checks unchanged. Exercise
transient nonzero/timeout recovery and persistent failure without destructive
commands, then run the complete source-archive regressions. No CI acceptance
or daemon root-cause claim follows from local recovery tests.

Local acceptance: all88 source-archive and source-artifact cases pass21.44seconds,
including transient and persistent inventory failures and existing ownership/
removal checks. Ruff, Black and diff checks pass. Current-head CI is still required.

## Provisioned locked-container pool

Before incominga6d1c4c3 routing integration: use its explicit A800 pool label
for distributed-cpu-shard, coverage-plan and coverage aggregation. These locked
container jobs currently accept any generic CPU runner, including unprovisioned
hosts where Docker inventory failed. Preserve workload, container image, all
source checks, shard counts and existing per-shard runner routing. Validate
complete capacity and source-artifact policies before publication.

Validation incomplete:103cases pass and one pack fixture restores an empty
file. Next pytest startup cannot create a temporary file. Focused replay after
task cache cleanup1passes1fails at index-pack128, leaving a partial1953280byte
pack. Disk reports116MiB but writes remain unreliable. Only task-owned compiled
cache and disposable fixture directories removed; code and failure records
retained. Routing edits remain uncommitted/unpublished pending valid replay.

After available space recovers to232MiB, a fresh task-owned temporary directory
supports complete104capacity/source-artifact cases25.03seconds, zero skips.
Earlier failed runs remain recorded. Ruff/Black/diff pass. Publish the reviewed
pool routing; actual current-head CI and duration qualification remain required.
