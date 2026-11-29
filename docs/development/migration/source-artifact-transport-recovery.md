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
