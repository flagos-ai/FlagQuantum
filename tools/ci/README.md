# Ci tools

Owns test selection, coverage, bounded subprocess execution and exact source restoration. Product behavior belongs in the owning FlagQuantum domain; these
tools inspect, validate or package it. Optional SDKs and live hardware remain
explicit prerequisites of the existing individual commands.

Canonical Python imports use `tools.ci`. Invoke scripts directly in
this directory or through their canonical module names. Historical root command
wrappers have been removed; CI, hooks and callers use these implementations.
See the [retirement inventory](../../docs/development/migration/internal-forwarder-retirement.md)
for removed paths and the separately retained #1084 integration inputs.

For a ten-minute change, inspect one command and its existing failure fixtures,
change its owning implementation, then run from the repository root:

```sh
python -m pytest tests/unit/test_ci_source_archive.py -q
python tools/architecture/check_architecture.py
```

The CI ruleset template, locked FlagOS CUDA-reference environment and unverified
domestic-card attestation template live here as JSON data. Their contents do not
authorize remote settings or hardware claims. Keep historical contract identifiers
resolved through the existing source-relocation ledger.

For the data-only acceptance path, run from the repository root:

```sh
python tools/validation/check_domestic_single_card_contract.py
python tools/validation/validate_flagos_reference_evidence.py artifacts/validation/flagos_cuda_reference_a800_20260824.json
```

Both commands validate existing data without measuring hardware or submitting jobs.

The remaining root-tool implementations have moved to their owners. The source bootstrap remains a standalone standard-library program. Pre-checkout downloads and incremental packs include the complete root/tools/ci ancestor chain even when the ci subtree is unchanged versus the pack base.

```sh
python -I tools/ci/ci_source_archive.py --help
```

See the [root-tool Integration declaration](../../docs/development/migration/root-tool-ownership.md). Incoming #1084 semantic changes remain separately unqualified.

Coverage aggregation uses `ci_coverage_artifacts.py` on the host interpreter to
start at most sixteen REST artifact transfers. It publishes only the exact current
run/source shard set after SHA-256 and safe ZIP verification; the original
SQLite integrity, combine and coverage-policy steps remain mandatory. The
locked offline Python wrapper continues to perform coverage computation without
network access. Inspect options without downloading anything:

```sh
python3 -I tools/ci/ci_coverage_artifacts.py --help
```

See the [transport repair declaration](../../docs/development/migration/ci-coverage-artifact-transport.md).

All source-artifact handoffs in CI and the local GPU workflow have bounded,
independent retries before checkout. A successful retry replaces the canonical
input directory; the abandoned partial attempt stays separate. Git SHA/tree/blob
and complete-source verification remain mandatory. Identical step definitions
use standard YAML anchors. See the [source transport declaration](../../docs/development/migration/source-transport-bounds.md).

If the initial Node source-artifact action stalls, the independent retry uses
the same standalone source owner over bounded HTTP/1 REST requests. The helper
is fetched for the exact source commit and Git-blob verified before checkout;
run/head/attempt, artifact SHA-256, safe members and source identity remain
mandatory. Retry output is isolated and published atomically, and the existing
Git/source and coverage-plan checks still run. See the
[source transport recovery declaration](../../docs/development/migration/source-artifact-transport-recovery.md).

Each source-consuming job first allocates its own fresh area under `RUNNER_TEMP`.
The `source-stage` output and `FQ_CI_SOURCE_DIR` identify that area's canonical
input. Retries, abandoned partial data and full-source fallback remain isolated
inside it, so a previous job's retained source directories cannot block or
contaminate a later job. No older directory is removed or overwritten.

Source artifact recovery uses up to eight 4-MiB byte-range reads under the
shared 400-second deadline on self-hosted runners and 220 seconds elsewhere.
It reuses the first safe HTTPS redirect
without API credentials, retries a failed range at most five times, and checks
Content-Range, total length and the original whole-archive SHA256 before safe
extraction and atomic publication. A correct whole response remains accepted
when a server ignores Range. Fixed phase and byte-count messages identify
transport stalls without recording signed URLs or tokens. Physical BW success
requires the new revision's own CI; local transport probes do not qualify it.

A transiently broken range resumes from its first missing byte, retaining
already received prefixes instead of downloading them again. Partial bytes
reported by `IncompleteRead` also advance that offset. Prefixes are not
trusted independently: the original complete SHA256, source identity and
Git checks still gate publication. Resume uses the same eight-connection
ceiling, five retries and shared deadline; progress logs contain offsets only.

A one-byte request resolves the safe redirect before payload transfer. Its
byte is retained; the rest of the first block and every later block enter
the same eight-worker pool. A slow first payload block therefore cannot
consume the deadline before the other blocks begin.

Reference-environment consumers use the exact producer artifact ID, verify its
run, source SHA, attempt and complete SHA-256, then restore the sealed wheelhouse
offline in the job-local Python environment. The large artifact uses resumable
curl transport with HTTPS certificate validation and TLS 1.2 through runner
proxies, with at most two retries under a size-aware shared deadline. The budget
allows one second per 512 KiB plus five minutes for verification and extraction,
capped at 30 minutes. Signed URLs pass through standard input and never appear
in command arguments or logs. The system interpreter owns network transport.
Python 3.12 owns installation and reference execution. Invoke the command as a
module from the verified repository root to inspect its download, restore and
pack operations.

A healthy range retains its connection while reads make progress. The shared
75-second deadline and at-most-10-second socket timeout bound every attempt;
there is no additional 15-second wall clock that interrupts a healthy stream.
Only actual transient transport failures resume the missing suffix, with at
most two retries and the same exact-byte verification.

Self-hosted Linux consumers coalesce identical source archives through a
content-addressed, immutable cache in /dev/shm. A cross-account file lock
permits one network transfer per host. Every consumer independently verifies
archive size and SHA-256 after current run, head and attempt validation. Each
account removes only its own cache archives older than 24 hours. The outer
recovery timeout is 415 seconds inside a seven-minute step.

PR source packs union the observed producer-cache difference with the most
recent eight PR revisions. A short history uses its merge base. Source
completeness checks, verified missing-object repair and full-source fallback
handle recipients with older caches. This prevents every CI repair from
republishing the complete integration difference from main.

Reference-environment archives also use a content-addressed host cache in
/dev/shm/flagquantum-reference-artifacts on self-hosted Linux. The existing
cross-account artifact lock permits one transfer of the exact producer ZIP.
Every consumer validates current-run metadata and streams size/SHA-256 checks
through the same descriptor used for safe extraction. Partial downloads remain
private and only verified read-only files are published atomically. Consumers
retain independent job-local wheel installation and source restoration. Each
account removes only its own archives older than 24 hours.

Use the general Linux x64 CPU pool for portable jobs on trusted sources.
FTQC and Graphviz reference consumers and lightweight final checks share this
pool. GitHub-hosted jobs publish source and run SDK checks that need a stable
external download path. The dependency-bound matrix uses the BW pool, where
cold Python and dependency downloads have been validated.

Reference jobs select a complete preinstalled Python 3.12 toolchain before
creating an isolated environment. Administrators can provision the shared
read-only cache under /opt/flagquantum-runners/tools/python-toolcache. The hosted
source producer publishes the verified artifact ID, byte size, digest and
Git blob for the recovery script. Reference jobs verify the recovery script
and recover source without a separate query for the script or artifact
listing. Reference jobs also reuse a provisioned root-owned Git object
store at /opt/flagquantum-runners/tools/source-git/objects when available. The
incremental pack and the shared baseline must still yield every object in the
exact workflow commit before checkout. Each reference environment includes
its frozen test plan in the same verified bundle. The matcher tests use the
runner's bundled Node.js if it is not already available on PATH.

Runtime partitions formerly pinned to A800 and distributed CPU shards use
flagquantum-core-qualified, the shared pool with validated locked images.
Previously validated runtime recipients retain their individual routes. Heavy
coverage partitions use the same shared pool instead of an A800-specific
matrix flag. The final coverage job also uses the qualified pool because it
attaches the locked coverage image. The wide full-state oracle retains A800
affinity for its larger memory budget. Ordinary coverage retains the BW pool
because MC550 artifact uploads have not yet demonstrated reliable completion. Machine families must
qualify the required profiles before joining cache-dependent pools; changing
labels alone does not provision Python, Docker or locked images.

Reference transport refreshes rejected signed URLs and resumes HTTPS downloads
within size-aware deadlines capped at 30 minutes. Each job installs its own
offline environment before testing. Fork requests retain the GitHub-hosted
fallback and its existing capacity buckets.
