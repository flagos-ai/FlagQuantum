# Measured core partition timing correction

Before probe correction: d017 job143340696075 receives344010of391865bytes
from the setuptools mirror index, then the five-second curl deadline expires.
Shell pipefail discards the successful package-name match and selects official
PyPI; that route times out downloading bootstrap wheels. Inspect bounded probe
output for a package link even after transport timeout. Empty or missing package
responses still fall back to official PyPI; pip validates actual downloads.
Extend the existing full environment replay with a partial-index timeout case.
Preserve fresh environments, dependency bounds, cache isolation and time limits.

Complete isolation replay:108passed in61.18seconds, including a partial valid
index ending with curl exit28 and an unavailable index retaining official
fallback. Ruff/Black and git diff --check pass. Remote exact-head qualification
remains required; this local replay does not certify network performance.

## CPU dependency transport

Before implementation: run46824436130 jobs143266407716/143266407735 succeed
but take672/667seconds. The local Torch wheel installs in about9seconds;
subsequent dependency resolution downloads SymPy in287seconds and NetworkX
in56seconds. Attempt complete dependency resolution from the existing shared
wheel cache first on self-hosted runners. Preserve the selected Torch range,
CPU-only validation and ordinary mirror fallback for incomplete caches. Hosted
runner routing stays unchanged. Do not add dependency pins or omit dependencies.
Extend existing shell-action tests to cover dependency-cache hits and misses.
Remote whole-job measurement remains required after publication.

Local shell replay: all 108 runner-isolation cases pass in 65.62 seconds,
including dependency-cache hits/misses, absent caches, both Torch ranges, hosted
routing and domestic-mirror failure/timeout. Ruff, Black and whitespace pass.

Before scheduling synchronization: copy only the two reviewed estimates from
run46824436130 job143266407875: alternative-attribute vocabulary refusal88.44s
and documented keyword-file validation83.09s. Core3.12partition0 succeeded in
631s (pytest423.93s). Preserve all prior hints/provenance, tests and selection.
These scheduling estimates do not certify the next remote job's elapsed time.

Publication selection: all 81 planned-partition and capacity-policy cases pass
in 15.96 seconds after estimate synchronization. No test selection is reduced.

Before implementation: published head 553bdbc90c9e01e832f8eab2a39051fdb1370e63
run 46810405324 contains two successful Python 3.10 core integration jobs that
miss the less-than-600-second whole-job target. Job 143219345495 takes 729
seconds, with pytest taking 592.10 seconds. Its complete selection passes 722
cases and skips 133 unavailable cases. Job 143219345177 takes 604 seconds,
with the test step taking 433 seconds.

The first job reports vocabulary baseline and private-bucket call durations
193.36 and 157.12 seconds, compared with scheduling hints 31.8664 and 8.34.
The second reports new-parameter refusal and Cirq import-isolation call durations
177.79 and 39.96 seconds, compared with hints 8.34 and 31.59. Update exactly
these four hints and append original run/job provenance. Keep the scheduler,
complete selection, assertions, coverage and scientific budgets unchanged.

Also apply incoming 1084 commit 5127bf1d's fixture-local GIT_INDEX_FILE override
to the existing conformance source identity test. Preserve its migrated source
record owner and every source identity assertion. This prevents the temporary
fixture repository from writing an inherited checkout index.

Run existing partition, conformance and capacity-policy tests before publication.
Final acceptance requires completed jobs at the new exact head; estimates and
local tests do not prove the whole-job duration. This correction does not
certify the separate unpublished 1084 architecture integration.

Publication validation: all 80 partition/conformance/capacity-policy cases pass
in 19.43 seconds. Ruff, Black and whitespace checks pass. Only the four timing
weights, two provenance entries and fixture-local index isolation change.

Before correction at aab4cd661: job 143287680062 in run 46830793039 succeeds in 601 seconds. Test step is 460 seconds; prepare-source/setup/offline environment and reporting consume the remainder. Five measured vocabulary scan hints remain understated by roughly 8-230 times, clustering expensive scans in partition 2. Correct only those measured scheduling inputs using actual call durations, preserve the already conservative new-parameter hint, tests and scientific contracts. Do not add shards or claim final timing from estimates.

Validation: all 90 complete partition, planned-selection and runner-capacity policy cases pass in 16.96 seconds. Five measured hints and provenance only; no assertion, selection, worker count or CI matrix change. New remote whole-job timing must qualify the published commit independently.

Before next correction: f1f1872f6 jobs 143296863041/143296863292 take 626/699 seconds. Host-local wheel closure lacks filelock; fallback mirror downloads SymPy 6.3MB in 287 seconds and NetworkX 1.7MB in 75 seconds. Set only dependency-bound isolated environments to official PyPI, retaining exact Torch constraints, verified CPU wheel selection and immutable response seeding. Core partition6 takes642 seconds; update two additional measured scan hints (88.78 and85.95 seconds). No worker/matrix/assertion changes.

Before expectation update: preserve the complete dependency-bound isolation, immutable cache and exact Torch constraint assertions while changing only the mirror expectation to the measured official-index configuration. Initial unchanged test failure is retained in the transport-partition log.

Validation: original combined run197pass/1old-index-expectation failure; corrected complete policy/partition selection90pass. All108 runner-isolation cases passed in the original combined run. Ruff/Black on the updated policy test and whitespace checks pass. New remote official-index transport and whole-job duration remain to be measured.

## Private-index isolation follow-up

Before editing: isolate the temporary Git repositories in the MPS capacity
artifact replay from the runner's inherited GIT_INDEX_FILE. Job 143305670129
failed ownership coverage after the replay inserted binary.dat and workload.txt
into the runner index. Preserve ownership coverage and all artifact assertions;
exercise an inherited sentinel index and require its bytes to remain unchanged.

Validation: complete capacity replay, ownership policy and source artifact suites
pass all 65 cases in 18.80 seconds. Both inherited-index and normal environments
restore exact artifacts twice and reject a mismatched source SHA. The inherited
sentinel index remains byte-identical. Ruff and Black pass for the changed test.
Remote exact-head validation remains pending.

Before GraphQL replay isolation: all temporary Git repositories in the complete
source GraphQL test module must use their own indexes. Remove only inherited
GIT_INDEX_FILE within its monkeypatch fixture, leaving production checkout
index selection intact. Replay with an external sentinel index and require its
bytes unchanged; preserve all source identity and tamper assertions.

Before dependency transport correction: afc5e8b57 jobs143317039616/143317039785
fail before tests: files.pythonhosted.org times out downloading pip and the
official setuptools index exposes no candidates. Use the existing repository
FQ_CI_PYPI_MIRROR override with the Tsinghua default already used by isolated
CPU lanes. Retain package-availability probes and official fallback in the
shared action, exact Torch bounds, fresh environments and immutable wheel
response seeding. Do not add retries or remove dependency checks.

Validation: complete capacity-policy and runner-isolation suites175pass73.56s.
Complete GraphQL suite31pass4.23s under inherited sentinel GIT_INDEX_FILE; its
bytes remain unchanged. Ruff/Black pass. Single-job retry was refused by GitHub
because its parent workflow is still active; no run was cancelled or restarted.
New remote transport success and whole-job timing remain unqualified.

Before override correction: deee job143324873053 records
FQ_SELF_HOSTED_PYPI_INDEX=https://pypi.org/simple despite the new mirror default.
The repository variable overrides the default and pip again times out on
files.pythonhosted.org. Select the explicit Tsinghua mirror only for the
dependency-bound job; keep the shared availability probes, official fallback,
all selected dependencies and fresh-environment assertions.

Validation: complete67capacity-policy cases pass13.95s; Black and whitespace
checks pass. Prior175runner-policy replay still covers unchanged isolation and
fallback behavior. Explicit mirror network execution remains to be measured.
Before content-keyed relocation lookup caching: exact b37c main CI run46855455378
has five successful core integration jobs above600seconds, maximum798seconds.
Job143372180377 reports576.22seconds pytest, including164.75and163.92seconds
in vocabulary mutation cases. source_path reparses the complete relocation JSON
for every contract path lookup. Cache only its immutable payload-derived whole-file
mapping; read the manifest bytes on each query so in-process edits remain visible.
Preserve ambiguous/missing/partial resolution, validation rules and all assertions.
Verify same-process manifest replacement and complete vocabulary/relocation suites
before publishing. This is not final remote timing qualification.

Content-keyed path lookup validation: complete relocation and vocabulary contract
files124passed186.07seconds, zero skips. Same-process manifest replacement,
ambiguity, partial mappings and removal retain their previous resolution rules.
Ruff/Black and receipt links pass. This removes repeated JSON decoding without
weakening a contract or changing shard coverage; actual final remote job durations
still require measurement on the next published commit.

