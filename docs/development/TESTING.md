# FlagQuantum Testing Manual

The single `ftqc-reference-plan` job prepares the reference environment and
collects the 32 exact test partitions. It builds the full wheelhouse once and
selects the Graphviz closure offline from those wheels. It puts identical
wheels of at least 1 MiB into one deterministic ZIP shared by both profiles.
Each profile retains its own smaller wheels, profile-specific dependencies,
frozen sources and complete file inventory. Its manifest binds the shared ZIP
size and SHA-256 to the current source SHA, workflow run and attempt.

Consumers check both artifact IDs against the current GitHub run. On a cold
host they verify the transport digest before extracting the shared ZIP.
Self-hosted Linux jobs on the same machine reuse that ZIP by content digest
across profiles and runs. Each reader checks the size and digest before
extraction, then checks the complete profile inventory before installing
with `--no-index --no-deps` in a fresh environment. A changed shared wheel
invalidates the shared ZIP. Missing or corrupt inputs fail before installation.
Project editables always come from the consumer checkout.

Generated Python entry points in the source-tool targets are rebound to the
consumer interpreter. Frozen reference sources remain byte-identical. The six
browser drawing files run in `browser-tests`, with coverage included in the
final coverage gate. Source preparation and wheel resolution happen once per
run. The new runner path needs measured durations before any wall-clock
improvement can be claimed.

This is the human-facing testing entry point for FlagQuantum. It explains which
tests to run for daily development, local runtime work, distributed CPU
semantics, real accelerator work, multi-node work, and benchmark release
validation.

The core rule is simple: run the smallest meaningful tier first, then expand by
blast radius. CPU distributed tests prove semantics and fail-closed behavior
only. They do not prove real multi-card capacity expansion and must never be
used as scalability release evidence.

Do not treat an empty marker selection as verification.

## Correctness Certification And No-Progress Policy

`docs/correctness_certification.json` is generated from the operator/lowering
registry. Every supported operator/backend pair must have a versioned generated
case. Distributed implementation changes must run the healthy required local
GPU lane; CPU simulation cannot replace it. One GPU covers local parity, two
GPUs cover mandatory sharded semantics, and scheduled 4–8 GPU jobs cover rank
count, topology, partition and collective behavior. Release certification owns
release-wide
certification; this foundation is not release evidence.

Long-running jobs must report phase, last operation, completed work, memory,
collective state and rank. A no-progress watchdog classifies stalled input,
collective/participant stalls, rank desynchronization, memory growth, and ranks
holding memory without useful work. It must preserve diagnostics, terminate the
stale job, and verify process-group/child cleanup. Explicit compile and
checkpoint budgets prevent false positives during bounded legitimate work.

Those budgets are the claim, and the harness that runs a fault script under
`torchrun` has a deadline of its own. That deadline must outlast the budget it
wraps: below it, the harness reports `subprocess.TimeoutExpired`, which names
neither the operation that stalled nor the launcher that failed to act, and on a
shared runner that is what a busy host produces. `--mode timeout` is the only
mode that asks for a short budget; every other mode must not inherit one.
`tests/unit/test_runtime_harness_deadlines.py` pins the ordering, and
`tests/distributed/statevector_training_runtime.py` lists each mode's budget.

A deadline cannot be made tight enough to assert anything on a shared machine,
so it is not asked to. Two ranks starting, importing torch, and building a
process group measured about 8s idle and about 38s with the host oversubscribed
five to one; the allowance is sized from that measurement, and a hang, being
unbounded, is still caught.

Release-grade scalability evidence requires a promoted benchmark payload that
passes `flagquantum.runtime.audit.release_policy.require_distributed_scalability(...)`
and the benchmark audit commands
for `artifacts/benchmarks/scalability/`.

## Quick Start

| Situation | Command | What It Proves | What It Does Not Prove |
| --- | --- | --- | --- |
| Daily development or any issue baseline | `python tools/ci/ci_tier.py pr-default` | Fast smoke/unit health for imports, minimal circuits, autograd, pure planner/audit helpers. | Runtime integration, distributed behavior, performance, or release readiness. |
| Local API/runtime/planner/compiler changes | `python tools/ci/ci_tier.py pr-runtime` | Seeded `integration` coverage for local runtime/API behavior without reference-only or Graphviz environments. | FTQC reference comparisons, Graphviz rendering, multi-process transport, GPU execution, or scalability claims. |
| Distributed planner/audit/benchmark contract changes | `python tools/ci/ci_tier.py pr-distributed` | CPU distributed semantics, fail-closed gates, benchmark JSON contracts, release-gate validation. | Real multi-GPU or multi-node capacity expansion. |
| Real multi-GPU or accelerator testing | `python tools/ci/ci_tier.py gpu-scheduled` | Accelerator-backed tests selected by `distributed_accel and gpu`, plus the device-bound Triton kernels selected by `triton and gpu`. | Multi-node transport or release scalability by itself. |
| Multi-node transport testing | `python tools/ci/ci_tier.py multinode-scheduled` | Three workloads (statevector, MPS, tensor network), each partitioned across two nodes on one revision, driven by `tools/validation/multinode_launch_plan.py`. | Release claims unless produced payloads also pass release validation. |
| Release candidate or promoted benchmark claim | `python tools/ci/ci_tier.py release` | Full non-performance-benchmark pytest plus benchmark root audit and scalability release scan. | Claims outside the audited payload. |

The scheduled hardware workflow also runs the single-device density-matrix
device/gradient and eager MPS TF32 precision regressions explicitly before the
GPU tier. These tests need an accelerator but do not require distributed
execution or Triton. They run on the existing scheduled/manual GPU runner, not
on pull-request CPU runners.

Equivalent direct marker commands are available when a focused local run is
clearer:

## Approving a fork revision for self-hosted CPU CI

Fork PRs use GitHub-hosted runners by default for the CPU jobs that have two
runner routes. Administrators can opt an audited revision into the existing
self-hosted CPU pools with a lightweight tag in the target repository. The
fork job reads that Git ref with its read-only token.

1. Review the PR source at its current head SHA, including workflow, build and
   test entry points. In the target repository, create a lightweight tag
   `ci-approved-fork/<PR number>/<fork owner>/<fork repository>/<full head SHA>`
   pointing to that exact head commit.
2. Start or approve a new `pull_request` run for that revision. The source
   preparation job logs the selected route. Affected CPU shards and other
   dual-route CPU jobs use that decision. Fork entry jobs, hosted-only
   acceptance checks, and the GPU workflow keep their own routing.
3. Delete the approval tag after validation. A new fork commit needs a new
   review and a matching tag.

All normal checks and the `CI complete` requirement still apply.

## Triton CPU-lane setup

The `triton-optional` job runs CPU-side kernel validation; device tests remain
in the GPU lanes. Trusted runs require the registered `flagquantum-mc550-cpu`
label as well as `flagquantum-cpu`: the generic label also exists on legacy
hosts without the same wheel directories and network path. It keeps reusable wheel files in
`$HOME/.cache/fq-triton-wheels/py312` on self-hosted runners. Hosted runners
restore the private wheel directory through `actions/cache`. Neither path
reuses an installed virtual environment.

Wheel preparation reads the `cuda` extra from `pyproject.toml` and first resolves
its complete dependency closure offline, against the private directory and the
CPU pool's configured public wheel cache (`FQ_CPU_WHEEL_CACHE`). It reuses a
compatible cached version; changing the requested range or clearing that cache
can require a fresh resolution. An incomplete cache requires online resolution.
A mirror download gets 180 seconds before one official-PyPI fallback
with 300 seconds; an already selected official index is not retried as its own
fallback. The job retains dependency checks and the original Triton test list.
Both failed sources fail the job rather than bypassing kernel validation.

In PR #949, a 285.7 MB Triton wheel took about 22 minutes to download from the
domestic mirror, while the tests took 4.19 seconds. A subsequent cache-hit job
completed in 2 minutes 25 seconds. Those are setup observations, not GPU kernel
performance measurements or a guaranteed total time for the full CI workflow.

### Offline CUDA tests

Set `FQ_TRITON_AOT_DIRECTORY` to the directory containing the matching
CUDA binaries and manifests for the test GPU. The offline matrix and
tile tests in `tests/unit/test_statevector_triton_dense.py` and the cold
start checks in `tests/unit/test_triton_cold_aot.py` use these files to
verify execution without JIT compilation. Run both files with
`python -m pytest -m "triton and gpu" -rs` followed by their paths.
Use `-rs` to check which cases skipped for missing artifacts or hardware.

## Planned Marker Commands

```bash
python -m pytest -m "smoke or unit" -q
python -m pytest -m "integration and not ftqc_reference and not slow and not graphviz_render" -q
python -m pytest -m "ftqc_reference and not graphviz_render" -q
python -m pytest -m "distributed_cpu" -q
python -m pytest -m "distributed_cpu or release_gate or benchmark_contract" -q
python -m pytest -m "benchmark_contract or release_gate" -q
python -m pytest -m "distributed_accel and gpu" -q
python -m pytest -m "triton and gpu" -q
python -m pytest -m "distributed_multinode" -q
torchrun --standalone --nproc-per-node=2 -m pytest -m "distributed_launch" -q
python -m pytest --markers
```

benchmark generation remains an explicit command and is never implied by a
marker-only test tier.

Focused file-list commands remain useful for review-sized checks and bisects:

```bash
python -m pytest tests/test_native_circuit.py tests/test_backends.py -q
python -m pytest tests/test_distributed_statevector.py tests/test_jax_distributed_plan.py tests/test_distributed_scalability_audit.py -q
python -m pytest tests/benchmark_contract -q
```

## Marker Reference

Every test function carries a marker some lane selects, so a marker-selection
command selects the whole set it names; `tests/unit/test_test_reachability_policy.py`
walks each file's syntax tree and fails on a test no lane can reach. An earlier
file-level guard was too weak — one marked test rescued fifty unmarked ones —
so the check is per test rather than per file.

| Marker | Runtime Environment | Proves | Does Not Prove |
| --- | --- | --- | --- |
| `notebook` | Jupyter kernel and notebook dependencies. | Notebook execution and retained outputs. | Accelerator capacity or release scalability. |
| `ftqc_reference` | Isolated pinned Qualtran, Kickmix and scientific reference environment. | Source graph, complex amplitude and resource comparisons. | Hardware performance or G3 acceptance. |
| `graphviz_render` | Isolated environment with the pinned external Graphviz `dot` executable. | SVG rendering through the real Graphviz binary, including notebook display paths that render diagrams. | DOT/source generation alone, which remains a pure-Python dependency, or any QPU behavior. |
| `smoke` | Fast local CPU; no subprocess, GPU, or benchmark run. | Importability, minimal `fq.Circuit`, expectation, and autograd health. | Planner completeness, distributed semantics, performance, or release readiness. |
| `openfermion` | Isolated optional workflow with real OpenFermion 1.8.1 on Python 3.10/3.12. | Ordered operator conversion, matrix agreement and round trips at the explicit migration boundary. | Native dependency requirements, upstream execution support, or full OpenFermion compatibility. |
| `unit` | Fast local CPU pure logic. | IR, planner, audit, metadata, helper, and schema logic in isolation. | Runtime integration, process-group behavior, accelerator execution, or benchmark truth. |
| `integration` | Local single-process developer environment. | Cross-module API/runtime behavior without cluster setup. | Multi-process transport, GPU execution, or scalability claims. |
| `distributed_cpu` | CPU/local distributed simulators, planner/audit checks, or torch distributed semantics that do not require real accelerator capacity. | Rank ownership metadata, sharding intent, fail-closed gates, and development-production semantic parity where applicable. | Real multi-GPU capacity expansion, production transport performance, or release-grade scalability evidence. |
| `distributed_launch` | One host with a launcher: `torchrun --standalone --nproc-per-node=N`. | Rank-placement and collective semantics for a distributed mode, reachable on CPU. | Real multi-GPU or multi-node capacity. A bare `pytest` selects these and executes none of them. |
| `distributed_accel` | Explicit accelerator or multi-GPU environment. | Hardware-backed distributed behavior for the covered path. | Multi-node transport unless also marked `distributed_multinode`; release claim unless audit evidence passes. |
| `distributed_multinode` | Multi-node cluster, or a scheduled/manual job with explicit rank placement. | Node/rank placement and multi-node transport behavior for the covered path. | Release-grade claim unless benchmark payload and release gate pass. |
| `benchmark_contract` | Fast local pytest over benchmark JSON and audit helpers. | Payload shape, required fields, result hygiene, scanner contract, and non-release payload rejection. | Real benchmark performance or hardware behavior. |
| `release_gate` | Fast local pytest over release validators and promoted payloads. | Fail-closed release validation behavior and accepted release payload contract. | That unmeasured paths are scalable; it only validates provided evidence. |
| `scalability` | Release-grade evidence path, usually scheduled or manual. | A specific promoted payload may support a capacity-scaling claim when it passes the release gate. | Generic distributed readiness for all backends or future workloads. |
| `gpu` | CUDA, vendor, or accelerator device. | Device-specific execution for the covered test. A test that skips on `torch.cuda.is_available()` needs this marker to reach a runner that has a device; without it the CPU lanes select and skip it and the accelerator lane never sees it. | Distributed semantics unless paired with distributed markers. |
| `distributed` | Umbrella marker for distributed planning, runtime, or evidence tests. | The test touches distributed behavior in some form. | Which environment is required; use `distributed_cpu`, `distributed_accel`, or `distributed_multinode` for CI policy. |
| `jax` | The `jax` extra installed (`.[dev,jax]`); selected by the `jax-optional` job and by the coverage job's marker expression. | JAX kernel execution, the hybrid JAX/PyTorch layer, and the sharded MPS, statevector, and tensor-network plans and executors. | That JAX ships in the core distribution; the core lanes prove it is absent. |
| `triton` | The `cuda` extra installed (`.[dev,cuda]`); selected by the `triton-optional` job, which has no device, and by the accelerator tier. | The Triton kernel launch wrappers and the CPU fallbacks beside them. Tests that launch a kernel also carry `gpu`. | That a device is present; a CUDA build is not a GPU. |
| `qiskit` | The `qiskit` extra installed; selected by the `qiskit-optional` job on the certified 2.0.x and 2.5.x lanes. The coverage job excludes it explicitly (`and not qiskit`). | The machine-readable interoperability contract plus real Qiskit IR, statevector, wire-order, classical-bit, fixed-seed bidirectional differential programs, and local Aer conformance. | Hardware submission, or that Qiskit is a core dependency. |
| `pennylane` | The `pennylane` extra installed; selected by the `pennylane-optional` job on the 0.44.1 and 0.45.1 lanes, and by the coverage job, which installs the extra. | The IR-only contract, golden and fixed-seed differential complex128 QuantumScript semantics, and explicit local `lightning.qubit` statevector/shot execution. | Hardware submission, dynamic execution, differentiation, automatic routing, or that PennyLane is a core dependency. |
| `cirq` | The `cirq` extra installed; selected by the `cirq-optional` job on the 1.6.1 and 1.7.0 lanes, and by the coverage job. | Static `cirq.Circuit` conversion, explicit qubit order, fail-closed diagnostics, seeded bidirectional statevector conformance, and explicit local Simulator statevector/shot execution. | Cirq devices, automatic backend routing, or that Cirq is a core dependency. |
| `cudaq` | The isolated `cudaq` heterogeneous-toolchain extra installed; selected by the `cudaq-optional` Linux job on the 0.15.1 and 0.16.0.post1 lanes. | One-way static kernel construction, fail-closed diagnostics, explicit bit-order conversion, and seeded statevector conformance. | Reverse import, runtime execution, targets, GPU/QPU support, or that CUDA-Q is a core dependency. |
| `braket` | The `braket` extra installed for static-circuit tests; selected by the `braket-optional` job on the 1.117.0 and 1.127.1 lanes, and by coverage. Provider tests still use fakes. | Static `braket.circuits.Circuit` conversion, explicit qubit and statevector order, fail-closed diagnostics, seeded bidirectional conformance, and fake-based provider orchestration. | AWS task submission, credentials, QPU behavior, or that Braket is a core dependency. |
| `azure` | The `azure` extra installed (`.[dev,azure]`); selected by the `azure-optional` job on the certified QDK 1.32.3 lane, outside the coverage expression. | The fake workspace and target provider path, the optional `qdk[azure]` import surface and its fail-closed diagnostics, and that the core import loads no part of the Azure stack. | An Azure credential or workspace, network submission, QPU behavior, or that QDK is a core dependency. |
| `slow` | Any environment, intentionally slower than default loops. | Longer-running behavior selected explicitly. | Release readiness or scalability on its own. |

The coverage job installs `jax`, `braket`, `cirq`, `pennylane`, `cotengra`,
`stim`, `pymatching`, `kaiwu`, and `chemistry-pyscf` because its marker
expression selects their suites, and installs neither `qiskit` nor `triton`: the
other two cannot be measured there.
`cotengra` is a pure-Python wheel whose only dependency is `autoray`, so it does
not add to the static-TLS budget that rules Qiskit out. `stim` carries no marker
of its own and its tests are marked `unit` and `integration`, so the expression
above already selects them; the extra appears on the install line because
otherwise every one of those tests skips at import and `simulation.stabilizer`
measures as uncovered rather than as untested.
`pymatching` is named in the list for the same reason and carries no marker
either: the adapter tests are `integration`, they skip at import without the
extra, and the module they exercise would then measure as uncovered rather than
as untested. The install line is what
`tests/unit/test_lane_dependency_policy.py` reads when it asserts that a lane
which selects a test installs what the test probes.
Qiskit's native
libraries cannot be loaded in that process at all — `qiskit/_accelerate.abi3.so`
raises `ImportError: cannot allocate memory in static TLS block` once the rest of
the test tree has been imported, and importing it first only moves the failure to
`qiskit_aer.libs/libgomp-*.so`. pytest reports that as a collection error, which
aborts the lane outright. The Triton kernels are omitted from measurement in
`pyproject.toml`, so installing the extra there would buy no coverage. The
expression excludes both markers, and the `qiskit-optional` and
`triton-optional` jobs remain the lanes that run those tests.

Excluding a marker reaches the tests that probe the package inside the test
body. Files that gate the whole module on `importorskip` call it during import,
before the marker filter, so each still records one module-level skip naming its
cause. A self-describing skip costs nothing. The failure worth guarding against
is a suite that skips everywhere and leaves its package measuring far below what
it covers, which is what `pennylane` was doing at 43.4%.

Because a missing extra is swallowed as a skip, the two halves of every job —
the install line and the marker expression — are checked against each other by
`tests/unit/test_lane_dependency_policy.py`. It holds five invariants. The
coverage job must install what it selects, or its measurement is a lie. Every
optional integration some test probes must be installed by *some* lane that
selects that test. And a test that waits on a device must be within reach of a
lane that has one — the six Triton files sat in no lane at all while carrying
`unit`, and six more tests in `tests/unit/test_real_imag_kernels.py` carried a
CUDA guard without the `gpu` marker, so the CPU lanes selected and skipped them
while the accelerator lane never selected them at all. The fourth closes the
hole the second leaves: a probe for a package the policy declares nowhere is not
"no lane installs this" but "no lane can be wired to install it", so the answer
has to be recorded in `config/dependency-policy.toml` rather than implied by silence.
The fifth applies the same reasoning to the variable that gates an opt-in device
run: no lane sets one, so the table under "Opt-In Device Runs" is where it has to
be recorded.
Add an extra to an install line, or a marker to a selector; do not let the skip
absorb the difference.

What counts as an optional integration comes from `config/dependency-policy.toml`, so
the check cannot drift from the policy. A probe for a package the policy declares
nowhere is not outside it — that is the case the fourth invariant reports,
because no lane can be wired to install what nothing declares.

## Test Tiers

### Push Gate

Install both repository hooks once per clone:

```bash
pre-commit install
```

The checked-in configuration installs `pre-commit` and `pre-push`. Before a
push leaves the machine, the push gate runs:

- all normal pre-commit quality and source-of-truth checks;
- the strict type check of the whole package, and of the CI tooling;
- capability maturity, required-check policy, and lazy-import validation;
- evidence revision provenance: the revisions the walked evidence artifacts
  record, against the declaration in `config/evidence-revision-origins.toml`;
- multi-team ownership: the policy, and the classification of every path the
  branch changes relative to `origin/main`;
- `pr-default`, `pr-runtime`, and `pr-distributed`.

Run the same gate directly when diagnosing a failure:

```bash
python tools/ci/pre_push.py
python tools/ci/pre_push.py --dry-run
```

The gate stops at the first failure. It is CPU-safe and does not claim to
replace the remote Python-version matrix, clean distribution installs,
supply-chain checks, or accelerator jobs.

The lazy-import step budgets the *fastest* of its samples, not the mean or the
median. Every sample passes through CPython interpreter startup, which measured
88% of the wall clock on an idle host and moves with machine load rather than
with anything this repository does; the floor is the part of the distribution
that stays attributable to the code. A dependency-policy leak exits `2` with the
loaded modules on stderr, so it cannot be read as a slow import.

### Daily Development

Use daily development for ordinary code edits and as the minimum verification
entry point for every change.

```bash
python tools/ci/ci_tier.py pr-default
```

This runs `(smoke or unit) and not ftqc_reference and not graphviz_render`. It
must stay fast, local, and free of torchrun, GPU, benchmark generation, or
distributed setup, and the external Graphviz binary. The baseline must not
require torchrun, process groups, benchmark execution, GPU hardware, or
distributed setup.

### Attributing A Failure To A Change

The local check reports every failure in the tree,
including ones `main` already had. Nothing in the check output separates the two,
and re-running the same identifiers against a pristine base by hand is the only
way to tell whether a change broke something.

`tools/ci/partition_failures_against_base.py` performs that comparison:

```bash
python -m pytest -m "smoke or unit" -q --junitxml=/tmp/head.xml
python tools/ci/partition_failures_against_base.py \
    --head-report /tmp/head.xml --base origin/main
```

It runs exactly the failing identifiers against the extracted tree at `--base`
and reports three lists: failures this change introduced, failures that were
already there, and failures it fixed. Exit status is `0` when nothing was
introduced, `1` when something was, and `2` when the comparison could not be
made.

Status `2` is the important one. A base revision that cannot be extracted, a base
run that produces no report, or a base interpreter that imports `flagquantum`
from an installed location rather than the extracted tree all report as
unattributable instead of returning an empty "introduced" list. A virtualenv that
already has the package installed shadows an extracted tree unless the search
path is arranged, and a comparison against the installed copy answers a different
question than the one asked.

The tool reports; it does not suppress. It cannot make a check pass, and no
failure it names is thereby allowed.

### Local API And Runtime Work

Use this tier for changes touching `fq.Circuit`, backend selection, runtime
selection, local execution, planner behavior, compiler integration, or other
single-process API boundaries.

```bash
python tools/ci/ci_tier.py pr-runtime
# direct:
python -m pytest -m "integration and not ftqc_reference and not slow and not graphviz_render" -q
```

This tier is seeded by `tests/test_native_circuit.py` and
`tests/test_backends.py` without moving directories.

### Distributed CPU Semantics

Use this tier for distributed statevector plans, JAX distributed preflight,
runtime metadata, audit behavior, fail-closed claimability, and local
development simulators.

```bash
python -m pytest -m "distributed_cpu" -q
python -m pytest -m "distributed_cpu or release_gate or benchmark_contract" -q
```

This layer proves metadata semantics and fail-closed behavior only. It does not
prove real multi-card capacity expansion, production accelerator transport, or
release-grade scalability evidence. It does not prove real multi-GPU or multi-node capacity expansion. Never use CPU distributed tests alone as
scalability release evidence.

### Real Multi-GPU Or Accelerator Work

Use this tier only on an explicit accelerator runner.

```bash
python tools/ci/ci_tier.py gpu-scheduled
# direct:
python -m pytest -m "distributed_accel and gpu" -q
python -m pytest -m "triton and gpu" -q
```

A local CPU run may select these tests and skip them; that is wiring validation,
not hardware evidence.

The scheduled GPU workflow also installs NumPy, Stim and PyMatching for
lattice surgery and runs the QEC device checks outside these two selectors.
For Metal parity, run `python -m pytest tests/qec/test_surgery_metal.py -q -rs`
on an MPS-enabled Mac. The FlagGems case in
`tests/qec/test_surgery_flagos.py` requires a working FlagGems installation.
Check the skip reasons before reporting backend coverage.

The Phase 5 MPS accelerator boundary test requires at least two local non-CPU
JAX devices. When hardware is available it records device placement,
rank-to-device mapping, world/local/node topology, XLA boundary communication,
an estimated live probe-array footprint, backward time, communication time, and
sharded gradient ownership. It is classified as a measured accelerator
development artifact (`claim_evidence_type="development_smoke"` and
`artifact_classification="measured_accelerator_probe"`) and remains
fail-closed: the boundary probe is not the full MPS backward executor, does not
execute the production optimizer, does not prove capacity expansion, and is
single-node evidence only. A skipped test produces no accelerator evidence.

### Opt-In Device Runs

These tests are skipped unless an environment variable is set, and no lane sets
one. That is deliberate for a hardware route a CI runner cannot represent, but
it means the variable is the only way in: without it the test skips in every
lane, and a skip reads the same as a pass. Set the variable on a host that has
the device and run the file directly.

| Variable | Test | What it runs |
| --- | --- | --- |
| `TRITON_INTERPRET` | `tests/qec/test_surgery_triton.py` | Set to `1` before starting Python to run Triton interpreter checks on CPU. Leave unset for hardware replay tests. |
| `FLAGQUANTUM_ISING_SOURCE` | `tests/qec/test_ising_comparison.py` | Path to the pinned NVIDIA Ising-Decoding checkout; runs real-upstream CPU smoke, X/Z boundary-mask conformance and SafeTensors loading checks. Install the optional inference dependencies described in [the comparison protocol](QEC_AI_ISING_COMPARISON.md), then run this file directly. No gated weights are needed for these explicitly untrained integration checks. |
| `FLAGQUANTUM_DOMESTIC_ATTESTATION` | `tests/test_domestic_single_card_certification.py` | `tools/validation/validate_domestic_single_card.py --attestation <value>` over the P0-P5 phases |
| `FLAGQUANTUM_TEST_TORCH_FL_FP64` | `tests/unit/test_statevector_ry_fp64.py`, `tests/unit/test_statevector_cx_fp64.py` | Direct FP64 RY/CX conformance on a provisioned Torch-FL GPU. Set to `1`, import `torch_fl` before pytest, and use the vendor configuration from `benchmarks/torch_fl_fp64/README.md`. These tests fail if the opted-in environment is missing; a stock CUDA FlagTree lane skips them and does not certify Torch-FL. |
| `FLAGQUANTUM_TEST_FLAGOS_CUDA` | `tests/test_flagos_cuda_reference.py` | `tools/validation/validate_flagos_cuda_reference.py` |
| `FLAGQUANTUM_TEST_ASCEND` | `tests/test_ascend_910c_training.py`, `tests/integration/test_ascend_*.py`, `tests/unit/test_split_real_imag_statevector.py` | an opted-in Ascend Torch-FL stack and public-interface SGD example in `docs/guides/ASCEND_910C.md` |
| `FLAGQUANTUM_TEST_FLAGOS_DISTRIBUTED` | `tests/test_flagos_distributed_conformance.py` | `tools/validation/validate_flagos_distributed_conformance.py` |
| `FLAGQUANTUM_TEST_FLAGOS_TRANSPORT` | `tests/test_flagos_transport_observability.py` | `tools/validation/observe_flagos_transport.py` |
| `FQ_STABILIZER_DEVICE` | `tests/team/simulation/test_gpu_events.py` | Selects the embedded stabilizer device; set to `cuda` with a compatible CUDA runtime to run the CUDA-only event tests. |
| `FLAGQUANTUM_TEST_SPLIT_DEVICE_DOUBLE_SINGLE_FLAGOS` | `tests/test_split_real_imag_device_double_single_flagos.py` | `tools/validation/validate_split_real_imag_device_double_single_flagos.py` |
| `FLAGQUANTUM_TEST_SPLIT_DOUBLE_SINGLE_CUDA` | `tests/test_split_real_imag_double_single_conformance.py` | the P3 double-single conformance on `cuda:0`; its CPU sibling needs no variable |
| `FLAGQUANTUM_TEST_SPLIT_DOUBLE_SINGLE_FLAGOS` | `tests/test_split_real_imag_double_single_flagos.py` | `tools/validation/validate_split_real_imag_double_single_flagos.py` |
| `FLAGQUANTUM_TEST_SPLIT_FLAGOS` | `tests/test_split_real_imag_flagos.py` | `tools/validation/validate_split_real_imag_flagos.py` |
| `FLAGQUANTUM_TEST_P5_OPTIMIZER_DEVICE` | `tests/test_split_real_imag_optimizer_accelerator.py` | `tools/validation/validate_split_real_imag_optimizer_accelerator.py --device <value>`, where the value is `cuda:0` or `flagos:0` |
| `FLAGQUANTUM_TEST_SPLIT_PRECISION_CUDA` | `tests/test_split_real_imag_precision_conformance.py` | the P2 precision conformance on `cuda:0`; its CPU sibling needs no variable |
| `FLAGQUANTUM_TEST_SPLIT_PRECISION_FLAGOS` | `tests/test_split_real_imag_precision_flagos.py` | `tools/validation/validate_split_real_imag_precision_flagos.py` |
| `FLAGQUANTUM_TEST_SPLIT_CUDA` | `tests/test_split_real_imag_training_conformance.py` | the P1 training conformance on `cuda:0`; its CPU sibling needs no variable |
| `FLAGQUANTUM_TEST_SPLIT_TRAINING_FLAGOS` | `tests/test_split_real_imag_training_flagos.py` | `tools/validation/validate_split_real_imag_training_flagos.py` |

The Ascend tests also accept the legacy opt-in `FLAGQUANTUM_TEST_ASCEND_910C=1`.
Use `FLAGQUANTUM_TEST_ASCEND=1` for new Ascend runs.

Most of these set the variable to `1`; the two that take a value say so above.
Each entry asserts the JSON the tool prints, including its fail-closed claims,
so the wrapper is where a tool that started overclaiming gets caught.

`tests/unit/test_lane_dependency_policy.py` fails if a test gates itself on a
variable this table does not name, so a new opt-in run shows up here rather than
skipping quietly.

### Opt-In External Source Conformance

The Kaiwu integration is not a declared FlagQuantum dependency while its API
proposal remains unapproved. Its conformance tests therefore run only through
the pinned, credential-free source runner, which validates both Git revisions,
places their `src` directories on `PYTHONPATH`, and sets the following explicit
gate:

| Variable | Tests | What it runs |
| --- | --- | --- |
| `FLAGQUANTUM_TEST_KAIWU_SOURCE` | `tests/team/ecosystem/test_kaiwu_community_conformance.py`, `test_kaiwu_pytorch_plugin_conformance.py`, and `test_qdiffusion_live_system_probe.py` | `examples/qdiffusion_kaiwu/run_local_conformance.sh` against the reviewed Kaiwu Community and Kaiwu PyTorch Plugin source revisions; it does not install or invoke the proprietary SDK |

An ordinary test lane must not set this variable or resolve an arbitrary public
package named `kaiwu`. If the integration is approved as an installable extra,
replace this source-only gate with the reviewed dependency and CI lane rather
than keeping two paths.

### Multi-Node Work

Use this tier only on the launch host, which is the node that can reach its
peer over ssh; the pair holds a device on each of two shared hosts.

Two different things are called multi-node work here, and only one needs a
second node:

- **Launched single-host tests.** `tests/distributed/test_runtime_modes.py`,
  `test_hybrid_jax_runtime.py`, and `test_statevector_correctness.py` carry
  `distributed_launch`. They skip unless a launcher starts them, and they need
  one host, not two. The `cpu-core` job runs them with
  `torchrun --standalone --nproc-per-node=2 -m pytest -m distributed_launch -q`.
  **A bare `python -m pytest -m distributed_launch -q` selects them and executes
  none of them**, which is what this section asked for until 2026-09-18, and
  which let ten tests report skips while every lane stayed green.
  That lane is the PyTorch-only environment, which does not install NumPy, so a
  launched test may not use a Python object collective: `all_gather_object` and
  its siblings move their payload through `Tensor.numpy()`, and the first real
  execution of this lane failed on exactly that. `tests/distributed/conftest.py`
  turns the rule into a failure instead of a surprise, and
  `flagquantum.runtime.executors.mps.metadata_transport.all_gather_json` is the
  tensor-native gather to reach for.
- **Real two-node transport.** One rank per node, the same rendezvous address,
  and `tools/validation/probe_cuda_multinode_statevector.py` on both.
  The probe retains one statevector shard per rank during execution, exports the
  whole amplitude vector as the product of a leg of its own rather than gathering
  it to check an answer, and records the selected NCCL route from a rank-zero
  debug log. It covers the whole training path on that
  shard: forward, the adjoint gradient, an owner-sharded optimizer step, and a
  checkpoint that a restarted run resumes from. Its output is correctness and
  communication evidence only; it is not a scalability or release claim.
- **Real two-node MPS transport.** The same pair, the same launcher, and
  `tools/validation/probe_cuda_multinode_mps.py`: one logical six-wire matrix product state
  split by site, three owned sites per rank, with the middle adjacent gate
  straddling the ownership boundary. It covers the same training path against an
  exact complex128 statevector reference, and its reverse runs the compiled site
  buckets so the layer-boundary halo is prefetched across the host boundary
  rather than reconstructed locally. The training legs run eagerly by design,
  because a checkpointed step is not a compiled-kernel step.
- **Real two-node tensor-network transport.** The same pair and launcher again,
  with `tools/validation/probe_cuda_multinode_tn.py`: one fourteen-wire contraction bound to
  the release contract's own narrowest matched-speed rung, cut on the two labels
  its entangling gate contracts, four slices, two owned per rank. The
  cut is declared rather than chosen by the memory-driven automatic slicer,
  because the cheapest cut on this circuit is carried by a state-copy node whose
  value is zero on every branch but one -- a partition that would report
  `sharded_across_ranks` while a single rank did the arithmetic. The probe
  records four amplitudes, one single-amplitude projection through the other
  output path, the expectation with its gradient, and the training path with
  checkpoint resume, each against the exact complex128 statevector. It also reads
  the committed checkpoint generation back and requires one integrity-checked
  file per rank whose payload agrees with its sidecar.

`tools/validation/multinode_launch_plan.py --run` drives that pair, one workload per
invocation selected by `--probe` (`statevector`, the default, `mps`, or `tn`),
and the `multinode` job in `.github/workflows/scheduled-hardware.yml` is one
call to it per workload.
It runs manual dispatch only, on the runner label that only the launch host
carries, because SSH reaches the peer from there and not the other way round.

It stages the tree onto a filesystem both nodes mount, so the two ranks cannot
disagree about which revision they are evidence about, and it runs them through
`tools/ci/run_multinode_watchdog.py`, so a launcher that dies on one node does not
leave the other waiting for a rendezvous that never arrives. Before any of that
it refuses to launch on nine questions that a timeout would otherwise answer,
among them whether this host is the launch host, whether the peer has the
device and the interface, and whether the rendezvous port is free. The
rendezvous port is chosen rather than assumed: the hosts are shared, and a
preflight against the fixed 29500 refused a real launch because a neighbour
already held it.

The checkpoint directory is a third shared path, and the lane empties it along
with the output directory before the ranks start. A checkpoint left by an
earlier run would be resumed from rather than overwritten, and a stale rank
record in the output directory would be published as this run's evidence if this
run failed before writing its own. Both are named `fq-multinode*`, because the
lane removes them and only a directory with that name is treated as its own.

```bash
python tools/ci/ci_tier.py multinode-scheduled
# what that tier runs, on the launch host:
python tools/validation/multinode_launch_plan.py --run --staging /nfs/fq-multinode-tier --checkpoint-directory /nfs/fq-multinode-tier-checkpoints --report-directory hardware-run --interface ens22f0 --transport rdma --measure
python tools/validation/multinode_launch_plan.py --run --probe mps --staging /nfs/fq-multinode-tier --checkpoint-directory /nfs/fq-multinode-tier-checkpoints --report-directory hardware-run-mps --interface ens22f0 --transport rdma --measure
python tools/validation/multinode_launch_plan.py --run --probe tn --staging /nfs/fq-multinode-tier --checkpoint-directory /nfs/fq-multinode-tier-checkpoints --report-directory hardware-run-tn --interface ens22f0 --transport rdma --measure
```

Each command names its route and asks for the measured leg. `--transport rdma`
configures both ranks for the fabric and disables the socket transport rather
than leaving the choice to NCCL: a lane that let the transport be chosen could
record a socket run and leave the fabric untested while still reporting a pass.
The launch keeps the NCCL debug log either way, and the probe reads the route
back from it, so a log that does not confirm the configured route fails the
probe instead of being recorded as the route the plan asked for. `--measure`
adds a warmup and repeated samples between device synchronizations, so the
artifact carries a measured duration rather than one unsynchronized reading.

The tier passes no `--source-revision`, because the launch host stages from a
git checkout and the probe reads the revision from it. A host that stages from a
copied tree instead -- one without `.git`, which is what a rebuild host usually
has -- must export `FLAGQUANTUM_SOURCE_REVISION` for the tier, or every probe
fails closed on a revision it cannot resolve.

No test carries `distributed_multinode`. The seven that did need a launcher
rather than a second node and were renamed to `distributed_launch`; the marker
stays declared because the two-node evidence comes from the probe above rather
than from pytest. This tier used to run `pytest -m distributed_multinode`, which
selected nothing and reported success having executed nothing.

Multi-node tests must not become release claims unless their benchmark payloads
also pass the release gate.

### Benchmark Release Validation

Pytest may validate benchmark contracts and promoted payloads, but real
performance benchmark generation remains explicit and outside ordinary pytest
runs. Use these commands before promoting benchmark JSON or release notes:

```bash
python benchmarks/audit_results.py --input artifacts/benchmarks
python benchmarks/audit_results.py --input artifacts/benchmarks/scalability --require-scalability
```

Release-grade scalability requires one logical workload sharded across ranks,
`distribution_semantics="sharded_across_ranks"`, accepted release evidence,
capacity-failure evidence, sharded gradient/optimizer ownership, communication
and memory evidence, topology metadata, and an empty blocker set.

Before running the single-node MPS NCCL certification matrix, execute:

```bash
python tools/validation/check_mps_single_node_certification_environment.py \
  --json-output artifacts/benchmarks/smoke/mps-single-node-preflight.json
```

The preflight requires a clean tree, eight visible GPUs of one model, PyTorch
NCCL support. New v2 evidence requires no signing key; existing v1 evidence
retains its HMAC verification requirement. It prints the frozen 1/2/4/8-rank
measured-training commands but remains non-claimable plan evidence. A blocked
preflight must not be presented as runtime or scalability certification.

## CI Policy

Pull requests use a changed-file plan. Ordinary code PRs run source preparation, all
quality checks, the Python 3.12 core suite, and package acceptance. Shared
runtime or boundary changes add the relevant integration, distributed, optional
SDK, reference, rendering, and QEC checks. Documentation-only PRs run source
preparation and style validation. Unknown, incomplete, and non-PR scopes select
the full graph. `CI complete` requires every selected job to pass and every
unselected job to be skipped intentionally. Live branch protection is unchanged.
Weekly CI and manual dispatch cover the complete matrix. See
[the PR and main policy](CI_MERGE_QUEUE.md).

GPU and multi-node tiers must run on explicitly provisioned environments.
The checked-in `ci.yml` defines forty jobs (before matrix expansion):

- `plan`: reads the complete pull-request file list and publishes the selected
  job categories. It falls back to the full graph when scope cannot be proven;
  scheduled and manual runs always select the full graph;

- `pre-commit`: source-file hygiene hooks, using the same action as the manual
  diagnostics workflow;
- `prepare-source`: package the exact commit and complete tree, plus a smaller
  incremental Git pack, before the test jobs fan out. Trusted portable CPU jobs
  (including optional SDK, dependency-bound and supply-chain checks) verify the
  commit and the presence of every required tree object, reuse their existing Git objects, and
  download the complete pack when the cache is incomplete;

- `quality`: strict type checks of the whole package and CI tooling,
  dependency-policy synchronization, architecture boundaries, generated documents,
  capability maturity, Braket/Cirq/CUDA-Q/Qiskit/PennyLane interoperability
  contracts, and repository hygiene;
- `quality-style`: repository language, Ruff, Black, and legacy root API checks;
- `quality-provenance`: the existing performance-evidence provenance tests;
- `quality-evidence-origins`: recorded evidence revision origin validation.
  All four quality jobs retain full Git history for their existing checks;
- `ftqc-reference`: locked-source comparisons and declared numerical dependencies in an isolated environment;
- `native-fermion`: independent Ubuntu source installations on Python 3.10 and
  3.12, testing the native fermion workflow without optional science packages
  before installing PySCF and requiring three real RHF cases to pass;
- `cpu-core`: Python 3.10 and 3.11 compile, import, dependency-isolation, and
  smoke compatibility in full validation;
- `cpu-core-integration-tests`: the complete smoke/unit selection on Python
  3.10 and 3.11, partitioned into 32 jobs per interpreter on qualified BW
  registrations. Every selected partition is required by CI complete;
- `cpu-core-3-12-tests`: the complete smoke/unit suite on the newest supported
  interpreter;
- `cpu-runtime`: the Python 3.12 integration tier and launched CPU-distributed
  proofs, running in parallel with the complete unit suite. The full integration
  selection is partitioned deterministically across 128 jobs; the two launcher
  proofs run only in shard zero. Available self-hosted runners determine
  concurrency, without a matrix parallelism limit. Each job retains the
  60-minute limit;
- `cpu-core-3-12`: the required aggregation gate, reported to branch protection
  as `cpu-core (3.12)`, that succeeds only when both Python 3.12 suites pass;
- `jax-optional`: the JAX extra and its focused hybrid/distributed regression;
- `triton-optional`: the `cuda` extra and the Triton kernels that run without a
  device; the ones that launch a kernel belong to the accelerator tier;
- `cirq-optional`: static circuit conversion, fail-closed diagnostics, seeded
  bidirectional statevector conformance, and explicit local Simulator
  statevector/shot execution against the certified Cirq Core 1.6.1 and 1.7.0
  lanes, isolated from the core environment;
- `braket-optional`: static circuit conversion, fail-closed diagnostics, and
  seeded bidirectional statevector conformance against Amazon Braket SDK
  1.117.0 and 1.127.1, without credentials or cloud submission;
- `azure-optional`: the `azure` extra and the offline Azure provider suite
  against the certified QDK 1.32.x line, with a fake workspace and target only —
  no credential, no workspace resource id, and no submission;
- `cudaq-optional`: one-way kernel export and seeded statevector conformance
  against CUDA-Q 0.15.1 and 0.16.0.post1 on GitHub-hosted Linux; dependency
  preparation is capped at ten minutes and reuses validated complete cu13 wheel
  caches across recipe revisions. Self-hosted cold downloads previously spent
  over 27 minutes in dependency setup before timing out, without starting tests;
- `qiskit-compat`: two independent, parallel Qiskit 2.0.x/2.5.x jobs, each
  running the machine-readable interoperability contract plus real
  Qiskit IR, statevector, wire-order, classical-bit, fixed-seed bidirectional
  differential programs, and local Aer conformance on the certified Qiskit
  2.0.x and 2.5.x lanes, isolated from the core environment. Both original test
  commands run on each version with quota-aware pytest workers, grouped by file
  so module-scoped benchmark fixtures are built once per file. Verified Git
  objects avoid downloading the complete source tree when the incremental pack
  is sufficient; an incomplete cache still triggers the full verified pack.
  Each account retains only private wheel bytes, and hosted jobs cache wheel
  files by OS, architecture, Python and certified version line. Every run resolves
  the live index before installing from the resulting offline dependency closure,
  so a cache hit does not pin wildcard lanes to stale patch releases;
- `qiskit-optional`: the stable gate that requires both Qiskit matrix jobs to
  succeed; fork legs share the existing hosted bucket, keeping the hosted ceiling;
- `pennylane-optional`: the IR-only contract, complex128 QuantumScript
  semantics, and explicit local `lightning.qubit` statevector/shot execution
  against the minimum 0.44.1 and latest 0.45.1 supported lanes;
- `dependency-bounds`: all seven Python/Torch compatibility cells on fresh
  isolated environments in the existing BW pool, with the same Torch bounds and
  complete core dependency resolution; installed SDK dependencies are not inherited;
- `package`: reproducible wheel/sdist construction, forbidden-content inspection,
  a commit/environment/checksum manifest, and the distribution artifact;
- `package-manylinux`: independent construction, runtime tests, and content
  verification of the publishable manylinux wheel on the existing toolchain;
- `package-installed`: older-Torch, bounded cold-wheel, and sdist acceptance
  using the producer's exact distribution artifact with archive digest checking;
- `package-qec-installed`: all existing real wheel/sdist QEC profiles using that
  same producer artifact, with evidence retained on failure;
- `release-wheel-platform`: the exact release-wheel route on macOS arm64 and
  Windows amd64, including native compilation, runtime smoke tests, repaired
  wheel inspection, and uploadable-artifact verification;
- `distributed-cpu-shard`: partitions of the `pr-distributed` tier — CPU
  distributed semantics and release-contract checks — run separately from the core matrix;
- `coverage-plan`: one complete collection of the maintained coverage selection,
  partitioned in bounded file batches into at most 128 nonempty shards, with
  hosted fork jobs retaining their existing admission buckets;
- `coverage-shard`: execute the explicit node list for each planned partition
  under the unchanged marker expression on separate runners;
- `browser-tests`: the complete drawer browser comparison in a minimal
  environment containing the project, CPU PyTorch, pytest, NumPy, locked
  Qualtran and the browser. Tests that invoke the external `dot` executable
  belong to the separate rendering lane, while the frozen reference environment
  retains the Python `graphviz` package because its upstream notebooks import
  it. This producer fetches only the three frozen Qualtran drawing assets and
  pinned D3 library instead of preparing the complete reference-source and
  source-tool profile;
- `graphviz-render`: the isolated renderer for tests carrying
  `graphviz_render`. The reference producer seals a separate wheelhouse with
  the pinned Graphviz executable, the rendering dependencies, 22 frozen source
  files and the pinned D3 asset. It collects the complete render selection into
  six shards. Consumers verify the sealed environment, run their planned
  tests with a nine-minute test deadline, and upload their coverage databases.
  Native call-graph notebooks use the repository SVG renderer. The Python
  `graphviz` wrapper remains in the wheelhouse for QREF's rendering API;
- `coverage`: the required aggregation gate, which combines all raw coverage
  data files from native, browser, reference and Graphviz-render producers
  before enforcing the floors in `contracts/coverage-policy.toml` with
  `tools/ci/check_coverage.py`;
- `supply-chain`: `pip-audit`, `bandit`, and a validated CycloneDX SBOM;
- `ci-complete`: the single required CI complete gate, which requires every selected
  CI job to succeed, including source hygiene. Unselected jobs must be skipped.
  Failed, cancelled, missing, or unexpectedly skipped selected jobs fail the gate.

Each two-version ecosystem compatibility job reuses one runner for its minimum
and latest SDK checks. The versions still execute in separate Python and pytest
processes, but checkout, Python setup, the PyTorch wheel, and the editable
FlagQuantum install happen once per framework instead of once per version. This
preserves the certified compatibility matrix while reducing runner cold starts
and the serial queue behind the `light-b` and `light-c` capacity buckets.

GitHub-hosted jobs use eight shared concurrency buckets, four for ordinary PR
quality checks, and dedicated groups for ordinary PR source publication and hygiene. Trusted self-hosted CPU jobs use independent run and matrix
indices, so these hosted admission limits do not serialize the CPU pool.
Superseding a run of the same pull request cancels the older run. Already-merged
main revisions retain their lightweight installed-wheel acceptance run.

Optional integration jobs name the test files they own and retain the marker
selector inside that file set. This prevents an unrelated module-level
collection error elsewhere in the repository from making every Cirq, CUDA-Q,
PennyLane, Qiskit, and Triton lane fail before its own tests start. The broad
CPU and coverage lanes remain responsible for repository-wide collection.

The pull-request `pre-commit` job runs only source-hygiene hooks. Ruff,
Black, mypy, architecture, generated-contract, and repository-wide policy
checks are owned by `quality`, `quality-style`, `quality-provenance`, and
`quality-evidence-origins`; every original check remains required by
`ci-complete`. Each job prepares its own environment. The local pre-commit configuration remains broader so a
developer still gets those checks before pushing.

Trusted core and runtime suites use the qualified A800 image caches. The
locked core images still prove the absence of NumPy and optional frameworks.
Quality and online SDK downloads use hosted runners. Coverage and distributed
CPU work use the locked coverage image on the generic CPU pool.
Trusted manual CI runs use the same qualified CPU pool and 128-partition coverage
plan as same-repository pull requests. Fork pull requests retain hosted runners
and 16 partitions. Manual runs continue to include slow tests; the runner choice
does not change the collected selection, time limits, or coverage thresholds.
Same-repository source planning uses the A100 CPU entry pool. GPU dispatch
controllers use the ordinary A100 CPU pool. Source publication, source hygiene,
and fork entry jobs use hosted runners.

The generic CPU pool includes isolated MC550, BW1100, and A800 services.
MC550 services use four CPU time units and 16 GiB per slot, with a 64-CPU parent
ceiling. BW1100 slots use four CPU time units and 24 GiB. Each A800 host has
eight CPU services capped at 12 CPU time units and 64 GiB each. Worker selection
uses the measured service quota without reserving half of an isolated slot again:
four workers on the verified MC550/BW1100 slots, twelve on A800, and at most two
on hosted runners. These ceilings are limits, not reservations. Existing service
allocations and GPU services are unchanged.

The distributed selector clears inherited platform rank variables before running
and separately budgets launchers that may spawn eight ranks. An explicit two-rank
JAX regression remains outside pytest worker fan-out. Dependency-bound variants
retain their declared Python and CPU Torch versions in separate private environments.
CPU jobs hide GPUs and verify dependency consistency and CPU-only frameworks.

Coverage uses checked-in duration hints from a cited CI run to assign file batches
by estimated duration. Batches contain at most 16 tests, so a large untimed file
can use several runners instead of creating one long tail. The plan's union is the original marker selection. Raw
coverage is written outside the source tree, then combined before the unchanged
coverage policy runs. Unmeasured tests receive the same positive default weight.
The scheduled CPU matrix runs the complete Python 3.12 smoke/unit suite
and the Runtime integration partitions. Weekly compatibility validation adds
Python 3.10 and 3.11. Ordinary PRs run the smoke suite and affected tests on
Python 3.12.

Only the ordinary smoke, unit, integration, and coverage phases are
parallelized: `torchrun` and `distributed_launch` remain explicit serial
workflow steps on Python 3.12 so xdist never creates a second process topology
inside a launched rank. Both parallel phases report their fifty slowest tests
to keep the next optimization grounded in measured durations.

The full P5 optimizer-trajectory and autograd conformance tests carry both
`integration` and `slow`. The daily CPU-safe tier includes these tests. Full CI runs the
complete coverage selector, including those tests, so its coverage artifact
and package floors still measure their production paths.

The `cudaq` extra has its own Linux SDK matrix because its platform-specific
toolchain is intentionally absent from portable and coverage environments.
The lane is the evidence for the two declared tested versions; macOS is not a
supported package target in this boundary.

### `--standalone` does not rendezvous on macOS

Every test that spawns ranks with `torch.distributed.run --standalone` fails on
macOS with a subprocess timeout, and the cause is outside this repository. Two
lines reproduce it:

```python
# /tmp/gloo_probe.py
import torch.distributed as dist

dist.init_process_group("gloo")
print(dist.get_rank(), dist.get_world_size(), flush=True)
dist.destroy_process_group()
```

```console
$ python -m torch.distributed.run --standalone --nproc-per-node=2 /tmp/gloo_probe.py
# hangs; killed after 60 s
[W socket.cpp:764] [c10d] The IPv6 network addresses of
(1.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.ip6.arpa, 55738)
cannot be retrieved (gai error: 8 - nodename nor servname provided, or not known).
```

`--standalone` picks the wildcard address, the reverse lookup of its IPv6 form
fails, and c10d retries with exponential backoff rather than falling back. On
this Mac the consequence is that `python tools/ci/ci_tier.py release`, whose first
command is `pytest -m "not scalability"`, cannot pass: it reports 14 failures,
all of them `subprocess.TimeoutExpired` in
`tests/distributed/test_mps_stability_faults.py`. Those tests, their runtime
helper, and the MPS executor they exercise are untouched by the campaign that
observed this, and the probe above imports nothing from FlagQuantum, so the
failures carry no information about the repository. Run the `release` tier on
Linux, or select the suite's markers directly and read the macOS result as
partial.

The Braket circuit adapter owns only static object conversion. Its isolated SDK
matrix proves both declared versions and local unitary conformance. Existing
fake-based provider tests separately prove local submission orchestration and
result normalization; neither suite submits an AWS task or validates hardware.

Two further items are not jobs but placement rules for tests that run inside the
CPU tiers: Double-Single primitives run in the ordinary CPU unit/integration
tiers, with the same conformance marked `distributed_accel and gpu` for the
scheduled CUDA runner, without turning that result into vendor certification;
and split real/imag statevector P0 runs in the ordinary CPU unit/integration
tiers, with its CUDA and Torch-FL `flagos:0` tests GPU-marked portability
evidence that does not certify a domestic accelerator or provider-internal
route.

`scheduled-hardware.yml` is the explicit weekly and manual self-hosted GPU and multi-node
entrypoint. A skipped hardware test remains wiring information only, never
execution proof.

`cpu-nightly.yml` schedules the existing CPU nightly tier daily at 11:00
UTC and supports explicit maintainer dispatch. It uses a hosted Ubuntu runner,
the existing isolated Python/CPU Torch actions, native test extras and the
policy-owned FTQC references. Native reference imports are checked before
execution; external Graphviz is excluded with `graphviz_render` and remains
owned by the isolated PR rendering lane. Pytest runs serially with slow CPU
cases included; the existing tier excludes benchmark contracts, scalability,
hardware/multi-node tests and external Graphviz rendering. The 120-minute job
and 90-minute test step are bounded. This independent entry adds no pull-request
trigger or required check, and never cancels an older main reading. Its
[source workflow audit](CPU_NIGHTLY_WORKFLOW_AUDIT.md) distinguishes local
dispatch verification from an actual complete hosted-suite result.

| CI Tier | Trigger Condition | Command | Blocks Ordinary PRs | Proof Boundary |
| --- | --- | --- | --- | --- |
| PR default | Every pull request and ordinary local issue verification. | `python tools/ci/ci_tier.py pr-default` | Yes | Fast `smoke or unit` health only. |
| PR runtime/API/planner | Pull requests that touch runtime, API, planner, compiler, or integration boundaries. | `python tools/ci/ci_tier.py pr-runtime` | Only when selected for that blast radius. | Seeded `integration` runtime/API files; not distributed or scalability evidence. |
| PR distributed/audit/benchmark | Pull requests that touch distributed planning/runtime metadata, audit, benchmark JSON, or release gates. | `python tools/ci/ci_tier.py pr-distributed` | Only for distributed/audit/benchmark changes. | CPU distributed semantics plus benchmark contract and release-gate validation; not capacity evidence. |
| Nightly CPU | Scheduled nightly CPU-safe validation or explicit maintainer request. | `python tools/ci/ci_tier.py nightly` | No | Broad non-benchmark, non-accelerator, non-multinode health. |
| GPU scheduled | Scheduled/manual job on an explicit accelerator runner. | `python tools/ci/ci_tier.py gpu-scheduled` | No | Accelerator-backed behavior for selected tests, including the Triton kernels that need a device; not multi-node or release evidence by itself. |
| Multi-node scheduled/manual | Weekly or manual dispatch on the launch host, which can reach its peer over SSH. | `python tools/ci/ci_tier.py multinode-scheduled` | No | One workload partitioned across two nodes on one revision; release claims still require audit payloads. |
| Release | Release candidate validation before promoting benchmark payloads or publishing release notes. | `python tools/ci/ci_tier.py release` | Release only | Full non-performance-benchmark pytest coverage plus benchmark audit and scalability release scan. |

## Path Classification Mapping

| Path Classification | Primary Test Tier |
| --- | --- |
| `single_device_fast_path` | `smoke`, `unit`, local `integration` |
| `sharded_across_ranks` planner/audit/preflight | `distributed_cpu`, `release_gate` when validating claim rejection or promotion |
| `rank_local_replicated_kernel` | `distributed_cpu` or `distributed_accel`, but always non-scalability unless release evidence says otherwise |
| `replicated_per_rank` | `distributed_cpu` or `benchmark_contract` for hygiene and rejection |
| `manual_sliced_tensor_contraction` | local `integration`, plus benchmark/audit contract tests when claims are emitted |
| `observable_term_parallel` | local `integration`, plus benchmark/audit contract tests when claims are emitted |
| real multi-GPU production execution | `distributed_accel`, `benchmark_contract`, `release_gate` |
| real multi-node production transport | `distributed_multinode`, `benchmark_contract`, `release_gate` |
| benchmark JSON/schema/audit contract | `benchmark_contract`, `release_gate` |

## Agent Workflow

`AGENTS.md` is the concise agent-facing workflow for this tiered policy. It
should stay consistent with this manual: start from
`python tools/ci/ci_tier.py pr-default`, then expand by blast radius. Focused
file-list commands are still useful for review-sized checks, but tier commands
are the official vocabulary.

## Non-Negotiable Release Boundary

CPU distributed tests prove semantics and fail-closed behavior only. They do not
prove real multi-card capacity expansion. Never use CPU distributed tests alone as scalability release evidence. Release claims require accelerator or
multi-node evidence plus benchmark audit and release payload validation.
CPU distributed tests are not scalability evidence and must not be used as release-grade scalability evidence.
### Local GPU gates

`.github/workflows/local-gpu.yml` plans every pull request and runs from a weekly schedule or
manual dispatch. Its one-GPU behavior job requires
`a800-171`, and its two-GPU correctness/autograd job requires `a800-172`, in
addition to `self-hosted`, `linux`, `gpu`, and `flagquantum-local`. Both consume
their run's verified source artifact and restore the complete tree. Confirm
current registrations with
`gh api repos/flagos-ai/FlagQuantum/actions/runners`.

Both hosts are shared with other people's workloads, and a runner label says
`gpu` rather than how many devices its host has. Every job that requests a
device therefore joins one `flagquantum-accelerator` concurrency group with
`queue: max`, so that no two accelerator jobs measure the same host at once and
the four- and eight-device matrix legs take turns instead of both landing on one
host. A lane that waits stays queued: the default keeps one waiting lane and
drops it when another arrives, which reports nothing at all for the one dropped.

The clone those jobs check out is shared for the same reason the hosts are: the
runner keeps one working directory per repository and reuses it for every job,
so what one job does to `.git` outlives it. `actions/checkout@v4` cannot undo a
sparse checkout on the git these runners carry (2.34). It runs `git
sparse-checkout disable`, which restores the files and clears the skip-worktree
bits, but leaves `core.sparseCheckout` set and the pattern file in
`.git/info/sparse-checkout`; the `git checkout --force -B <branch> <sha>` that
follows in the same step then re-applies those patterns, and `git clean -ffdx`
and `git reset --hard` do not repair the tree because both honour the
skip-worktree bits. A job that does not name its own paths can therefore find
the tree pruned by whatever ran before it, and see a successful checkout. That
is how `local-scale-scheduled` got six phases through on 2026-09-18 and then
could not open `benchmarks/mps_boundary_transport.py`, a file `local-gpu.yml`'s
pattern list does not name. Every self-hosted job here that does not pass
`sparse-checkout:` clears the leftover state before it checks out, and
`tests/unit/test_shared_runner_checkout_policy.py` holds both halves of that
rule.

Pull requests retain five explicitly provisioned A800 job definitions:
`cpu-core`, `cpu-core-3-12-tests` and `cpu-runtime` on `flagquantum-cpu`, plus
`one-gpu-local` on `a800-171` and `two-gpu-distributed-required` on `a800-172`.
The CPU services have separate work directories and resource limits; the GPU
jobs retain their accelerator queue and watchdogs. The machines remain shared,
so serialization and correctness evidence do not establish uncontended benchmark
conditions.

`tests/unit/test_hardware_lane_policy.py` enforces this exact job and label
allowlist. It rejects additional self-hosted PR jobs and any self-hosted path
through `pull_request_target` or `workflow_run`. The remaining CI jobs retain
GitHub-hosted runners.

Serializing our own lanes does not make a host private. A benchmark records the
device state it found before its first allocation, and
`tools/validation/evaluate_performance_artifact.py --write` reads that record into a
`measurement_validity` block:

- `clean` — every device the run used held at most `foreign_memory_floor_mib`
  MiB, which is consistent with an idle device.
- `contended` — another process held more than that, on a device this run used.
- `unavailable` — the state was never read, or could not be interpreted. This
  is deliberately not `clean`: a run that did not look has not shown that its
  devices were free.

The verdict is recorded rather than folded into the performance gate. Contention
inflates latency variance, and the gate reports that as
`latency_variance_exceeds_threshold`, the same error a real regression produces.
Letting contention turn the gate red would make a busy neighbour look like a code
regression, so the gate keeps judging the numbers while this block says whether
the numbers were taken somewhere that allows believing them. A `contended`
verdict does not by itself invalidate correctness evidence, which contention
does not touch.

Four- and eight-GPU jobs live in `scheduled-hardware.yml`. They are scheduled or
manually dispatched and do not block unrelated documentation or CPU-only
changes. The scheduled entry point is `cron: "17 3 * * 1"`, which is 03:17 UTC
on Monday. Hardware manifests and raw logs are uploaded even on failure; skips
must carry a reason and are not evidence of success, and neither is an artifact
whose `measurement_validity` is not `clean` evidence of performance.

In `continuous_performance.py --mode distributed-shard`, a warmup is one complete
block of `inner_loops` operations with the same compute, collective and device
synchronizations used for a measured sample. Warmup time is initialization;
measured samples and communication totals exclude it. Earlier revisions warmed
only individual asynchronous operations. Their raw records retain their original
meaning and must not be relabeled as having used the complete-block warmup.
This correction does not change the sample count or variance threshold and does
not establish that warmup was the only cause of a failed performance gate.

## Coverage gate

CI measures the maintained package with the seeded smoke, unit, integration, and
JAX tiers, excluding the `qiskit` and `triton` markers for the reasons given
above. `contracts/coverage-policy.toml` is the authority: it sets a global
floor and a per-directory floor for every package, and `tools/ci/check_coverage.py`
enforces both against the XML report. Floors only move upward; raising one is
part of the change that earns it.

The global floor is 76%. Per-directory floors sit above it where a directory is
well covered, so a directory that regresses is caught even while the aggregate
still passes. The current measurement is reported by the `coverage` job rather
than restated here: it moves whenever a test is added, and a number in prose has
nothing keeping it true. Benchmark tooling and GPU-only Triton kernels are owned
by their dedicated benchmark and hardware gates; backend-independent runtime,
accelerator orchestration, and multi-node control paths remain visible in the
XML report.

### Partitioning the distributed CPU lane

`pr-distributed` still runs both complete marker selections locally. In CI the
`distributed-cpu-shard` matrix partitions the `distributed_cpu` command across
four independent runners and the `benchmark_contract or release_gate` command
across two. Each node ID belongs to
exactly one partition of its original selection. The two-rank JAX probe runs once
after the first distributed partition. Hosted fork jobs keep the same shared
concurrency bucket; trusted CPU registrations can run the six partitions together.

```bash
python tools/ci/ci_tier.py pr-distributed --command-index 0 --shard-count 4 --shard-index 0
python tools/ci/ci_tier.py pr-distributed --command-index 1 --shard-count 2 --shard-index 0
```

The representation-agreement sweep computes the full Ising observable batch on
one shared tensor-network bra/ket, instead of contracting it separately per term.
The circuit grid, precisions, truncation probes and numerical assertions remain
unchanged. Batched energies and gradients are checked against the termwise
contractions, with dense-state materialization explicitly refused.

The stable `distributed-cpu` check aggregates every `distributed-cpu-shard` job
and rejects a failed, cancelled or skipped partition.

### Locked CPU CI environments

The core, CPU runtime, and coverage shards use the images pinned by digest in
`docker/ci/images.lock`. Each job starts on a fresh hosted runner, pulls its
image from the repository's GitHub container package, and installs the current
checkout in a private environment inside the image. The installer and test
processes run with Docker networking disabled. The host runner still exchanges
source and result artifacts with GitHub.

For a dependency change, dispatch `publish-dev-container.yml` on the proposed
branch with `ci-cpu=true`. The publisher resolves the core and coverage profiles,
records their exact installed distributions, and checks them with networking
disabled. Each `ci-image-lock-<profile>-py<version>` artifact contains a lock row
with the published registry digest and the hash-verified OCI manifest digest
from an actual offline export. Copy those four rows into the lock file, provision
and qualify the caches, and validate the PR. An outdated image is rejected when
its dependency manifest differs from the checkout.

The native fermionic migration changes both `pyproject.toml` and the coverage
profile. All four locked images must therefore be rebuilt and qualified before
that PR can merge. A source-only manifest update does not update the immutable
images. The `native-fermion` Ubuntu job independently installs the source and
tests Python 3.10 / PyTorch 2.10 and Python 3.12 / PyTorch 2.14, first without
optional science packages and then with PySCF 2.8 and 2.15 respectively. It runs
on each PR and checks driver import before the real RHF tests. Coverage planning
and execution also require a working PySCF import, so missing optional chemistry
cannot turn those cases into a green run with only skips. These workflow changes
use images rebuilt by workflow run `42582666522`; their complete lock rows are
recorded in `docker/ci/images.lock`. Successful cache qualification and CI on the
updated revision remain merge prerequisites until their evidence is recorded.


## FTQC compiler reference comparisons

The `ftqc_reference` marker selects comparisons against Qualtran 0.7.0 and
Kickmix 0.1.dev0, plus field arithmetic comparisons using galois 0.4.11.
These packages are test dependencies only. Qualtran
supplies independent source gate graphs and resource models. Kickmix runs the
emitted KMX stream in an independent simulator. The compiler and its native
tests retain their usual dependencies. The required hosted comparison job
installs the pinned releases from PyPI on Python 3.12 and checks that both
reference modules import before running the marked tests. Qualtran's published wheel
metadata declares Cirq and NumPy; Kickmix declares NumPy.

To run the comparison job locally with Python 3.12:

```bash
python -m pip install -e '.[dev]'
python tools/architecture/check_dependency_policy.py --print-test-environment ftqc-reference > /tmp/fq-ftqc-reference.txt
python -m pip install -r /tmp/fq-ftqc-reference.txt
python tools/architecture/check_dependency_policy.py --print-test-environment ftqc-reference-tensor > /tmp/fq-tensor-reference.txt
python -m pip install --no-deps --target ../ftqc-reference-env/tensor-reference-deps -r /tmp/fq-tensor-reference.txt
python -m pytest -m ftqc_reference -q
```

The tensor diagonal, column and rank-reduction comparisons require their original
Quimb 1.15.0 source. Their module-scoped fixture loads that isolated target and
restores the prior Quimb modules afterward. Qualtran comparisons retain Quimb
1.11.2. CI prepares both releases once in the shared reference artifact.

The reference objects stay in test functions and helpers. Retiring either
dependency requires replacing its corresponding source graph or execution
checks with an independent oracle.

## CPU runner routing and reliability

Trusted same-repository PRs run distributed and coverage suites on the
self-hosted CPU pool. Core compatibility and Python 3.12 unit tests retain the
existing A800 CPU pool. Runtime keeps its first 32 heavier LPT partitions on
that pool and assigns the remaining 96 to distinct, positively qualified BW1100
registrations, twelve per host. The recorded 126 successful slot qualifications
bind all four locked profiles; newly returning or unqualified slots are not
added by a broad pool label. Each matrix leg has a run-specific concurrency group. Source preparation uses the
generic CPU pool. Pre-commit and fork PRs use GitHub-hosted runners.

The images in `docker/ci/images.lock` pin both the registry manifest digest and
the OCI manifest digest in its offline archive. **Prewarm locked CPU environments** verifies both A800
hosts by default. Its explicitly requested `export-bundle` mode pulls the exact
images on one hosted runner and exports a checksummed offline archive. Registry
credentials stay in a temporary config on that hosted runner. The export uses
one of the same eight global hosted concurrency groups.

An administrator provisions that archive over the runner management connection,
then runs qualification. This separates image lifecycle management from PR test
execution: neither qualification nor core/runtime tests download image archives,
log in to registries, or pull images. Missing caches fail with an explicit
provisioning error. Docker archives do not preserve registry manifest references,
so the launcher accepts the exact archive manifest digest pinned beside the
registry manifest digest; a
mutable cache tag alone is never sufficient. The archive manifest is read and hash-verified from the OCI index, independently
of the Docker image store's local ID display. Qualification checks dependencies,
CPU-only PyTorch, and the absence of optional frameworks from core with networking
disabled.

For a new lock or replacement A800 host:

1. Request an offline export:
   `gh workflow run prewarm-ci-cpu.yml --ref <branch> -f export-bundle=true`.
   Record its run ID and the `locked-cpu-images` artifact SHA-256 from the API.
2. Download the artifact on the provisioning workstation with
   `gh run download <run-id> -n locked-cpu-images -D <bundle-directory>`.
   Verify the downloaded archive files against `SHA256SUMS`. When downloading the
   artifact ZIP directly, also verify its digest against the API artifact digest.
3. Transfer the bundle once through the SSH management connection, then use the
   existing trusted internal SSH connection to distribute it to the other A800
   host. Use private temporary directories. On each host, run
   `sha256sum --check SHA256SUMS`, then
   `timeout --kill-after=15s 300s docker load --input images.tar.gz`.
   Remove only that provisioning directory after a successful import. GitHub
   credentials must not be copied to the hosts.
4. Run `gh workflow run prewarm-ci-cpu.yml --ref <branch>` without export mode,
   and require both host qualification jobs to succeed before rerunning CPU CI.

The lock's archive manifest digests must match the export metadata before changing CPU routes.
Keep the A800 CPU routing label off an unqualified replacement host. Lock changes
also trigger qualification on trusted PRs. Coverage retains its already
provisioned general CPU pool and the same locked environment. Test processes
remain isolated and resource-budgeted.

Online CPU installation first uses `FQ_CPU_WHEEL_CACHE`, or the provisioned
`/opt/flagquantum-runners/tools/public-wheels` directory when unset. Each private
environment resolves compatible wheel bytes rather than reusing another job's
installed packages. The isolated-Python action creates a private build directory
under `RUNNER_TEMP` and exports it as `TMPDIR` for its own subprocesses and later
job steps. Pip and native compiler scratch files therefore use the runner job
volume even when the host system temporary volume is full. Directory creation
failure stops setup; it does not fall back to shared `/tmp`. The runner owns
end-of-job cleanup. This does not remove other jobs' files or change persistent
runner services. Missing Torch wheels retain the
bounded mirror and official-index fallback. Self-hosted pip requests use a
60-second socket timeout and at most two retries within the unchanged job limit.
Supply-chain dependency installation selects the Aliyun mirror on self-hosted
runners with the same availability check and official-index fallback. This
job-specific selection avoids the repository-wide index variable, which may
deliberately select official PyPI for other jobs. Vulnerability queries still
contact PyPI directly. The 20-minute job limit, installed-environment
audit, Bandit analysis, SBOM generation, and SBOM validation remain required.

Source cache repair verifies Git objects and the exact workflow commit before
any tests run; an incomplete cache falls back to the full source artifact. No
tests or required checks are removed.

SDK jobs that install dependencies online (JAX, Cirq, Azure, Braket, PennyLane, and Qiskit)
use hosted Linux runners with 30-minute job limits. They do not depend on the
two preinstalled SDK slots, and external download failures do not occupy the
CPU suite pool. Move an SDK suite into that pool only after a locked image or
verified complete wheel closure passes the same dependency and test checks.
Qiskit retains its verified wheel preparation path on hosted runners: live
metadata discovery can time out even when wheel bytes are cached locally.
Triton retains its MC550 pool.

Contributor workflow: open or update an internal PR, then inspect its CI run.
Expected behavior: source preparation starts independently of coverage; ready
core, runtime, coverage, and distributed matrix legs can use available CPU runners; every existing required
check still has to pass. For acceptance, compare source queue time, suite wall
time, and infrastructure failures across runs. Runner busy counts alone are
not evidence of CPU efficiency or test reliability.

Job-level result aggregators use `!cancelled()` so failed dependencies still
reach the required gate, while a superseded PR run releases its workflow slot
instead of scheduling `always()` aggregators after cancellation. Step-level
resource reports remain available on failure.

The required `CI complete` gate is the exception: it always runs with a
two-minute limit and rejects failed, skipped, or cancelled selected dependencies.
It accepts only planned skips and has no shared hosted concurrency bucket. It must
never become a skipped required check when a run is cancelled.

Network-dependent SDK jobs share hosted groups 1, 2, 4, and 7. Fork PR runtime,
Python 3.12 unit tests, and Python compatibility checks use hosted groups 3, 5,
and 6 respectively. Trusted core/runtime jobs use independent self-hosted groups.
For full CI, the `quality`, style, provenance, and evidence-origin jobs use
shared groups 0 through 3. For ordinary PRs, each of these four jobs has a
dedicated concurrency group so scheduled regressions and full PR matrices
cannot hold those slots. Linux package jobs use shared groups 4/5, Windows and
macOS builds use groups 3/5, and development containers use groups 6/7.

CI and GPU artifact uploads retry a transient service failure at most twice,
within a six-minute upload step budget. Each retry replaces only that job
artifact, including any partial upload. Persistent failure still fails the job;
tests are not automatically retried. Job/matrix-unique names prevent one job
from replacing another job artifact.


### Filling the existing CPU allocation

The `coverage-plan` job collects the original marker selection once on the large
qualified BW1100 pool, then assigns file batches of at most 16 tests by estimated
duration to at most 128 nonempty shards.
Trusted PRs and manual runs use the admitted self-hosted pools; fork jobs use the
existing bounded hosted buckets. Each selected node appears exactly once in the
plan. Coverage data stays under the runner temporary directory, outside the
source tree copied by mutation tests. Shards verify the source SHA and content digest before running their explicit
node list. Keeping bounded file batches together avoids full-repository collection on every
worker while allowing a large test module to use several runners. The final coverage gate requires exactly the planned number of valid
SQLite inputs; failed or missing shards remain failures.

Python 3.12 coverage shards use coverage.py's `sysmon` core. In the locked
coverage image (coverage.py 7.17.2), the same 62 one-/two-qubit synthesis tests
recorded identical executed-line sets with `ctrace` and `sysmon`: 1,064 measured
files and 11,577 executed lines. This changes line-event collection, not the
selected tests, source scope, exclusions, or coverage floors. The configuration
does not request branch coverage or dynamic contexts. Older interpreter and SDK
lanes retain their own coverage configuration.

PR coverage excludes `slow`, including full-matrix pull requests. The original
50-iteration induced-color and 100-iteration minimum-coloring Notebook
acceptances carry that marker; their problem sizes, optimizer budgets and
complete numerical assertions are retained.
PR coverage keeps the two nonzero-parameter complete-state Circuit comparisons,
bit-order and phase checks, model constraints, sampling and rejection tests. A
two-iteration optimizer orchestration check uses an explicit probability-reader
test double; it is not evidence of a complete quantum optimization run.

Run the original-size acceptances explicitly with:

```sh
python -m pytest tests/integration/test_synthesis_induced_color_notebook.py \
  tests/integration/test_synthesis_min_coloring_notebook.py -m slow -q
```

The `nightly` tier and manual dispatch of `ci.yml` include these full tests. PR
shards retain a 60-minute budget. In a manual or scheduled full-acceptance plan
only shards containing these two tests receive 120 minutes and separate slots;
a one-shard plan sums the two finite budgets. These are scheduling limits, not
measured completion times. No coverage floor or numerical tolerance is lowered.

The offline action measures the runner service before entering Docker. Containers
inherit that CPU and memory budget and receive explicit CPU, memory, and affinity
limits, including on shared Docker daemons. Recognized MC550, BW1100, and A800 CPU
slot services use their own finite quota without reserving half of it again.
No runner service quota or host allocation is increased.

Resource artifacts include `test-usage.json`, which records pytest wall time,
process CPU seconds including xdist children, and utilization relative to the
assigned CI CPU quota. Whole-host CPU percentage is a different denominator:
BW1100's existing CI slots account for about 16.7% of its logical CPUs and MC550's
for about 40%. Idle time after the runnable test backlog drains is expected;
runner occupancy alone does not prove improved throughput. Compare elapsed test
time, CPU usage, queueing, and the unchanged correctness gates together.


Container lifecycle is part of checkout isolation. The Python wrapper retains the
container CID and removes that exact container when the command exits or receives
cancellation, preserving the command's failure status. Before a reused self-hosted
runner restores source, its verified source bootstrap removes previous locked CI
containers only when both `RUNNER_NAME` and the mounted workspace match this
exclusive registration. Containers belonging to another registration or workspace
are left alone. This startup check also handles a hard-killed wrapper and legacy
jobs that did not install an exit trap. Cleanup failures stop checkout rather than
allowing an older test process to keep writing the new source tree.


Coverage plan and result downloads use one bounded transport retry. Attempts
stage in separate runner-temporary directories, so partial files from a failed
transfer cannot enter the successful plan or coverage input set. Digest errors
and a persistent transport failure still stop the job.

### Cold dependency-bound source caches

The dependency-bound jobs first reuse the incremental source artifact. When a
self-hosted cache is incomplete, they try one 180-second HTTP/1.1 Git fetch of
the exact workflow commit before the existing bounded API repair and full
artifact fallback. The fetched commit ID and complete object closure must match;
checkout still verifies `GITHUB_SHA`. This avoids the slow Actions blob-storage
route when Git transport succeeds, without bypassing source identity checks or
changing the 30-minute dependency-bound job limit.


## Test partition elapsed-time target

Coverage, Runtime and unit partitions aim to complete their entire job within
ten minutes while retaining the complete original selections. See the
[critical-path implementation and evidence](migration/ci-partition-critical-path.md).
The actual CI job durations determine acceptance; local replay, extra fan-out
and a green correctness gate alone do not establish this performance target.
Heavy cases use one active test worker within their existing CPU share. No
original workload, assertion, coverage threshold or safety timeout is reduced.


Runtime CI partitions use `python tools/ci/ci_tier.py pr-runtime --shard-count 128
--shard-index 0 --plan-shard` (on one shell line). This collects the original
marker/shard selection once, verifies its source-bound node manifest, then
executes only that list. Collection and execution reports remain separate;
sole measured-heavy cases use the existing CPU admission owner's exclusive
profile. Normal local tier commands keep their existing behavior. See the
[critical-path implementation record](migration/ci-partition-critical-path.md)
for evidence preservation and the pending full-job timing objective.


### Read-only qualification of additional CPU slots

The default prewarm run still targets the two A800 hosts. Before broadening any
core or Runtime routing, qualify the exact existing CPU runner registrations:

```bash
gh workflow run prewarm-ci-cpu.yml --ref <verified-branch> \
  -f export-bundle=false \
  -f 'runner-labels=["fq-bw1100-10-cpu02-validation"]'
```

Use the unique CPU labels from the current runner inventory and omit offline
registrations. Selectors keep independent concurrency groups without a global
self-hosted matrix cap. MC550 host labels select a representative slot; they do not identify a specific
registration. A host-wide success does not certify another user or daemon's cache; qualify each registration that will receive the new profile. The probe
retains the same four locked images, digest checks, dependency and CPU-only
checks, core optional-framework absence, `--pull never` and `--network none`.
It does not install, import or download images, change quotas, restart services
or alter runner labels. Missing profiles remain failures requiring the existing
administrator provisioning process. Route changes require positive qualification
of their actual recipient slots; they are separate from this read-only probe.
The trusted same-repository guard and hosted PR fallback remain in effect for
test workflows, and fork PRs cannot reach qualification on a self-hosted runner.


### Avoiding idle Runtime capacity and audit setup exhaustion

Coverage has a collection dependency: its 128 matrix jobs are created only after
the complete source-bound plan is published. A measured snapshot grew from about
35 active jobs to 208 after this dependency completed; 35 is not a repository-wide
self-hosted concurrency limit. Runtime previously queued all 128 partitions on
sixteen A800 registrations while the larger general CPU pool became idle again.

The [per-registration cache record](migration/ci-cpu-cache-qualification.json)
binds successful read-only probes to their workflow source and the current image
lock. Runtime's 92 fixed recipients are selected only from that record. Six formerly offline fixed selections use the existing A800 pool, keeping Core's dedicated slots separate;
o runner labels, services, CPU quotas or memory quotas change. Replay of the
original 14,260-case inventory with the existing weights keeps all thirty actual
sole-heavy Runtime selections inside the reserved first 32 A800 partitions.
Shard count, LPT mapping, original marker selection, once-only rank probes and
actual resource admission remain unchanged. The recorded ordinary serial work
estimate is at most 267.4877 seconds; this is scheduling evidence, not a measured
job-time acceptance claim. Future timing changes require the same observed checks.

The security job runs on a hosted Ubuntu runner in hosted concurrency bucket 2.
The previous self-hosted run spent approximately nineteen minutes restoring
source and installing a fresh audit environment, then exhausted the existing
twenty-minute job limit about one minute after starting `pip-audit`. Moving that
network-bound setup retains the fresh environment, complete installed-dependency
snapshot, strict no-resolver audit, request timeout, eight-minute audit-step limit,
twenty-minute job budget, Bandit and SBOM validation. No dependency, vulnerability,
scientific case or failed outcome is filtered out.

## Coverage input transport

Coverage aggregation downloads all original shard databases with host
`python3 -I tools/ci/ci_coverage_artifacts.py`. The host performs network I/O;
the locked offline Python environment still runs SQLite checks, coverage combine,
XML generation and the unchanged coverage policy. The downloader starts at most
eight requests, retries transient failures at most twice within its deadline,
and requires the exact run/head/source/index set, API SHA-256 and one safe regular
ZIP member per shard. It publishes a fresh complete directory atomically and
refuses partial, expired, duplicate, different-source or corrupted inputs.
The workflow grants only read-only actions access for that transport step.

Use `python3 -I tools/ci/ci_coverage_artifacts.py --help` to inspect the command
without downloading data. Run `python -m pytest tests/unit/test_ci_coverage_artifacts.py -q` to exercise concurrency, refusal, retry and credential handling locally.
The original #1360 aggregation failure remains recorded; a passing test shard is
not a passing coverage policy or whole-workflow qualification.

Source-artifact downloads before checkout also have explicit bounds: one minute
for incremental inputs, two for full inputs, and one independent two-minute
retry. Only successful retries are promoted to the canonical directory; first
attempts remain separate. Existing Git source-identity, object-closure and complete
checkout checks still gate every test. Standard YAML anchors reuse identical
step definitions. The existing serial BW recipient for invalid embedding angles
moves to the qualified BW2 cpu16 service after BW14 cpu16 became unavailable;
the four-CPU/24-GiB admission and complete workload remain unchanged.

The integrated FTQC release wheels measured on manylinux and macOS are about
6.9 MB and 6.8 MB respectively. Distribution inspection enforces compressed-size
budgets of 10,000,000 bytes
for wheels and 8,000,000 bytes for source archives. It reports actual sizes,
budgets and the five largest uncompressed members for growth review, while
continuing to reject repository-only content and bundled PyTorch libraries.
Locked CPU image reuse compares installation requirements and build settings.
License metadata and package resource declarations come from the checkout's
editable installation and do not require a new dependency image.

The `ftqc-reference` matrix runs the tests carrying `ftqc_reference` that do not
also require external Graphviz across 32 deterministic partitions on the
trusted CPU pool. Each partition has a 90-minute limit and records line
coverage. The six drawer browser files run as one separate minimal-environment
producer, and `graphviz_render` runs in six further shards with the pinned
external binary. This keeps Chrome, SVG rendering and their assets out of every
reference partition while bounding each renderer job below ten minutes.
Reference jobs cache pip/npm download bytes by dependency configuration and
frozen source archives by source inventory. Isolated source-tool installations
also reuse pip download bytes with pinned requirements and separate target
directories. They still create private Python
environments, install dependencies, run pip consistency checks, and verify
source contents. Resource and per-test timing reports are retained for seven
days, including failed runs. These caches reduce repeated setup work while the
trusted CPU pool determines reference concurrency. Increasing the shard count
still requires measuring the added setup overhead before changing capacity.
Reference coverage also uses the Python 3.12 sysmon core. A Linux distillation
reference witness recorded identical executed-line sets under ctrace and
sysmon, across 2,413 measured files and 8,547 executed lines. Its pytest
execution took 6.76 seconds with ctrace and 4.12 seconds with sysmon. This
single-case measurement does not establish a full-suite speedup.
Run the render tier locally with `python tools/ci/ci_tier.py pr-graphviz` or
`python -m pytest -m graphviz_render -q` once the rendering dependencies and
frozen sources are available. The tier covers SVG and notebook rendering.
It provides no hardware behavior or scalability claims.

Each reference partition invokes `python tools/ci/ci_tier.py pr-ftqc-reference`
with `--plan-shard`, its shard count and index. The `ftqc-reference-plan` job
collects the complete marker selection once and publishes all 32 manifests.
Each executor verifies the manifest source SHA, shard coordinates, node count
and content hash before collecting only its selected node IDs. This preserves
the existing duration-balanced assignments while avoiding 32 full repository
collections. Collection failures and original test outcomes remain failures.
The planner starts after source publication, concurrently with native coverage
planning. Its artifact is mandatory for every reference partition and the
final CI gate. The full-pipeline latency reduction must be measured in CI.
The coverage gate requires every native and reference partition to succeed and
verifies their complete artifact inventory before combining measurements.
The default native selection is
`python -m pytest -m "(smoke or unit) and not ftqc_reference and not graphviz_render" -q`.

Set `FLAGQUANTUM_CHROME` to a local Chrome executable to run the offline drawer browser integration tests.

### PR, full-suite and scheduled validation

| Trigger | Validation |
| --- | --- |
| Ordinary pull request | Source hygiene, package and smoke checks, affected CPU tests, and affected SDK, distributed, or GPU jobs. Prose changes use source and style checks. |
| Push to `main` | Installed-wheel smoke in `main-smoke.yml`. |
| Daily on `main` | The CPU nightly workflow runs the complete CPU-safe tier, including slow tests. CI additionally runs the Python 3.12 unit, Runtime, distributed CPU, native chemistry and package jobs. Monday's weekly CI includes those jobs. |
| Weekly on `main` | The complete CI matrix adds Python and dependency bounds, SDKs, reference tests, coverage, and platform wheels. The scheduled hardware workflows exercise single- and two-GPU gates, the configured multi-node route, and the FlagOS CUDA and Ascend lanes. |

The PR planner reads the complete base-to-head change list, including both
paths of renames. It selects changed CPU test files plus smoke and domain
contracts for `pr-focused-tests`. A local JAX executor change selects the
simulation route and execution-plan contracts, the JAX SDK check, and the
applicable GPU gate. The CPU test files are balanced into at most five jobs using the existing
pytest duration hints.

Ordinary PRs have a budget of 50 executing jobs. The CI workflow uses at most
25, with the other slots reserved for GPU orchestration and bounded failover,
OpenFermion, and installed-wheel smoke. Shared IR or public entry-point changes,
unknown scope, CI and dependency infrastructure, and plans that require a larger
validation matrix select the complete CI graph. Selected failures still fail
`CI complete`. Label a PR `ci:run-full-test-suite` for explicit full validation
or `gpu` to request the GPU gate. Label changes replan the current revision.

Trusted same-repository PRs use the qualified shared pool and pinned coverage
image for affected CPU tests supported by that environment, JAX and distributed
CPU regressions. The broader `flagquantum-cpu-general` pool serves affected test
files that need extra SDKs and both result aggregators. Fork source planning
and publication use hosted runners, and approved fork revisions can use the
self-hosted affected CPU pools. The Ubuntu package build retains its hosted
baseline.

Ordinary PRs build the Linux wheel and run its clean-environment smoke test on
the same Ubuntu 22.04 job, in the source and fast-check concurrency group. This
keeps the wheel smoke out of the bulk manylinux and compatibility queue. Daily
and weekly validation retain the separate installed-wheel ABI matrix and sdist
cold-install checks.

The ordinary-job performance target is a 10-minute P95 from job start to
completion, including setup and report upload. Check that target in Actions,
with queue time and total PR feedback time measured separately. Failure
timeouts remain separate from this performance objective. Manual dispatch still
supports full compatibility validation and dedicated hardware campaigns.

The local GPU workflow evaluates changed paths for PRs and publishes one pair
of verified source packs. Dispatched workers download those packs from the
publisher's exact run and attempt. They still verify the artifact digest and
the required source commit. Standalone hardware dispatches publish their own
source. The three-minute hardware admission window starts when the GPU job
appears. Exhausting the worker startup deadline does not trigger another
attempt on a different GPU pool.

### Bounded recovery during selected jobs

Reference artifact downloads retain the nine-minute total deadline and at most
two retries. Each curl attempt uses HTTP/1.1 and at most three minutes so a stalled
connection cannot consume the entire retry budget. Subsequent attempts refresh
the signed location and resume the staged bytes. Transient location lookup errors
also retry within the same deadline. The existing run identity, archive digest,
host cache locking, private installation and complete test selections still apply.

The local one- and two-GPU gates poll occupancy every fifteen seconds for up to
five minutes before failing resource admission. They retain the shared accelerator
concurrency group and the existing job limits; waiting consumes that job budget.
Device queries and malformed responses still fail immediately. This wait does
not reserve devices against workloads launched outside the CI concurrency group;
the existing performance occupancy checks remain required.

Contributor workflow: update a runtime PR and inspect its Local GPU Gate and
reference jobs. A briefly occupied GPU can become available without rerunning the
job, and a transient artifact connection can resume without restarting tests.
Persistent contention, failed downloads and failed tests still block the gate.
Run the transport and admission checks locally without GPU hardware or downloads:

```sh
python -m pytest tests/unit/test_ci_reference_environment.py \
  tests/unit/test_hardware_lane_policy.py -q
```

### FlagCICD pool qualification and efficiency measurements

The 2026-12-10 platform inventory contains sixteen R300 CPU scale sets,

given by `flagcicd-r300-cpu01` through `flagcicd-r300-cpu16`. Each has
minimum zero and maximum two runners, with a 4-core/16-GB CPU allocation.
Registration count is not physical host count or guaranteed available capacity.
The obsolete `flagcicd-r300-cpu115` route is not in that inventory.

Run the locked-container canary against a branch before promoting its routing:

```bash
gh workflow run flagcicd-qualification.yml --ref BRANCH
gh run list --workflow flagcicd-qualification.yml --branch BRANCH
```

This manual workflow tests three existing pools with at most two simultaneous
jobs. It resolves Core Python 3.12 from `docker/ci/images.lock`, uses the job
`container:` mechanism, installs the checkout without dependency resolution,
requires the native CPU extension, and executes circuit, backend and smoke
regressions. It retains the dependency lock, cgroup budget and JUnit report.
Registry pull, container startup or compiler failures are qualification failures;
none qualifies a pool merely because its runner is online. Existing required
PR routes remain unchanged until this real workload passes. The broader
`r300-validation.yml` diagnostic remains manual and limits inventory concurrency
to four jobs.

A new `flagquantum-cuda-1gpu` pool was created with the platform's K8s-specific
A100 single-card/16-core/64-GB specification, minimum zero and maximum one.
The platform reported `error` immediately after creation and supplied no
instance history. This pool is not qualified and is not a required PR route.
After revisiting the settings page on the same day, its status changed to
online without a configuration change. The earlier error's cause remains unknown.
An online scale set does not prove successful GPU allocation or computation.
K8s mode requires job `container:` for accelerator allocation; the existing
nested Docker CPU action must not be reused as a GPU allocation mechanism.
The R300 canary run 48501729898 failed in the platform custom container hook
before checkout, followed by a null `jobPod` error during artifact cleanup.
Pod events and controller logs are needed to identify the underlying startup
failure; the job log alone cannot establish a registry or quota cause.

Runner redundancy requires qualified capacity and explicit routing. Prefer two
instances on separate hosts or clusters; two scale-set names do not establish
separate failure domains. A pool maximum is a concurrency ceiling, not reserved
capacity. GitHub `runs-on` label arrays are conjunctions, not fallback lists.
Use a supported common capability label or an explicit dispatch route only after
both destinations pass the same functional workload. Keep performance baselines
tied to their declared hardware.

Bound queue admission separately from running-job timeouts. A job timeout does
not provide a runner queue deadline. A platform controller or independently
running watchdog must detect stalled admission and route a bounded infrastructure
retry to a qualified alternate. Retain both attempts and never retry numerical
assertions into a passing result. Required checks must confirm actual successful
test execution; unavailable hardware is not a passing test.

Promote accelerator pools only after a vendor-matched immutable image passes
exact device-count checks, native complex arithmetic and gradients, FlagQuantum
circuit execution and, for multi-card lanes, the actual collective/sharded tests.
A100 CUDA evidence does not qualify MXC550, DCU, Ascend, MThreads, Kunlun,
Enflame or Iluvatar. Ascend 910C evidence does not qualify the offered 910B.
Keep unqualified vendor tests manual and outside required checks. Do not add
nightly matrices for unavailable devices or claim support based on catalog entries.

Compare the same workload tier, interpreter and hardware when assessing speed:

```bash
gh api repos/flagos-ai/FlagQuantum/actions/runs/RUN_ID/jobs --paginate --slurp > jobs.json
python tools/ci/ci_run_metrics.py jobs.json
```

The report retains failures, counts incomplete jobs, and ranks completed job
runtime. Summed job seconds describe aggregate execution cost, not PR wall time.
The API lacks job enqueue timestamps: subtracting workflow creation from job
start includes dependency and concurrency waits and must not be presented as
runner queue time. Use step timings and platform instance history to distinguish
image/source/dependency transfer from execution. Keep cold and warm runs separate.
A full infrastructure PR intentionally runs more checks than a normal path-selected
PR; comparing their totals is not an efficiency benchmark.

Integration owns image refresh, pool qualification and routing changes. Update
immutable image locks through the existing image publication workflow, canary the
new revision, and retain the previous lock for rollback. If qualification fails,
retain current routing and the failing evidence instead of widening the pool or
skipping scientific checks. Review failed scheduled runs and requalify whenever
the runner image, driver, framework, resource specification or image lock changes.

### Bounded parallel FlagCICD campaigns

The provisioned inventory now also includes these minimum-zero, maximum-one
K8s scale sets (maximums are ceilings, not reserved capacity):

| Capability | Primary | Alternate | Allocation per instance |
| --- | --- | --- | --- |
| Single CUDA GPU | flagquantum-cuda-1gpu | flagquantum-cuda-1gpu-b | A100, 16 CPU cores, 64 GB host RAM |
| Two CUDA GPUs | flagquantum-cuda-2gpu | flagquantum-cuda-2gpu-b | 2 A100, 32 CPU cores, 128 GB host RAM |
| CPU build | flagquantum-cpu-build-a | flagquantum-cpu-build-b | R300 zero-card 16-core/64-GB; NVIDIA zero-card 8-core/32-GB |

The settings UI does not expose node affinity, zones or cluster placement.
Separate names therefore do not certify independent physical failure domains.

Run the branch campaign with:

```bash
gh workflow run flagcicd-qualification.yml --ref BRANCH -f mode=campaign
```

A hosted controller dispatches eight CPU partitions to cpu01 through cpu08,
with cpu09 through cpu16 as their respective alternates. Single-card and
two-card CUDA functional lanes run independently, giving ten concurrent work
requests without sharing the existing A800 performance reservation. Each lane
allows two attempts. An attempt that has not entered scientific testing after
seven minutes is cancelled; the controller confirms cancellation before
submitting its alternate. A scientific failure is terminal. Completed run links
and outcomes are retained in runner-attempts artifacts. Every attempt uses the
controller's exact source revision, even if its branch advances later.

Campaign 48508271142 actually dispatched ten workers, cancelled all ten after
the admission deadline, and submitted ten alternate attempts. The primary
container attempts did not reach scientific execution. R300 job 149020237985
again reported the custom container hook failure and null jobPod cleanup error.
The native CPU route reuses prepare-r300-cpu, isolated-python and
install-cpu-torch to avoid depending on that broken container hook. This route
resolves the existing dependency policy at runtime and must not be described
as a locked or offline environment. GPU allocation continues to require the
platform container mechanism and remains unqualified until its actual tests pass.

The independent runner-queue-guard workflow scans ordinary CI and Local GPU
Gate for ready self-hosted jobs queued longer than fifteen minutes and cancels
the affected run with diagnostics. It does not mark tests as passed or replay
numerical failures. The five-minute GitHub schedule is a backstop and can itself
be delayed; it only becomes scheduled after merging to the default branch.
Use the bounded campaign controller when a precise admission deadline and
automatic alternate dispatch are required. Existing required routes remain
unpromoted until workload qualification passes.

Campaign 48508271142 subsequently completed with failure after both bounded
attempts for every lane. Its artifact 16387225082 retains ten lane histories.
No lane reached scientific execution in that container campaign. The native
CPU runs 48510311738 (new build-a pool) and 48510958157 (existing cpu01 pool)
both acquired runners and passed checkout, signed system package setup and
isolated Python creation, then entered CPU PyTorch installation. This evidence
supersedes UI-only error labels as proof of whether those CPU pools can acquire
a runner, but does not yet qualify their scientific workload.

Worker dispatch now goes directly to its scale set; no serialized hosted
planning job runs ahead of every worker. The controller validates its selected
pool inventory. Workers run only for explicit worker dispatches. Seven minutes
limits runner/container admission up to the first source-preparation step;
checkout, package setup and scientific execution have separate bounded budgets.
The independent queue backstop also scans manual qualification runs.
