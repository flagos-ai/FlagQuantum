# FlagQuantum MPS CUDA IPC control-readiness wait A/B

Validation date: 2026-12-26 UTC

## Result summary

This directory records a pure-forward development A/B for the change that
replaces fixed CUDA IPC control-plane polling sleeps with a bounded socket
readiness wait.

The baseline is commit `ccf54535f51508b225eebb96c6908ee531cb92cc`. The patched
tree is commit `0b09bf574143d4c09927a5dc8f5a957f44216a36`, whose parent is the
baseline commit. Both trees were packaged independently and measured on
authorized NVIDIA A800-SXM4-80GB hosts.

The same benchmark manifest and pure-forward workload were used on one rank,
eight ranks on one host, and sixteen ranks across two hosts. The patched tree
showed no material single-rank change, a 1.0794x speedup in the mean of two
eight-rank median measurements, and a 1.0075x speedup in the mean of two
sixteen-rank median measurements.

These are development-level comparisons between two FlagQuantum trees. They
are not cuQuantum comparisons, formal release evidence, or certified scaling
results. The eight-rank patched samples have 8.8% to 9.5% coefficients of
variation, and the sixteen-rank result is only 0.74% lower in latency.

## Controlled result

The benchmark ran `benchmarks/mps_forward_strong_scaling.py` with the
`cuda-ipc` transport, `torch.complex64`, a 64-MiB maximum tensor size, two
one-MiB receive slots, two warmups, and eleven measured iterations. The timing
value in each artifact is the slowest rank's synchronized complete pure-forward
time. The table reports the median of those eleven values for each repeated
run, then the arithmetic mean of the two repeated-run medians for eight and
sixteen ranks.

| Ranks | Baseline median mean | Patched median mean | Latency change | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.400496928 s | 0.400455974 s | -0.010% | 1.0001x |
| 8 | 0.192997888 s | 0.178799882 s | -7.357% | 1.0794x |
| 16 | 0.305887590 s | 0.303617856 s | -0.742% | 1.0075x |

The individual eight-rank medians were:

| Run | Baseline | Patched | Speedup |
| --- | ---: | ---: | ---: |
| A | 0.194329519 s | 0.180390868 s | 1.0773x |
| B | 0.191666257 s | 0.177208895 s | 1.0816x |

The individual sixteen-rank medians were:

| Run | Baseline | Patched | Speedup |
| --- | ---: | ---: | ---: |
| A | 0.307563324 s | 0.305605084 s | 1.0064x |
| B | 0.304211857 s | 0.301630629 s | 1.0086x |

Using the single-rank and scaled-rank medians from the same tree as a
descriptive ratio gives 25.94% baseline and 28.00% patched strong-scaling
efficiency at eight ranks, and 8.18% baseline and 8.24% patched efficiency at
sixteen ranks. All four artifacts set `scalability_claim_allowed=false`, so
these ratios are descriptive only and do not satisfy the formal scaling gate.

The coefficients of variation were 0.9% to 1.5% at one rank, 4.3% to 7.1%
baseline and 8.8% to 9.5% patched at eight ranks, and 2.2% to 3.6% at sixteen
ranks. The consistent direction of the two eight-rank runs is encouraging, but
the variance and sample count do not establish a release performance claim.

## Correctness and support

Every baseline and patched artifact reported:

- `correctness.passed=true`
- `validation_blockers=[]`
- `benchmark_evidence_class=non_release_smoke`
- `release_gate_allowed=false`
- `scalability_claim_allowed=false`

The one-rank and eight-rank runs passed all six configured precision cases. The
sixteen-rank runs passed the three cases with at least sixteen rank-owned sites:

| Case | Independent reference | Result at 1 and 8 ranks | Result at 16 ranks |
| --- | --- | --- | --- |
| `tfim-64-d12-c64-s302` | complex128 CPU MPS | passed | passed |
| `ghz-8-d1-c2-s802` | complex128 dense statevector | passed | skipped |
| `brickwork-8-d8-c16-s808` | complex128 dense statevector | passed | skipped |
| `brickwork-12-d8-c64-s1212` | complex128 dense statevector | passed | skipped |
| `ghz-16-d1-c2-s1602` | complex128 dense statevector | passed | passed |
| `brickwork-16-d6-c256-s1616` | complex128 dense statevector | passed | passed |

Each sixteen-rank artifact records the three skipped small circuits with
`reason=world_size_exceeds_rank_owned_sites`. None of the runs reported a failed
precision case. These checks use the benchmark's independent CPU references and
configured per-case tolerances. They are not by themselves the complete P9
accuracy certification required by the long-term goal.

## Patch scope

`CudaIpcSocketControlPlane.wait_readable` waits on socket readability with a
monotonic deadline and preserves the existing fail-closed channel checks. It
does not consume a control frame. Interrupted waits retry, and callers still
poll and validate complete length-prefixed frames.

The bounded wait is used at CUDA IPC backpressure, metadata, acknowledgement,
drain, finish, and exchange-window polling points. A control plane without the
new method retains the previous sleep path. Control-frame tags and wire
encodings are unchanged.

## Environment and provenance

| Item | Value |
| --- | --- |
| Authorized hosts | `jp-a800-171`, `jp-a800-172` |
| GPU | NVIDIA A800-SXM4-80GB, eight per host |
| Python | 3.12.13 |
| PyTorch | 2.13.0+cu130 |
| CUDA | 13.0 |
| Baseline commit | `ccf54535f51508b225eebb96c6908ee531cb92cc` |
| Patched commit | `0b09bf574143d4c09927a5dc8f5a957f44216a36` |
| Baseline source archive SHA-256 | `109eeb478e61170e656754593004b19142f356f5cc53ce50b969879e7a165b69` |
| Patched source archive SHA-256 | `bb074c29e26cac58609706ab1ade58c53f27f9d8789e15dc2fb27815ccb5404d` |
| Remote measurement root | `/tmp/fq-mps-cuda-ipc-event-wait-independent-20261226T153002Z` |
| Benchmark schema | `flagquantum.mps_forward_strong_scaling.artifact.v1` |
| Manifest SHA-256 | `0fd62df7842b2c50f3d48ea44983ef8631c8a5c0a3195315493039ce237f13c7` |

`SOURCE_SHA256` covers all five files changed by the patch. Each hash was
computed from the patched commit embedded in the patched source archive.
`SHA256SUMS` covers the compressed raw JSON, both-node logs, source manifest,
and this report.

An earlier development A/B was built on top of QR work at `56512607`. That
worktree contained unrelated changes and is intentionally not used as the PR
parent baseline. This report uses only the independent parent commit above.

## Raw evidence

Each JSON file preserves per-rank environments, hardware, case definitions,
gate digests, correctness results, synchronization scope, ten-plus-one device
samples, communication counters, and gate flags.

- `baseline-w1` and `patched-w1` are the single-rank runs.
- `baseline-w8-a` and `baseline-w8-b` are the two baseline single-host runs.
- `patched-w8-a` and `patched-w8-b` are the two patched single-host runs.
- `baseline-w16-a`, `baseline-w16-b`, `patched-w16-a`, and `patched-w16-b`
  are the two-node runs. Their logs are split into `node0` and `node1` files.

The benchmark command shape was:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
PYTHONPATH=<package-root> \
<python> -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=8 \
  <package-root>/benchmarks/mps_forward_strong_scaling.py \
  --transport cuda-ipc \
  --output <artifact.json>
```

The sixteen-rank command used `--nnodes=2 --nproc-per-node=8` with one process
launcher per host, a shared master address and port, and matched `--output`
paths inside each host-local source package. The packaged source trees and raw
artifacts preserve the exact executed code and results.

Verify the stored payload from the repository root:

```bash
shasum -a 256 -c \
  artifacts/validation/mps_cuda_ipc_event_wait_a800_20261226/SHA256SUMS
shasum -a 256 -c \
  artifacts/validation/mps_cuda_ipc_event_wait_a800_20261226/SOURCE_SHA256
```

## Local checks and remaining gates

The focused CUDA IPC suite ran 267 passing tests and four failures. All four
failures were in `tests/unit/test_mps_cuda_ipc_bootstrap.py` and were caused by
the local sandbox denying the local socket bind used by
`multiprocessing.Manager` (`PermissionError: [Errno 1] Operation not
permitted`). They were not failures in the patched readiness-wait path.
`git diff --check` and Python compilation of the changed files also passed.

The long-term goal remains open. This change does not provide:

- cuTensorNet `NetworkState` MPS interface alignment;
- an all-pass P9 accuracy certification record;
- a 1.5x geometric-mean speedup over the fastest eligible cuQuantum MPS path;
- a certified performance-regression bound of 5%;
- 70% eight-rank or 60% sixteen-rank certified strong-scaling efficiency;
- 64-rank weak-scaling evidence, which is unavailable on the two eight-GPU
  hosts authorized for this measurement;
- automatic transport, operator, and memory-budget selection.

No claim is made that FlagQuantum MPS leads cuQuantum MPS on arbitrary circuits.
