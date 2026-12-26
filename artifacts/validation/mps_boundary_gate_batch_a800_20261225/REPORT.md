# FlagQuantum MPS pipelined boundary-gate A/B

Validation date: 2026-12-25 UTC

## Result

This directory records a pure-forward, eight-rank A/B comparison of the
two-phase pipelined boundary-gate exchange on one NVIDIA A800-SXM4-80GB host.
The certified baseline is commit `4ffd493d`. The candidate adds bounded
pipelined exchanges for pairwise-disjoint boundary gates that share a
dependency wave.

The fixed primary workload was `tfim-64-d12-c64-s302` with `torch.complex64`.
Both arms used two warmups and eleven sequential measured forwards. Each sample
is the slowest rank's host-side duration for one complete forward call,
including automatic transport drain and CUDA synchronization. The medians are:

| Arm | Median | Relative to baseline |
| --- | ---: | ---: |
| Baseline `4ffd493d` | 0.285338087 s | 1.000000x |
| Pipelined boundary batch | 0.214195952 s | 1.332136x |

The median latency reduction is 24.9326%. These numbers describe this fixed
eight-rank workload and run. They do not establish a universal speedup or an
independent comparison against cuQuantum.

## Correctness and communication

Both arms passed all six independent high-precision reference cases, with no
skipped precision case. The primary case used an independent CPU MPS
`complex128` reference and the small exact cases used dense `complex128`
statevectors. Candidate and baseline reported identical per-case errors. Their
reported outputs therefore did not drift under the optimization.

Both arms also reported the same communication ledger by rank and field. Every
rank reported zero fallback messages and zero fallback bytes. Boundary traffic
was 24 messages and 1,223,328 bytes on each edge rank, and 48 messages and
2,446,656 bytes on each interior rank. Gate digests matched the manifest and
the baseline.

## Environment

| Item | Value |
| --- | --- |
| Host | `jp-a800-171` |
| GPU | Eight NVIDIA A800-SXM4-80GB GPUs |
| Node count | 1 |
| World size | 8 |
| Python | 3.12.13 |
| PyTorch | 2.13.0+cu130 |
| CUDA | 13.0 |
| Dtype | `torch.complex64` |

The run exported:

```bash
export FQ_MPS_AUTO=1
export FQ_MPS_SVD_STATS=1
export FQ_TRITON_MPS_GATE_QR=1
export FQ_TRITON_MPS_QR=1
export FQ_TRITON_MPS_TWO_SITE=1
export FQ_MPS_EXACT_ROUTE=auto
```

From each source checkout, the benchmark command was:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
PYTHONPATH=. /tmp/fq-mps-cuquantum-venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=8 \
  benchmarks/mps_forward_strong_scaling.py \
  --transport cuda-ipc \
  --output RESULTS.json
```

The raw files are compressed without filename or timestamp metadata. Decompress
them with `gzip -dc FILE.json.gz`.

## Source provenance and verification

`SOURCE_SHA256` records the candidate files that implement this change, its
focused tests, the benchmark driver, and the benchmark manifest. Every listed
hash was checked on `jp-a800-171` against the source tree used for the final
run. The related local and A800 regression run reported 310 passing tests.

From the repository root:

```bash
shasum -a 256 -c \
  artifacts/validation/mps_boundary_gate_batch_a800_20261225/SHA256SUMS
shasum -a 256 -c \
  artifacts/validation/mps_boundary_gate_batch_a800_20261225/SOURCE_SHA256
```

## Limits

Both raw result payloads set `scalability_claim_allowed=false` and
`release_gate_allowed=false`. Their recorded blockers include the missing
cross-world strong-scaling series, the missing 64-rank weak-scaling run, and
the absent single-card cuQuantum comparison in this runner.

This evidence covers only the opt-in pipelined path when all ranks use CUDA IPC,
the maximum bond dimension is known, every routed link can enqueue the bounded
batch without peer backpressure, and batch members are disjoint and share a
dependency wave. Other executions retain the existing gate order and
one-exchange-at-a-time path. This change does not complete the global
operator, transport, and memory planner, sixteen-rank strong scaling, or
sixty-four-rank weak scaling.
