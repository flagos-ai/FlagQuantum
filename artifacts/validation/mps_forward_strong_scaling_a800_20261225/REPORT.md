# FlagQuantum MPS pure-forward strong-scaling measurement

Validation date: 2026-12-25 UTC

## Result

This directory records a pure-forward strong-scaling series for one fixed
logical workload, `tfim-64-d12-c64-s302`, with `torch.complex64`. The workload
has one logical MPS sharded across the ranks. It has 64 wires, depth 12, 1524
generated gates, maximum bond dimension 64, zero truncation cutoff, and seed
302.

All world sizes used the same benchmark driver, manifest, source tree, and
runtime environment. Each measurement used two warmups and eleven sequential
measured forward calls. Each sample is the slowest rank's host-side duration
for one complete forward call, including automatic transport drain and CUDA
synchronization. Strong-scaling efficiency is `T1 / (world_size * Tworld)`.

| World size | Nodes | Hosts | Median | Speedup over world 1 | Efficiency | Target | Outcome |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 171 | 0.474203 s | 1.000000x | 100.0000% | n/a | Baseline |
| 8 | 1 | 171 | 0.208360 s | 2.275878x | 28.4485% | 70% | Not met |
| 16 | 2 | 171 and 172 | 0.328669 s | 1.442796x | 9.0175% | 60% | Not met |

The sixteen-rank configuration was 1.5774 times slower than the eight-rank
configuration, a 57.7408% latency increase. The eight-rank and sixteen-rank
strong-scaling efficiency targets are therefore both unverified as achieved.
The result does not support a claim that the current implementation scales
efficiently. It also does not identify the cause of the low efficiency.

## Correctness and precision

All executed precision cases passed against their independent high-precision
references. World sizes 1 and 8 each passed all six eligible cases, with no
skipped case. World size 16 passed three of six cases and explicitly skipped
the other three because a rank cannot own a site of an 8-wire or 12-wire
circuit when there are 16 ranks:

- `ghz-8-d1-c2-s802`
- `brickwork-8-d8-c16-s808`
- `brickwork-12-d8-c64-s1212`

Each skip records `world_size_exceeds_rank_owned_sites`. The executed primary
case used an independent CPU MPS `complex128` reference. The small exact cases
used dense `complex128` statevectors. Gate digests and the primary workload
record are identical across all three world sizes. Every payload has an empty
`validation_blockers` list.

## Sharding, placement, and communication

Rank ownership is contiguous and covers all 64 wires without overlap. Each
rank owns 64 wires at world size 1, 8 wires at world size 8, and 4 wires at
world size 16. Every payload declares
`distribution_semantics="sharded_across_ranks"`.

Ranks 0 through 7 were placed on `jp-a800-171`. Ranks 8 through 15 were placed
on `jp-a800-172`, with eight ranks per node and one A800-SXM4-80GB per rank.
Same-host neighbor exchanges used CUDA IPC. At world size 16, only the logical
edge between ranks 7 and 8 crossed hosts and used the explicit
`torch.distributed` NCCL fallback.

| World size | Communication ledger, send plus receive | Maximum rank communication | CUDA IPC | Cross-host fallback |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 40 B | 40 B | 0 B | 0 B |
| 8 | 17,585,664 B | 2,512,232 B | 17,585,344 B | 0 B |
| 16 | 33,087,808 B | 2,512,232 B | 30,574,976 B | 2,512,192 B |

At world size 1 the 40-byte ledger is canonicalization traffic. At world size
8 every P2P exchange used CUDA IPC and the fallback count was zero. At world
size 16 the fallback ledger was 657,536 bytes sent and 598,560 bytes received
on each side of the rank 7 to rank 8 edge. The aggregate cross-host payload was
1,256,096 bytes in each direction. No other rank recorded fallback traffic.
The maximum per-rank host median imbalance was 1.0011 at world size 8 and
1.0010 at world size 16.

## Evidence classification and limits

Every raw payload sets `scalability_claim_allowed=false` and
`release_gate_allowed=false`. They retain blockers for an unsigned development
run, the absence of a single-artifact cross-world certification, the missing
single-card cuQuantum comparison, the unmeasured 64-rank weak-scaling run, and
remaining manifest coverage. The sixteen-rank payload also records pending
multi-node hardware and transport certification.

These measurements are development evidence for one fixed primary workload.
They are not a cuQuantum comparison, a release gate, a weak-scaling result, or
evidence about 64 ranks. Only 16 A800 GPUs across two hosts were available, so
the 64-rank weak-scaling target could not be measured. The observations do not
establish which component causes the efficiency gap. Candidate causes such as
fixed small-workload overhead, boundary synchronization, host control work,
cross-host transport, and the relatively fast single-rank calculation require
separate profiling before any can be named as the bottleneck.

## Verification and reproduction

Decompress the raw payloads with `gzip -dc FILE.gz`. The checked-in verifier
recomputes the scaling values and rejects incorrect sharding, incomplete rank
placement, unexpected precision skips, mismatched ledgers, wrong fallback
placement, or inconsistent claim flags:

```bash
python artifacts/validation/mps_forward_strong_scaling_a800_20261225/verify.py
```

Its JSON output is recorded in `SUMMARY.json`. Verify the archived bytes and
the source files used for the measurements from the repository root:

```bash
shasum -a 256 -c \
  artifacts/validation/mps_forward_strong_scaling_a800_20261225/SHA256SUMS
shasum -a 256 -c \
  artifacts/validation/mps_forward_strong_scaling_a800_20261225/SOURCE_SHA256
```

The benchmark entry point is `benchmarks/mps_forward_strong_scaling.py` with
the frozen manifest `benchmarks/manifests/mps_forward_strong_scaling_v1.json`
and `--transport cuda-ipc`. The one-node legs used `torch.distributed.run`
with 1 or 8 processes. The two-node leg used eight processes on each of the
two hosts with the same rendezvous and output settings. The environment used
Python 3.12.13, PyTorch 2.13.0+cu130, and CUDA 13.0.
