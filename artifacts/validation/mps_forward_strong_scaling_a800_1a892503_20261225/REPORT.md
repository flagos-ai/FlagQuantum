# FlagQuantum MPS pure-forward current-head evidence

Validation date: 2026-12-25 UTC

Source revision: `1a892503bc99ad54a23288232cfd89a0df9066a0`

This directory records two pure-forward evidence sets for the same source
revision. The first is the fixed-workload strong-scaling series at world sizes
1, 8, and 16. The second is the fixed public eighteen-case single-device
comparison between FlagQuantum MPS and cuTensorNet `26.12.0` MPS. No
reverse-mode, optimizer, or sampling measurement is included.

## Measured configurations

The strong-scaling legs used `benchmarks/mps_forward_strong_scaling.py` with
the frozen manifest `benchmarks/manifests/mps_forward_strong_scaling_v1.json`
and `--transport cuda-ipc`. The runner pins its measured MPS environment to
`FQ_MPS_AUTO=1` and `FQ_TRITON_MPS_QR_RECOVERY=1`.

The single-device cuQuantum comparison used
`benchmarks/mps_cuquantum_forward.py` with the frozen manifest
`benchmarks/manifests/mps_cuquantum_forward_v1.json`, `--profile tuned`, and
`--route-mode auto`. That tuned profile enables `FQ_MPS_AUTO=1`,
`FQ_MPS_SVD_STATS=1`, `FQ_TRITON_MPS_GATE_QR=1`, `FQ_TRITON_MPS_QR=1`,
`FQ_TRITON_MPS_TWO_SITE=1`, and `FQ_MPS_EXACT_ROUTE=auto`.

The two evidence sets use different measured profiles and different hardware
roles. The single-device cuQuantum speedup applies to the tuned profile on the
fixed eighteen-case suite. It does not substitute for the one-rank baseline of
the strong-scaling series.

## Strong-scaling result

The fixed logical workload is `tfim-64-d12-c64-s302` with `torch.complex64`.
It has 64 wires, depth 12, 1524 generated gates, maximum bond dimension 64,
zero truncation cutoff, and seed 302. One logical MPS is sharded across the
ranks with contiguous ownership.

Every world size used the same benchmark driver, manifest, source revision,
and runtime environment. Each measurement used two warmups and eleven
sequential measured forward calls. Each sample is the slowest rank's host-side
duration for one complete forward call, including automatic transport drain
and CUDA synchronization. Strong-scaling efficiency is
`T1 / (world_size * Tworld)`.

| World size | Nodes | Hosts | Median host time | Median device time | Speedup over world 1 | Efficiency | Target | Outcome |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 171 | 0.386773 s | 0.386727 s | 1.000000x | 100.0000% | n/a | Baseline |
| 8 | 1 | 171 | 0.184091 s | 0.184066 s | 2.100995x | 26.2624% | 70% | Not met |
| 16 | 2 | 171 and 172 | 0.310951 s | 0.310924 s | 1.243841x | 7.7740% | 60% | Not met |

The sixteen-rank configuration was 1.6891 times slower than the eight-rank
configuration, a 68.9119% latency increase. Both strong-scaling efficiency
targets remain unmet. The 64-rank weak-scaling target was not measured because
only 16 A800 GPUs across two hosts were available.

Compared with the earlier archived series for revision `e9787af5`, absolute
latency improved at every measured world size. The one-rank median fell from
`0.474203 s` to `0.386773 s` (1.2260x faster), the eight-rank median fell from
`0.208360 s` to `0.184091 s` (1.1318x faster), and the sixteen-rank median fell
from `0.328669 s` to `0.310951 s` (1.0570x faster). Strong-scaling efficiency
moved from 28.4485% to 26.2624% at eight ranks and from 9.0175% to 7.7740% at
sixteen ranks because the one-rank reference improved more than the
distributed legs.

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
record are identical across all three world sizes. Every strong-scaling payload
has an empty `validation_blockers` list.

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
1,256,096 bytes in each direction across 25 messages. No other rank recorded
fallback traffic. The maximum per-rank host median imbalance was 1.0020 at
world size 8 and 1.0010 at world size 16.

At world size 16 each rank recorded 84 local gates and 180 boundary gates. At
world size 8 each rank recorded 180 local gates and 84 boundary gates. This
distribution and the cross-host edge are structural observations about the
measured payloads. They do not establish which component causes the scaling
gap. Candidate causes such as boundary synchronization, host control work,
cross-host transport, and the relatively fast one-rank calculation require
separate profiling before any one can be named as the bottleneck.

## Single-device cuQuantum comparison

Source revision `1a892503bc99ad54a23288232cfd89a0df9066a0` was compared with
cuTensorNet `26.12.0` MPS on one NVIDIA A800-SXM4-80GB on host
`bm-baai-dx-zone1-lc-a800-80g-15-172`, running PyTorch `2.13.0+cu130`,
CUDA `13.0`, and Python `3.12.13`.

The manifest defines 18 fixed public exact-state circuits across `random`,
`brickwork`, `qaoa`, `tfim`, `qft`, and `swap` families with 8, 10, or 12 wires
and caps 16, 32, or 64. The measurement times a complete pure-forward call
including state and operator setup, with two warmups and 31 interleaved
samples per engine. The per-case accuracy gates are fidelity error at most
`1e-5` and squared-norm error at most `1e-4`. Every candidate and every timed
cuQuantum driver must pass independently.

All 18 cases passed for FlagQuantum and the run reported
`timing_complete=true`, `certified_set_complete=true`, and
`single_node_target_met=true`. Against the fastest qualified cuQuantum MPS
driver on each case, FlagQuantum achieved:

| Metric | Result | Target | Outcome |
| --- | ---: | ---: | --- |
| Geometric-mean speedup | 2.7172x | >= 1.5x | Met |
| Minimum per-case speedup | 1.7515x | > 1.0x | Met |
| Maximum per-case speedup | 4.7301x | n/a | n/a |
| Accuracy cases passed | 18/18 | 18/18 | Met |

The fastest qualified driver was `gesvd` on all 18 cases. Driver qualification
was:

| cuQuantum driver | Cases passing accuracy | Fastest qualified on |
| --- | ---: | ---: |
| `gesvd` | 18/18 | 18/18 |
| `gesvdj` | 17/18 | 0/18 |
| `gesvdp` | 0/18 | 0/18 |

`gesvdj` did not qualify on `swap-12-5-64-9812`, where its fidelity error was
`1.0135003947198129e-11` and squared-norm error was
`0.00019080349181066492`. No driver raised an exception. All drivers produced
numerical results.

This comparison is limited to the fixed public exact-state single-device
suite. It does not certify approximate trajectories, arbitrary circuits,
multi-GPU execution, or multi-node scaling.

## Evidence classification and limits

Every raw strong-scaling payload sets `scalability_claim_allowed=false` and
`release_gate_allowed=false`. They retain blockers for an unsigned development
run, the absence of a single-artifact cross-world certification, the missing
single-card cuQuantum comparison inside the strong-scaling runner, the
unmeasured 64-rank weak-scaling run, and remaining manifest coverage. The
sixteen-rank payload also records pending multi-node hardware and transport
certification.

The cuQuantum payload is a single-device measurement. It sets
`scalability_claim_allowed=false`, `release_gate_allowed=false`, and
`arbitrary_circuit_claim_allowed=false`, with blockers
`single_device_measurement` and `no_sharded_multi_device_execution`.

These results are development evidence for the listed fixed workloads. They do
not establish a release certificate, a scalability claim, or performance on
unmeasured circuits, dtypes, hardware, or rank counts. The eight-rank and
sixteen-rank strong-scaling targets are unmet. The 64-rank weak-scaling target
remains unmeasured because 64 GPUs were unavailable.

## Verification and reproduction

Decompress the raw payloads with `gzip -dc FILE.gz`. The checked-in verifier
recomputes the scaling values, validates sharding, rank placement, precision
skips, communication ledgers, fallback placement, and claim flags, and
recomputes the cuQuantum per-case medians, speedups, driver qualification
counts, geometric mean, and minimum speedup:

```bash
python artifacts/validation/mps_forward_strong_scaling_a800_1a892503_20261225/verify.py
```

Its JSON output is recorded in `SUMMARY.json`. Verify the archived evidence
bytes from the repository root:

```bash
shasum -a 256 -c \
  artifacts/validation/mps_forward_strong_scaling_a800_1a892503_20261225/SHA256SUMS
```

`SHA256SUMS` covers every JSON and gzip file in this directory, `REPORT.md`,
`SUMMARY.json`, `SOURCE_SHA256`, and `verify.py`. `SOURCE_SHA256` covers the
ten production, benchmark, manifest, and unit-test files listed in it and
binds them to measured revision `1a892503bc99ad54a23288232cfd89a0df9066a0`.
Later commits on the branch may refactor those files, so verify
`SOURCE_SHA256` in a checkout of that measured revision:

```bash
repo=$PWD
git worktree add /tmp/fq-mps-1a892503 \
  1a892503bc99ad54a23288232cfd89a0df9066a0
(cd /tmp/fq-mps-1a892503 && shasum -a 256 -c \
  "$repo/artifacts/validation/mps_forward_strong_scaling_a800_1a892503_20261225/SOURCE_SHA256")
```

The strong-scaling report aggregator accepts the cuQuantum artifact through
`--cuquantum-input`. When supplied, it rechecks the per-case medians, speedups,
geometric mean, target, and claim flags, records the result under
`single_card_cuquantum`, and removes the
`single_card_cuquantum_comparison_not_integrated` blocker. The report still
sets `scalability_claim_allowed=false` and `release_gate_allowed=false` and
keeps every remaining unmet or unmeasured blocker.

The one-node strong-scaling legs used `torch.distributed.run` with 1 or 8
processes. The two-node leg used eight processes on each of the two hosts with
the same rendezvous and output settings. The runtime environment used Python
3.12.13, PyTorch `2.13.0+cu130`, and CUDA `13.0` on NVIDIA A800-SXM4-80GB
devices. The cuQuantum comparison was archived from the benchmark JSON output.
Its captured standard-output log was empty and is not included.
