# FlagQuantum MPS deferred NCCL 16-GPU A/B evidence

Validation date: 2026-12-25 UTC

Measured revision: `48aff6fe0b28856498887eae7637a9821bb6233a`

This directory records a development A/B measurement of pure-forward MPS
execution on 16 NVIDIA A800 GPUs across two nodes. It does not include
reverse-mode differentiation, an optimizer, or sampling.

## Scope and protocol

All six raw payloads were produced by
`benchmarks/mps_forward_strong_scaling.py` with the frozen manifest
`benchmarks/manifests/mps_forward_strong_scaling_v1.json`. The fixed primary
workload is `tfim-64-d12-c64-s302` with `torch.complex64`, 64 wires, depth 12,
1524 gates, maximum bond dimension 64, zero truncation cutoff, and seed 302.
The runner pinned `FQ_MPS_AUTO=1` and `FQ_TRITON_MPS_QR_RECOVERY=1`.

The 16-rank A/B campaign used the recorded order `A1-B1-B2-A2`. The A legs
used `--transport cuda-ipc`. The B legs used
`--transport cuda-ipc-deferred-nccl`. Both configurations retain CUDA IPC for
same-host exchanges and a `torch.distributed` NCCL fallback across hosts.
The B configuration changes when remote fallback traffic is issued and is
marked `deferred_nccl_transport_is_experimental_opt_in`.

Ranks 0 through 7 ran on `bm-baai-dx-zone1-lc-a800-80g-15-171` (SSH alias
`jp-a800-171`). Ranks 8 through 15 ran on
`bm-baai-dx-zone1-lc-a800-80g-15-172` (SSH alias `jp-a800-172`). Rank
ownership is contiguous and covers all 64 wires without overlap. Each leg used
two warmups and eleven sequential measured forward calls. Each sample is the
slowest rank's synchronized host duration for a complete forward call.

## Timing and A/B result

| Leg | Transport | Host median (s) | Device median (s) | Mean of samples (s) |
| --- | --- | ---: | ---: | ---: |
| `w1` | deferred NCCL opt-in | 0.386379499 | 0.386350708 | 0.386823561 |
| `w8` | deferred NCCL opt-in | 0.199713251 | 0.199683746 | 0.197234495 |
| `A1` | CUDA IPC | 0.313565945 | 0.313538269 | 0.313840612 |
| `A2` | CUDA IPC | 0.306502908 | 0.306476868 | 0.309472737 |
| `B1` | deferred NCCL opt-in | 0.234402597 | 0.234371841 | 0.239887477 |
| `B2` | deferred NCCL opt-in | 0.226815071 | 0.226787201 | 0.231776607 |

The arithmetic mean of the two replicate host medians was `0.310034427 s`
for A and `0.230608834 s` for B. The corresponding mean device medians were
`0.310007568 s` and `0.230579521 s`. The ratio of the mean host medians was
`1.344416957x`. Matched-pair speedups were `1.337723853x` for `A1/B1` and
`1.351333962x` for `A2/B2`.

The eight-rank deferred run had host median `0.199713251 s`, a `1.934671324x`
speedup over the one-rank baseline, and `24.1834%` strong-scaling efficiency.
Its target is 70%, so the target is not met.

The 16-rank CUDA IPC efficiency was `7.7890%`. The 16-rank deferred NCCL
efficiency was `10.4717%`. Its target is 60%, so neither 16-rank configuration
meets the target. Under this fixed workload and run order, deferred NCCL
reduced aggregate latency by about `1.34x` and improved 16-rank efficiency by
about 2.68 percentage points relative to CUDA IPC. This result does not isolate
which internal component accounts for the difference.

The 64-rank weak-scaling target was not measured because only 16 A800 GPUs
were available. No 64-rank efficiency claim is made.

## Correctness and precision

World sizes 1 and 8 each passed all 6 eligible precision cases with no skipped
case. All four 16-rank legs passed 3 of 6 eligible cases. The remaining three
cases were explicitly skipped because 16 ranks cannot each own a site of an
8-wire or 12-wire circuit.

- `ghz-8-d1-c2-s802`
- `brickwork-8-d8-c16-s808`
- `brickwork-12-d8-c64-s1212`

Each skip records `world_size_exceeds_rank_owned_sites`. Failed precision cases
are empty. The primary case uses an independent CPU MPS `complex128` reference,
and the small exact cases use dense `complex128` statevectors. The four
16-rank A/B payloads have identical recorded correctness results.

Every raw payload has `validation_blockers=[]`. Every payload also sets
`scalability_claim_allowed=false`, `release_gate_allowed=false`, and
`distribution_semantics="sharded_across_ranks"`. The B payloads and the one-
and eight-rank payloads retain the experimental deferred-NCCL opt-in blocker.

## Communication ledger

| World size / transport | Send plus receive (B) | Maximum rank (B) | CUDA IPC (B) | Cross-host fallback (B) |
| --- | ---: | ---: | ---: | ---: |
| 1 / deferred NCCL opt-in | 40 | 40 | 0 | 0 |
| 8 / deferred NCCL opt-in | 17,585,664 | 2,512,232 | 17,585,344 | 0 |
| 16 / CUDA IPC | 33,087,808 | 2,512,232 | 30,574,976 | 2,512,192 |
| 16 / deferred NCCL opt-in | 33,087,808 | 2,512,232 | 30,574,976 | 2,512,192 |

At world size 1 the 40-byte ledger is canonicalization traffic. At world size
8 every ledgered P2P exchange used CUDA IPC. At world size 16 fallback traffic
occurred only on ranks 7 and 8. Rank 7 recorded 657,536 fallback bytes sent and
598,560 received across 13 messages sent and 12 received. Rank 8 recorded the
reverse direction. The aggregate fallback total was 1,256,096 bytes in each
direction across 25 messages. The A and B communication ledgers are identical.

## Evidence limits

This is unsigned development evidence tied to the measured revision. It covers
one fixed workload on two named A800 hosts. It does not certify a release,
arbitrary circuits, other dtypes, other tensor-network workloads, other
hardware, or general single-node or multi-node performance. It does not rerun
or supersede the separate single-device cuQuantum comparison archived for
revision `1a892503bc99ad54a23288232cfd89a0df9066a0`. The eight-rank and
sixteen-rank efficiency targets remain unmet, and the 64-rank weak-scaling
target remains unmeasured.

Commits after `48aff6fe0b28856498887eae7637a9821bb6233a` on this branch route
deferred NCCL stream operations through the existing `PlatformRuntime`
abstraction and apply formatting fixes for CI. The archived raw measurements
remain bound to `48aff6fe0b28856498887eae7637a9821bb6233a`; those later CI fixes
are not retroactively described as part of the measured run.

## Verification

From the repository root, run:

```bash
python artifacts/validation/mps_forward_deferred_nccl_a800_48aff6fe_20261225/verify.py
shasum -a 256 -c \
  artifacts/validation/mps_forward_deferred_nccl_a800_48aff6fe_20261225/SHA256SUMS
```

The verifier checks the schema, topology, fixed workload, timing samples and
medians, rank placement, contiguous wire ownership, independent precision
gates, exact skipped cases and reasons, transport declaration, communication
totals and directions, claim flags, and all derived speedups and efficiencies.
Its JSON output is checked in as `SUMMARY.json`.

`SOURCE_SHA256` binds the benchmark, manifest, runtime, transport, and relevant
test source files to measured revision
`48aff6fe0b28856498887eae7637a9821bb6233a`. Verify it from a checkout of that
revision because later CI-only refactors can change current worktree hashes.
