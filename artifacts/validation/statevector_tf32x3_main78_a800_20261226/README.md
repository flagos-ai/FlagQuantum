# Statevector compensated-TF32 window-product validation on A800

## Scope

This artifact measures the statevector candidate at commit
`be576e411957193340ceb3e4edd43ffc38f07e28` against the internal optimized
baseline at `78d3b76ec489f71717093be1b92f433bbcb23c19` on an eight-GPU A800
node. The candidate changes the `complex64` `_window_sum` accumulation in
`chain_cut.py` from `tl.dot(..., input_precision="ieee")` to
`tl.dot(..., input_precision="tf32x3")`. The FP64 accumulation remains the
existing `tl.fma` loop.

This is a candidate-versus-main regression and benefit check. It is not a
comparison against cuStateVec, cuQuantum, or another external statevector
implementation.

## Protocol

- Host: `jp-a800-172`, one node with eight NVIDIA A800-SXM4-80GB devices.
- Runtime: Python 3.12.13, PyTorch `2.10.0+cu128`, CUDA 12.8, Triton 3.6.0.
- Precision: `torch.complex64` state and reference, with
  `NVIDIA_TF32_OVERRIDE=0`. The candidate explicitly opts into Triton's
  compensated three-pass `tf32x3` mode for the modified dot product.
- Fixture: the eight scored world-8 cases in `inputs/suite-v1.json`, namely
  `hea-24-8`, `hea-28-8`, `islands-24-8`, `islands-28-8`, `dense-24-8`,
  `dense-28-8`, `fanout-24-8`, and `fanout-28-8`.
- Each case ran six fresh processes in `baseline, candidate, candidate,
  baseline, baseline, candidate` order (`A1`, `B1`, `B2`, `A2`, `A3`, `B3`).
- Each process used eight warmups and thirty measured repetitions. The analyzer
  pooled the resulting ninety per-iteration maximum-rank host times per arm and
  case.
- Before timing, each repetition used a fresh sweep and a fresh empty rank
  shard, followed by a distributed barrier and device synchronization. The
  timed region is `timed_sweep.run()` including full output writeback and
  completion ordering, followed by `torch.cuda.synchronize()`. Per-iteration
  full-output verification remains outside the timed region.
- Each arm used a separate Triton and Torch extension cache namespace and a
  master port selected after a successful bind test in the range 25000-31999.
- The launcher refused to start an arm when `nvidia-smi` reported any existing
  compute process. Every completed record reports `world=8`,
  `local_world_size=8`, identical runtime sources across all ranks, the
  expected `chain_cut.py` hash, and successful full-state correctness checks.

The run log records that `formal_world8_v1` was invalidated after
`hea-28-8_baseline_A3` hit `127.0.0.1:35410 EADDRINUSE`. That collection is
excluded from this artifact and from every statistic. The v2 collection was a
complete 48-arm rerun with the port-selection procedure above.

## Result

The frozen analyzer accepted all 48 case records. Medians are over the pooled
ninety maximum-rank iteration times per arm and case.

| Case | Baseline median (us) | Candidate median (us) | Speedup |
| --- | ---: | ---: | ---: |
| `hea-24-8` | 77.9625 | 77.7450 | 1.002798x |
| `hea-28-8` | 183.0345 | 183.0855 | 0.999721x |
| `islands-24-8` | 76.7385 | 77.0825 | 0.995537x |
| `islands-28-8` | 175.8075 | 175.5055 | 1.001721x |
| `dense-24-8` | 114.6095 | 91.4495 | 1.253255x |
| `dense-28-8` | 1008.5660 | 677.5745 | 1.488495x |
| `fanout-24-8` | 95.0445 | 95.3965 | 0.996310x |
| `fanout-28-8` | 940.8120 | 940.0435 | 1.000818x |

The geometric-mean speedup over the eight cases is `1.080635x`.

Only `dense-24-8` (`tail=6`) and `dense-28-8` (`tail=7`) dispatched the
wide-window planner reason `exact_window_cx_reused_factors`. The other six
cases reported `tail=0` and their existing non-window dispatch reasons.
Their observed `0.995537x` to `1.002798x` spread is process-level measurement
noise because they did not enter the modified wide-window kernel path.

Across all accepted records, the maximum absolute error was
`2.563692760304548e-07` and the maximum relative L2 error was
`5.130055722614410e-07`. Both are below the analyzer's `1e-5` acceptance
threshold.

## Inputs and verification

The frozen inputs are under `inputs/`. The launcher checked the probe hash
before every arm. The analyzer checked each record's schema, fixture and probe
hashes, world size, dtypes, warmup and repetition counts, correctness,
per-rank runtime-source agreement, and expected `chain_cut.py` source hash.

The statistics can be reproduced from the archived raw directory with:

```sh
python3 inputs/analyze_formal_world8_v1.py \
  raw/formal_world8_v2 \
  --output /tmp/analysis.json
```

The executed analyzer retains its original `world8_v1` filename and schema
identifier to preserve the frozen input identity. That suffix is the protocol
schema name; the records analyzed here are the complete v2 rerun.

## Boundary

This record covers `complex64` statevector execution at world 8 on one A800
node. It establishes neither FP64 behavior nor world-16 or multi-node
performance. It makes no strong-scaling, throughput, capacity, external
baseline, or cuStateVec/cuQuantum comparison claim. In particular, the
`1.080635x` internal geometric mean remains below the separate 1.20x
external-baseline stage gate.
