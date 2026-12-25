# FlagQuantum MPS CUDA IPC stream-signal validation

Validation date: 2026-12-25 UTC

## Result summary

This directory records pure-forward checks of the opt-in CUDA IPC MPS transport
on eight NVIDIA A800-SXM4-80GB GPUs. The measured CUDA IPC path negotiated CUDA
stream memory signals, used cumulative piggybacked acknowledgements, drained
automatically when each forward returned, and closed its bootstrap session
cleanly.

The eight-rank A/B run compared two same-precision `torch.complex64` paths. The
default path used planned NCCL point-to-point exchange. The candidate path
injected the CUDA IPC transport into the same pure-forward executor. Every
measured case produced bitwise-identical gathered MPS states with
`max_abs=0.0`.

The paired geometric-mean speedups over ten repetitions were 1.169x for
`ghz-64`, 1.160x for `brickwork-32`, and 1.056x for `brickwork-64`. One paired
`ghz-64` repetition measured 0.881x. The result therefore does not establish
that CUDA IPC is faster for every input or every trial.

These are transport comparisons between two FlagQuantum executions. They are
not a cuQuantum comparison, an independent high-precision accuracy
certificate, or strong- or weak-scaling evidence.

## Environment and provenance

| Item | Value |
| --- | --- |
| Authorized hosts | `jp-a800-171`, `jp-a800-172` |
| GPU | NVIDIA A800-SXM4-80GB, eight per host |
| Python | 3.12.13 |
| PyTorch | 2.13.0+cu130 |
| CUDA | 13.0 |
| Remote source root | `/tmp/fq-mps-cuda-ipc-stream-signals-20261225` |
| Bootstrap probe schema | `flagquantum.mps.cuda_ipc_bootstrap_probe.v2` |
| Full-forward schema | `flagquantum.mps.cuda_ipc_full_forward.v2` |

`SOURCE_SHA256` hashes all 22 production, benchmark, and unit-test files in this
change. Every listed hash matched the files on `jp-a800-171`. The ten production
and benchmark files used by the topology probe also matched on
`jp-a800-172`. The files were synchronized before measurement and were not
modified afterward.

`SHA256SUMS` covers the compressed raw capture files, `SOURCE_SHA256`, and this
report. Verify the payload from the repository root with:

```bash
shasum -a 256 -c \
  artifacts/validation/mps_cuda_ipc_stream_signals_a800_20261225/SHA256SUMS
shasum -a 256 -c \
  artifacts/validation/mps_cuda_ipc_stream_signals_a800_20261225/SOURCE_SHA256
```

## Eight-rank pure-forward A/B

Command shape on `jp-a800-171`:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH=/tmp/fq-mps-cuda-ipc-stream-signals-20261225
/tmp/fq-mps-cuquantum-venv/bin/python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=8 \
  /tmp/fq-mps-cuda-ipc-stream-signals-20261225/benchmarks/mps_cuda_ipc_full_forward.py \
  --output /tmp/fq-mps-cuda-ipc-stream-signals-20261225/evidence/full-forward-8.json
```

The benchmark ran two warmups and ten measured repetitions per case with
complex64, two one-MiB receive slots, and a 64-MiB maximum tensor size. Each
measurement covers one complete pure-forward call including automatic transport
drain. The reported time is the slowest rank after CUDA synchronization. A
paired speedup divides the planned-NCCL slow-rank time by the CUDA IPC
slow-rank time for the same repetition. The geometric mean is computed over
the ten paired ratios.

| Case | Planned NCCL median | CUDA IPC median | Paired geometric mean | Minimum paired speedup | Maximum paired speedup | State comparison |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ghz-64` | 0.065556526 s | 0.055333504 s | 1.169309x | 0.880607x | 1.451161x | exact, `max_abs=0.0` |
| `brickwork-32` | 0.206879457 s | 0.182661663 s | 1.160047x | 1.009365x | 1.509200x | exact, `max_abs=0.0` |
| `brickwork-64` | 0.769524641 s | 0.728114707 s | 1.056445x | 1.042701x | 1.077310x | exact, `max_abs=0.0` |

Case definitions and gate digests are preserved in the raw JSON. The circuits
are a 64-wire depth-1 GHZ construction, a 32-wire depth-14 brickwork circuit,
and a 64-wire depth-16 brickwork circuit with seed 302.

All eight ranks reported:

- Device `NVIDIA A800-SXM4-80GB`.
- Seven expected and seven negotiated local CUDA IPC peers.
- Stream memory signals enabled on every negotiated peer.
- Zero NCCL fallback bytes or messages for the single-host run.
- `drain_count=39`, equal to three cases multiplied by two warmups, ten
  measured repetitions, and one validation forward.
- Final session state `closed`.

Rank 0 gathered the complete logical MPS from each path and compared every site.
The candidate and planned NCCL states had identical shapes, dtypes, devices, and
values. The reference is the same-precision planned NCCL path. It is not an
independent high-precision reference.

### Relationship to the previous CUDA IPC trial

An earlier A800 stream-signal record from 2026-12-24 measured only `ghz-64`
with its timing scope inside the older `stream_ordered_mps_p2p` helper. It
reported a 0.953x paired geometric mean against planned NCCL. That timing scope
and benchmark version differ from the complete automatic-drain forward call
used here, so the absolute latencies from the two records are not a controlled
before-and-after ratio.

The v2 run exercises full pure-forward lifecycle management, negotiates stream
signals and piggybacked cumulative acknowledgements, and records a geometric
mean above 1.0 for all three measured cases. This improvement does not remove
the lowest paired `ghz-64` result of 0.881x.

## Bootstrap and topology checks

The eight-rank bootstrap probe ran with two transfer scopes. Every rank sent
and received seven local messages per scope with no remote traffic. All
payloads matched the expected deterministic values. Exchange-level counters,
transport-level counters, and the single automatic drain per scope agreed
exactly. All sessions closed.

The sixteen-rank probe ran across `jp-a800-171` and `jp-a800-172` with eight
ranks per host. The master used address `10.1.15.171` and port `29641`. Each
rank exercised eight remote cross-host peers and seven local peers per scope.
The observed primitive was
`cuda_ipc_tensor+torch.distributed_point_to_point`. Every rank reported
`local=7/7` and `remote=8/8`, matching payloads, `drain_count=2`, and a closed
session.

The sixteen-rank probe validates routing, fallback communication, payload
correctness, and lifecycle cleanup. It does not measure full-forward
performance, strong scaling, or weak scaling. All result payloads set
`scalability_claim_allowed=false`.

## Wire compatibility

Control-frame tags 1 through 4 retain their existing receive-window, data,
acknowledgement, and finish encodings. Tag 5 adds stream-signal handles to a
receive-window offer. Tag 6 adds a cumulative acknowledgement to a data
submission.

Peers must agree on stream-signal capability. A capability mismatch fails
closed during offer validation. Tag 6 is decoded only when acknowledgement
piggybacking is enabled. Mixed-version peers are not claimed interoperable, so
all participating ranks must be upgraded together.

## Scope and unfinished goals

The CUDA IPC path in this evidence is explicitly injected into the forward
executor. This change does not claim that the production planner automatically
selects CUDA IPC, optimizes operator choice, or manages a complete memory
budget.

The following long-term targets remain open:

- Alignment with cuQuantum cuTensorNet `NetworkState` MPS interfaces.
- An independent high-precision accuracy reference and per-case thresholds.
- An all-pass accuracy certification set.
- At least 1.5x geometric-mean speedup over the fastest eligible cuQuantum MPS
  path.
- Less than 5% certified performance regression.
- Eight-rank and sixteen-rank strong-scaling efficiency of at least 70% and
  60%, and sixty-four-rank weak-scaling efficiency of at least 70%.
- Automatic transport, operator, and memory-budget selection.

No claim is made here that FlagQuantum leads cuQuantum MPS on arbitrary
circuits.

## Reproducing the topology probe

For eight ranks on one host, run the same `torchrun` form against
`benchmarks/mps_cuda_ipc_bootstrap_probe.py` and write
`--output .../bootstrap-8.json`.

For sixteen ranks, run one command on each host with the shared master address
and port:

```bash
# jp-a800-171, master
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
PYTHONPATH=/tmp/fq-mps-cuda-ipc-stream-signals-20261225 \
/tmp/fq-mps-cuquantum-venv/bin/python -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=8 --node-rank=0 \
  --master-addr=10.1.15.171 --master-port=29641 \
  /tmp/fq-mps-cuda-ipc-stream-signals-20261225/benchmarks/mps_cuda_ipc_bootstrap_probe.py \
  --output /tmp/fq-mps-cuda-ipc-stream-signals-20261225/evidence/bootstrap-16.json

# jp-a800-172, worker
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
PYTHONPATH=/tmp/fq-mps-cuda-ipc-stream-signals-20261225 \
/tmp/fq-mps-cuquantum-venv/bin/python -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=8 --node-rank=1 \
  --master-addr=10.1.15.171 --master-port=29641 \
  /tmp/fq-mps-cuda-ipc-stream-signals-20261225/benchmarks/mps_cuda_ipc_bootstrap_probe.py \
  --output /tmp/fq-mps-cuda-ipc-stream-signals-20261225/evidence/bootstrap-16.json
```

## Recorded software checks

Before packaging the evidence, the focused CUDA IPC and forward-lifetime unit
suite passed 252 tests. The bootstrap process suite passed 11 tests on the A800
host. The changed Python files passed Ruff and Black. Ten related production
files passed mypy with third-party imports skipped using
`--follow-imports=skip`. This is not a claim that the entire repository passes
mypy.
