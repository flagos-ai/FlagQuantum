# CUDA IPC MPS exchange microbenchmark audit

This audit records a node-local transport experiment for distributed MPS
pure-forward execution. It compares the default NCCL point-to-point path with
CUDA IPC peer mappings using the same dependency chain and exact payload
checks. CUDA IPC is a research candidate only. It cannot cross hosts and has
not yet been validated on full MPS circuits.

## Fixed workload

The benchmark follows the dependency pattern used by the boundary-exchange
microbenchmarks. A `32768`-element `float32` payload moves through every link
in a fixed order, the receiver adds a rank-dependent value, and the payload
returns through the same links. One repetition contains 70 such dependency
waves. Every rank checks the final returned tensor for exact equality with the
independently calculated expected value after every timed sample.

Three paths were measured:

- `nccl_serial` uses unbatched default-group `isend` and `irecv`, with each
  operation joined to the current stream before the next step.
- `ipc_serial` preserves the same link order with CUDA peer copies, exported
  CUDA events, and interprocess stream waits.
- `ipc_parallel` starts both local links independently. It is an upper-bound
  candidate for a different dependency schedule, not an equivalent
  serialized implementation.

Each path received one warmup followed by five timed samples per rank. Device
and host barriers separated samples. Interprocess CUDA events disable timing.
The exported memory base and IPC handles require 64 payload bytes in this
environment even though the Python handle object reports a larger
`__sizeof__()`.

The host-side submission counters live in a shared memory file and ensure
that a receiver does not enqueue a wait for an event before its owner has
recorded it. This is benchmark coordination, not a bounded production
protocol.

## Environment

Measurements used one `jp-a800-171` node with eight NVIDIA A800-SXM4-80GB GPUs
in the device order `4,5,6,7,0,1,2,3`. The software stack reported NVIDIA
driver `580.126.20`, PyTorch `2.13.0+cu130`, CUDA `13.0`, and
`cuda-bindings` `13.5.1`.

PyTorch 2.13 warned that unbatched point-to-point operations on the default
lazy-initialized process group create internal two-rank NCCL communicators.
This warning describes the baseline under test. It is distinct from the
explicit adjacent-rank communicator design rejected by an earlier audit.

## Results

The first run used the method order `nccl_serial`, `ipc_serial`,
`ipc_parallel`. The second run reversed that order.

| Run | Method | Minimum rank median (ms) | Median across ranks (ms) | Maximum rank (ms) | Geometric mean (ms) |
|---|---|---:|---:|---:|---:|
| Forward order | `nccl_serial` | 18.9792 | 18.9914 | 18.9944 | 18.9898 |
| Forward order | `ipc_serial` | 4.6137 | 4.6144 | 4.6150 | 4.6144 |
| Forward order | `ipc_parallel` | 3.1413 | 3.1424 | 3.1432 | 3.1423 |
| Reverse order | `nccl_serial` | 17.5956 | 17.5971 | 17.5978 | 17.5969 |
| Reverse order | `ipc_serial` | 4.7371 | 4.7380 | 4.7385 | 4.7379 |
| Reverse order | `ipc_parallel` | 3.2730 | 3.2736 | 3.2741 | 3.2736 |

The equivalent serialized IPC path reduced transport time by `4.12x` in the
first run and `3.71x` in the reversed run. All eight ranks returned exact
payload matches for all five samples of every method in both runs.

## Decision and remaining work

The result is large, repeatable, and specific to node-local small-message
dependency exchanges. It justifies a full-forward prototype behind the
existing local-exchange research interface. It does not justify replacing
the default NCCL path yet.

A full-forward experiment still needs dedicated CUDA allocations whose IPC
export is aligned with the actual allocation base, bounded receive windows,
per-link backpressure and timeout handling, safe event reuse, and exact
fallback for remote or unsupported links. The inter-host cut must remain on a
node-level transport. CUDA IPC alone therefore cannot close the sixteen-card
or sixty-four-card scaling gaps.

No claim is made about other message sizes, precisions, GPU or driver
versions, connection topologies, multi-node execution, or arbitrary circuits.
The certified single-GPU speed target, eight-card and sixteen-card strong
scaling targets, and sixty-four-card weak scaling target remain incomplete.

## Raw evidence

The complete eight-rank outputs are stored with the audit:

```text
artifacts/validation/mps_cuda_ipc_exchange_a800_20261223/forward-method-order.json
SHA-256 9c202ecb3c4829bd06387aa4c0dca5470e992ca2d4135cdf86bf50b220ec2919
artifacts/validation/mps_cuda_ipc_exchange_a800_20261223/reverse-method-order.json
SHA-256 5e67c3b0e290773c59c981fba54915c5ad5bce16f09459426d31c7fc880ab92f
```

They were produced by `benchmarks/mps_cuda_ipc_exchange_micro.py` with
`torch.distributed.run`, one process per GPU. The reverse run set
`IPC_METHOD_ORDER=ipc_parallel,ipc_serial,nccl_serial`.
