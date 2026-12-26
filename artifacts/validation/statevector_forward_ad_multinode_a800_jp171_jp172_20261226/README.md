# Statevector forward AD multi-node validation on two A800 nodes

## Scope

This record documents a development correctness differential for first-order
forward AD through a sharded statevector expectation on two A800 nodes with
eight NCCL ranks. It was measured at source revision
`78d3b76ec489f71717093be1b92f433bbcb23c19`, the merge commit of PR #1582.

The supported operation in this differential is `torch.func.jvp` with a real
`float64` parameter tangent, a `complex128` statevector, and a weighted
observable containing `Z` and `ZZ` terms. Both the default reduction and the
owner-sharded reduction (`owners=(0, 1)`) were checked. Each rank compared its
distributed primal and tangent with a dense `torch.func.jvp` computation at
`atol=1e-10` and `rtol=1e-10`.

This is a correctness record only. It does not establish a multi-node speed,
throughput, or scaling result. The distributed forward-AD route contracts
exact local adjoint factors during the primal call, so this record does not
establish a forward-only tangent sweep.

## Environment and workload

- Two nodes, four NVIDIA A800-SXM4-80GB GPUs per node, eight ranks total.
- NCCL 2.27.5, CUDA 12.8, PyTorch `2.10.0+cu128`, Triton 3.6.0.
- Driver `580.126.20`, Python 3.12.13.
- Runner: `tests/distributed/statevector_forward_ad.py`.
- Launcher: `torch.distributed.run --nnodes=2 --nproc-per-node=4`.
- Checkpoint policy: interval strategy with interval 2.
- Observable: `0.7 * Z(last) - 0.3 * Z(0, last) + 0.2 * Z(1)`.

## Results

All eight ranks reported the same successful values for both reduction modes.

| Mode | Primal | Tangent | Ranks |
| --- | ---: | ---: | --- |
| Default | `-0.014243976653566342` | `0.10738386430236826` | 0 through 7 |
| Owners `(0, 1)` | `-0.014243976653566342` | `0.10738386430236826` | 0 through 7 |

The four raw node logs are under `forward_ad_main_78d3/logs/`. The JSON record
contains their SHA-256 digests. `SHA256SUMS` binds the JSON record and raw logs
together; verify it from this directory with:

```sh
shasum -a 256 -c SHA256SUMS
```

The record covers only the recorded two-node, eight-rank differential. It does
not cover complex parameter tangents, distributed full-state tangents, widths
or topologies outside the runner, or any external implementation comparison.
