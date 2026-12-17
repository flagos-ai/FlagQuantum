# Statevector runtime

Coordinate exact statevector execution and differentiation from one device to
amplitude shards distributed across ranks. Capacity expansion must come from
partitioning one state, with bounded local storage and communication buffers.

This package owns layout, transport, replay, checkpoints, gradient reduction,
and optimizer lifecycle. Gate and adjoint mathematics belong in Simulation;
public use stays centered on `fq.Circuit`, `fq.plan`, and `fq.run`.

## Change the owning stage

| Change | Entry point |
| --- | --- |
| Shard and communication plans | [planning.py](planning.py) |
| Forward execution | [forward_executor.py](forward_executor.py), [forward_sweep.py](forward_sweep.py), [forward.py](forward.py) |
| Qubit placement | [layout.py](layout.py) |
| Adjoint replay | [reverse.py](reverse.py), [reverse_adjoint.py](reverse_adjoint.py), [reverse_adjoint_sweep.py](reverse_adjoint_sweep.py), [reverse_adjoint_kernels.py](reverse_adjoint_kernels.py) |
| Checkpoints | [checkpointing.py](checkpointing.py) |
| Gradient reduction | [gradient_reduction.py](gradient_reduction.py) |
| Owner-sharded optimizer and recovery | [training.py](training.py) |

## Distributed CUDA forward policy

The rank-local forward executor requests Triton for local one-qubit matrices
and CX gates on contiguous, batch-one complex64 shards with 2^21 through
2^30 amplitudes when the sweep can update the state in place. The upper
bound keeps the interleaved real and imaginary offsets within signed 32-bit
range. The kernel catalog, compiler availability and portable mode still
apply. Each sweep resolves its own decisions. The smaller calibrated shapes
and separate adjoint policies retain their existing defaults.

For persistent layouts, composing gates on the same wire still saves a pass.
For independent non-diagonal gates, the executor compares logical traffic
before constructing a dense block. A local Triton pass transfers 16 bytes
per amplitude. The indexed dense implementation needs at least 72 bytes
for gathering, matrix multiplication, scattering and index traffic. This
estimate is specific to the current implementation and excludes cache effects
and launch latency. It applies only to the indexed dense path.

Use `FQ_STATEVECTOR_TRITON_LOCAL_1Q` or `FQ_STATEVECTOR_TRITON_LOCAL_CX`
to request (1) or disable (0) each local kernel. An explicit
`FQ_STATEVECTOR_LOCAL_BLOCK_FUSION=1` opts into the previous block policy
and 0 disables local block fusion including same-wire composition.
These switches select execution within a layout. They do not enable
persistent layout or change the unified single-device Triton route.

For repeated multi-rank CUDA complex64 forward calls with canonical input,
each worker thread retains one validated plan, wire mapping, optional
persistent layout and gate matrices. The key includes literal gate values,
stream and execution settings. Each call gets fresh state and communication
resources. Tensor parameters, custom matrices, measurements, observables,
programs over 4096 gates, gradients, autocast and graph capture bypass this
preparation cache. Set `FQ_STATEVECTOR_PLAN_CACHE=0` to disable plan caching.

Within an eligible shard, Triton can apply two or four independent
non-diagonal one-qubit gates in one pass. Layout swaps and rank-dependent
operations end a group. Runs of at least four local CX gates can use a
single permutation with an extra buffer capped at 512 MiB per rank and
the exchange buffer budget. When an automatic two-rank sweep already
has scratch storage and a verified precompiled network kernel, two or
three CX gates can also share a pass. Allocation failure falls back to individual
gates. Set `FQ_STATEVECTOR_SHARD_FUSION=0` to disable these extensions
while keeping the earlier persistent-layout CX policy.

### Multi-layer shard fusion

The distributed forward sweep can keep two to four local address bits in
registers between gates. It stops at a layout swap, a rank-dependent
operation, a custom matrix, gate metadata or an unsupported instruction.
Each plan uses the current physical mapping. Cached plans share the
lifetime and stream of the prepared matrices.

* For repeated one-qubit layers on two or four wires, compose up to 64
  gates in per-wire order and use one in-place rotation pass.
* For short mixed sequences on two to four wires, fold CX permutations
  into register routing between one-qubit matrices. JIT sequences contain at most 12 gates. Each preparation admits at most
  two distinct JIT mixed patterns before falling back. With the precompiled
  four-wire product the host can instead compose up to 64 gates. Physical bit positions and matrix values
  are runtime inputs. A new pattern can still take seconds to JIT.
* For longer CX segments with an existing scratch shard, apply the inverse
  binary map to the base of each tile. XOR the mapped basis columns into
  that base to gather inputs for two or four following rotations. The
  result is written directly to the segment output buffer.

Set `FQ_STATEVECTOR_SHARD_LAYERS=0` to disable repeated-layer composition
and stop mixed sequences at the first repeated rotation bit or rotation
after CX. Set `FQ_STATEVECTOR_SHARD_ROTATION_CX=0` to disable both mixed
paths. Set both to zero to retain the earlier disjoint rotation and CX
kernels. Explicit local block and CX segment overrides take precedence.
Check dispatch features `local_multilayer`, `local_rotation_cx` and
`local_cx_rotation` together with the published wire order. Fused matrix
products can change complex64 rounding.

### Dependency partitions and shared-memory tiles

On eligible no-grad CUDA shards the forward sweep considers up to 512
local instructions without crossing a layout swap, a rank bit, an explicit
gate matrix, gate metadata or an unsupported gate. Supported operations
are RX, RY, RZ, H, X, Y, Z and CX. Gates on a single wire are composed
with the preceding two-wire factor on that wire or its first following
factor. This preserves order on each wire while allowing unrelated gates
to move. A dependency graph schedules ready factors by remaining path
length. Serial regions, short intervals and long CX permutations with
too few rotations keep the earlier execution paths.

The wide schedule groups up to four disjoint pairs. A final independent
one-wire factor can occupy an odd lane dimension. When it reduces the
pass count, an eight-wire tile may also include two connecting gates
between the four pairs. The matrix orientation follows the original
control and target order. One Triton program owns all amplitudes of its
tiles, uses shared memory for lane redistribution, and writes back in
place. The planner retains small factor matrices, never a dense 256 by
256 operator or a second full shard. Changing a literal parameter
invalidates the containing prepared plan.

Use `FQ_STATEVECTOR_SHARD_TILES=0` to cap this schedule at four wires,
or `FQ_STATEVECTOR_SHARD_PARTITION=0` to disable it. Both existing layer
fusion switches must also be enabled. Dispatch reports
`local_factor_tile_<width>` and `local_factor_bridge`. A tile's width
counts active wires in that pass, which may differ from the total number
of wires touched by a circuit. JIT compilation and matrix composition
can increase first-call latency. The cost estimate does not
guarantee a speedup on every device or address pattern.

### Two-rank communication policy

Omit `persistent_qubit_layout` in `execute_torch_distributed_statevector`
for automatic placement. Explicit True requests persistent scheduling and
False retains the chosen static layout. Automatic placement targets two
local NCCL ranks, complex64, 22 to 31 qubits and no-grad execution with
canonical input, no preferred local wires and cross-shard fusion enabled.
Programs over 4096 gates, custom matrices, measurements, observables,
gate metadata and gates wider than two wires retain the original layout.

Starting from zero lets the executor assign an unused wire to the rank
address without moving any data. With every wire active it estimates
canonical exchange volume in half-shards, counting diagonal operations
and rank-controlled CX as local. A persistent dependency schedule groups
gates into intervals that share a single exchange. When further savings
are possible, the planner also tries placing the least active wire on the
rank bit before scheduling. Candidates must reduce canonical traffic and cannot increase traffic
over an accepted placement.
The result publishes the final logical-to-physical order. Use the gather
helper when canonical output is required. The model does not measure transport contention.

Set `FQ_STATEVECTOR_AUTO_LAYOUT=0` for the previous default or
`FQ_STATEVECTOR_MERGE_EXCHANGES=0` to omit the second placement trial.
For fused transpose and one-qubit gates with at least 128 MiB per transfer,
`FQ_STATEVECTOR_OVERLAP_TRANSPOSE=1` allows two aligned chunks, overlapping
packing and Triton execution with NCCL. This is opt-in because two A100s
showed no consistent end-to-end gain. `pipeline_pair_exchange=False`
disables it. Communication counts include physical chunks. Bytes count
outbound payload per rank. Set the same policy on every rank.

### Offline shard kernels and cost model

Supported CUDA wheels built with the existing Triton 3.7.1 builder
(`--kind all --include-sm90`) include the sharded kernels. No circuit-specific
build step is needed. The loader uses the existing exact device allowlist
(A100-SXM4-40GB, H800 and H100 80GB HBM3). These kernels handle a single
contiguous complex64 shard with at most 2^30 amplitudes. They take wire
positions, rotation parameters as matrices, and CX network indices at run
time. Short mixed words use a 16 by 16 product padded with spectator wires
and IEEE float32 dot products. The ordered operations can therefore vary
without compiling another kernel. Products and prepared schedules follow
the existing parameter invalidation rules.

A missing or incompatible artifact, a source or binary digest mismatch,
or an incompatible Triton configuration selects the existing JIT path.
Function handles belong to the CUDA context. A forward sweep reuses its
lookups and supplies the current buffers on every launch. Use
`FQ_STATEVECTOR_SHARD_AOT=0` to disable this path. For developer tests,
build with `python -m flagquantum.simulation.kernels.triton.statevector.build_runtime_tile_aot DIRECTORY --kind shard --include-sm90`
on SM80 and point `FQ_TRITON_AOT_DIRECTORY` at that trusted directory.

`shard_cost.ShardCost` scores local memory passes and half-shard exchanges
in microseconds. Its A100 priors are 1.34 TB/s for local memory, 180 GB/s
for transfers and 28 microseconds per launch. A local pass reads and
writes the shard once. Address stride and estimated block occupancy
modify that estimate. Each exchange adds packing, transfer and unpacking.
Layout scoring approximates local work in windows of up to eight wires
and twelve gates. It uses only shared circuit and placement information
so different artifact caches cannot change collective ordering.

Within an eligible interval, the planner compares four- and six-wire
caps with both eight-wire schedules, with and without connecting gates.
It charges a bounded startup estimate once per missing variant manifest.
This does not probe the JIT cache or time candidate circuits. The priors
are heuristics and may misrank candidates on other hardware. Set
`FQ_STATEVECTOR_SHARD_COST=0` on every rank to restore traffic and pass
count selection. Compare first calls in fresh processes with separate
empty Triton caches. Report warmed replay separately since imports,
matrix setup and NCCL initialization can dominate the first call.

### Cold startup and repeated shard launches

For the automatic two-rank forward policy, literal RX, RY and RZ
instructions are grouped by operator for batched matrix construction.
The resulting views are assigned back to the original instruction indices.
Tensor-valued angles retain the scalar path. A parameter batch window
disables grouping. Loading the catalog launchers no longer imports the
Triton kernel definitions until a JIT fallback or an offline build needs them.

On NCCL pairs with `all_gather_single`, layout transposes use an in-place
AllGather over two contiguous slots. Slot r holds the half sent by rank r.
The other slot receives the peer's half. This uses the same total storage
and outbound bytes as the point-to-point exchange and avoids opening a
separate peer transport on the first swap. The explicit overlap path,
manual layouts and older runtimes keep point-to-point exchange. Set
`FQ_STATEVECTOR_SHARD_COLLECTIVE=0` on both ranks to compare transports.

The automatic no-grad path can reuse the verified CUDA launch arguments
of complete rank-local steps in a prepared literal program. The cache
retains constant operands. State and scratch pointers are rebound at
submission and cleared even on launch failure. Communication, partially
compiled steps and layout boundaries remain under executor control.
The replay key checks CUDA context, stream, rank, artifact directory and
dispatch decisions. Disabling caching, enabling instrumentation or selecting an incompatible
AOT configuration prevents reuse. Use `FQ_STATEVECTOR_SHARD_REPLAY=0`
to disable recording and replay, including the initial support shortcut.

This executor initializes each shard to its part of the all-zero basis
state. For a finite first in-place tile, rotation block or dense word, only
program zero can read nonzero input. All other programs would write back
zeros to the same locations. Launching just that program is valid only
at the start of the sweep. Subsequent launches and out-of-place writes
keep their full grids. When measuring repeated runs, include circuits
that activate both shards as well as short circuits on a few wires.

### Plan fusion and distributed CUDA Graph replay

Automatic two-rank planning can move independent operations from a busy
interval to a shorter one across a single layout swap. It keeps all
predecessors of the evicted wire on the original side and preserves the
incoming gate at the swap. The planner scores a bounded set of cuts on
64 to 512 supported instructions. Both ranks use the same gate structure
and cost estimates, independent of the local compiler cache.

Within a fixed layout, the planner also compares critical-path and
address-order schedules for ready pairs and their connecting gates.
For eight independent single-wire rotations, four tensor products can
use the existing eight-wire kernel in one pass. Set
`FQ_STATEVECTOR_PLAN_FUSION=0` on both workers to disable these three
changes. Extra planning work can increase the first call.

CUDA Graph capture is opt-in. Use the following internal executor scope
on both ranks after selecting each worker's CUDA device and initializing
the NCCL group. Exit the scope before destroying the group.

```python
import torch
from flagquantum.runtime.executors.statevector import (
    execute_torch_distributed_statevector as execute,
)
from flagquantum.runtime.executors.statevector.shard_graph import (
    distributed_graph_replay,
)

with torch.no_grad(), distributed_graph_replay():
    for _ in range(20):
        result = execute(ir, device=device, local_world_size=2)
```

With an empty preparation cache the first invocation warms the literal
plan. The next eligible call captures initialization, bound Triton work,
layout copies and NCCL AllGather on a private stream and runs the graph.
Subsequent calls replay it. A returned shard owns a clone, so a later
replay cannot overwrite an earlier result. The graph retains private
state, exchange storage and any permutation scratch until eviction or
scope exit. The caller must run compatible circuits and enter the same
scope on both workers. Use the ordinary executor outside the scope for
training, external graph capture or changing programs.

Each scoped automatic call votes on readiness with a two-int32 MIN
AllReduce. A cache miss or disagreement runs the ordinary sweep on both
workers. Communication counters describe statevector payloads and omit
this control collective. Graph capture requires verified offline shard
kernels and eligible prepared steps. Explicit checkpoint retention and
point-to-point layout exchange bypass this path. Capture errors propagate
to the caller. The synchronization and full output copy can outweigh
launch savings, especially for large shards. Measure repeated calls and
peak allocation before enabling the scope in an application.

Run the lifecycle and asymmetric cache test with compatible artifacts
and two local NCCL ranks.

```bash
torchrun --standalone --nproc-per-node=2 tests/distributed/statevector_shard_graph.py
```

## Verify a change

From the repository root:

```bash
python -m pytest tests/integration/test_cpu_vertical_slice.py \
  tests/unit/test_statevector_forward.py \
  tests/unit/test_statevector_reverse.py \
  tests/unit/test_statevector_training.py -q
```

Cross-rank changes also need the relevant `torchrun` and hardware tier. Check
state and gradient parity, per-rank memory, actual communication, and restart
equivalence; a local reference run alone does not establish distributed support.

[Protocol and specialized-path details](IMPLEMENTATION.md) explain precision
experiments, noisy execution, and the boundary between transport and numerics.

## Cached observable diagonals

Runtime owns the observable weight cache and its limits, keys, LRU and rollback.
The numerical scalar uses `simulation.statevector.adjoint` directly, which
retains the existing native provider and exact Tensor route. The old imported
Runtime `fused_observable_expectation` binding is removed.

## Gate composition boundary

The forward sweep groups adjacent gates, respects layout and communication
boundaries, and counts admitted operations. Matrix multiplication for same-wire
fusion, native rotation tiles, rotations following RZZ segments, and cross-shard
fusion uses the existing
[`simulation.statevector.operations`](../../../simulation/statevector/operations.py)
owner directly. Runtime keeps no second composition loop or imported function
alias. Replacing that Simulation implementation therefore reaches its consumers
without changing the executor. Grouping, scratch ownership and native admission
remain here; no public API or numerical precision policy changes.

For a short replacement check, run:

```bash
python -m pytest tests/unit/test_runtime_matrix_composition.py -q
```

This checks full amplitudes through the existing zero-initialized, one-process
internal executor with Simulation composition replaced. The internal executor
does not load a Circuit's external initial amplitudes. Local conformance is not
evidence of distributed capacity or accelerator performance.

Check the distributed forward kernel window on two CUDA devices with

```bash
torchrun --standalone --nproc-per-node=2 tests/distributed/statevector_sharded_gate_policy.py
```
