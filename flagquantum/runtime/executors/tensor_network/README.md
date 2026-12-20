# Distributed Tensor-Network Runtime

This directory owns contraction DAGs, slice and shard ownership, checkpoint and
rematerialization plans, distributed communication, optimizer lifecycle, and
execution evidence for tensor-network backends.

Import from the module that owns the behavior; the package `__init__.py` does
not re-export a second, flattened API.

It does not own pair-contraction, pair-pullback, high-rank fallback, or
compensated-accumulation mathematics. Those numerical primitives live in
`flagquantum/simulation/tensor_network/stages.py`; complex real/imaginary kernels live
in `flagquantum/simulation/real_imag_kernels.py`.

For a reverse-mode change, start with the file that owns the behavior:

- `reverse_dag.py` owns the reverse DAG, full tape, and direct reverse pass.
- `checkpointing.py` owns checkpoint selection and rematerialized execution.
- `compiled_execution.py` owns dependency-stage batching and its schedule cache.
- `adjoint_layout.py` owns rank-local cotangent layout planning and validation.
- `sliced_reverse.py` owns local slice orchestration;
  `distributed_sliced_reverse.py` adds process-group reduction and measured
  communication.

Keep task ownership, checkpoint selection, cotangent lifecycle, batching
schedules, collectives, and evidence here. Do not move them into Simulation
merely because they manipulate tensors.

For end-to-end distributed tensor-network execution, start with `execution.py`.
It owns slice planning, rank-local execution, and reduction; `state.py` owns the
result objects and their evidence summaries. The numerical contractions invoked
by execution remain in Simulation. Persistent plan serialization and locking
are isolated in `plan_cache.py`.

There are two intentionally separate distributed execution paths:

- `execution.py` assigns complete, independent slice contractions to ranks and
  sums their outputs. It supports the local development mirror and a
  differentiable all-reduce.
- `distributed_execution.py` executes a planned contraction DAG whose
  intermediate tensors have explicit owners or shards. It performs point-to-
  point transfers, redistribution, and small-result replication.

They share numerical contraction primitives, but not scheduling or reduction
semantics. Do not route one through the other merely because both use
`torch.distributed`.

This boundary has reached its current stopping point. Forward contractions and
reverse pullbacks already call Simulation-owned primitives. Tensor stacking
for schedule batches, shard slicing/combining, cotangent-map accumulation, and
non-finite/evidence summaries express Runtime plans or result lifecycle; they
are not independent numerical algorithms. Extract more code only when the
operation can be reused without Runtime DAG, task, checkpoint, ownership,
process-group, or evidence types.

Run the focused checks with:

```bash
pytest tests/unit/test_tensor_stages.py tests/integration/test_cpu_vertical_slice.py
```

## Replaying a local inference path

For repeated execution on CUDA, capture a validated pair path once. Given a
local tensor network plan with gradient-free complex CUDA tensors, use

```python
from flagquantum.runtime.executors.tensor_network.graph_replay import capture_pair_steps

steps = plan.quality_greedy_path()
graph = capture_pair_steps(plan.nodes, plan.output_labels, steps)
result = graph.run(plan.nodes)
packed = graph.pack(plan.nodes)
again = graph.replay(packed)
```

The output axes follow the plan's output labels. Flatten a full state with
`result.reshape(plan.bsz, -1)`. Every call returns independent storage.
Use `run` with new node values in the same order, with identical names,
labels, shapes, device and dtype. Use `replay` only with a snapshot packed
for this layout. A snapshot does not reflect subsequent input edits.

This opt-in inference path reuses the existing pair executor and the Compute
graph adapter. It retains a private input buffer and graph storage until the
handle is released. Use ordinary pair execution for higher derivatives, changing
topology, unsupported captures or single-use workloads. Keep capture and
replay outside another CUDA capture.

Run `PYTHONPATH=. python -m benchmarks.runners.tn.benchmark_path_scores --circuits-only --cuda`
to measure the same path eagerly, with fresh packing, and with an existing
snapshot. Replay includes the input copy and output clone. Capture time
includes warmup. Per-call peak allocations exclude graph storage and the
prepacked snapshot. The report separately records setup peak, retained
allocations and the CUDA allocator's reservation change, which can include
unused cached blocks.

### First-order training

Use `capture_training_pair_steps(nodes, output_labels, steps)` from
`graph_replay` and call `handle.run(updated_nodes)` under ordinary autograd.
The forward graph and the reverse graph have separate storage. Each pending
backward keeps a packed input snapshot. The reverse graph recomputes the
contraction and applies the incoming complex output gradient. Eager packing
propagates derivatives through shared gate parameters. Higher derivatives
are unsupported. Fixed layouts and capture restrictions still apply.

Run `PYTHONPATH=. python -m benchmarks.runners.tn.benchmark_path_scores --training-only --cuda`
for the ten-qubit Ising ring. Both methods reuse one greedy path and update
20 RY angles with SGD. Timings include vectorized gate construction, binding,
contraction, energy, backward and update. Two warmup updates precede twelve
timed steps. The first energy and gradient are checked against a CPU
statevector and every update is compared against eager execution.

### Rank-owned training replay

In a torchrun job, select one CUDA device per process and initialize the
default NCCL group. Call the following on every rank with identical inputs,
internal labels, gradient requirements and loss. Keep the group alive for
the handle's lifetime.

```python
from flagquantum.runtime.executors.tensor_network.distributed_graph import (
    capture_distributed_training,
)

handle = capture_distributed_training(
    nodes, output_labels, sliced_labels=(bond,), local_world_size=2
)
state = handle.run(updated_nodes)
(gradient,) = torch.autograd.grad(energy(state), theta)
```

One graph pair per rank processes all assigned slices. A forward SUM
replicates the output. The backward pass sums packed input gradients once
across ranks before propagating through gate construction. Do not apply an
additional gradient reduction. All ranks must enter the same collectives in
the same order. The output and packed inputs must fit on every device.
At least one slice per rank is required, with a default cap of 4096 slices.
Only first derivatives are supported.

Run `torchrun --standalone --nproc-per-node=2 tests/distributed/correctness_hardware.py`
on two CUDA devices. The tn_training record compares a 16-qubit Ising
circuit on rank zero against two rank-owned slices. Step medians include
both reductions and SGD, exclude capture and validation, and use the slower
rank at each update.

### Automatic internal cuts

Omit `sliced_labels` in `capture_distributed_training` to select cuts on a
fixed unsliced path. The native SliceFinder cost model ranks candidates by
estimated work on the busiest rank, then total work and peak intermediate
size. It checks each eligible single cut and keeps one prefix per slice
count for multi-cut search. This heuristic stops expanding a prefix once
all ranks have work. It excludes unit and output axes. The cost model does
not include collective latency or guarantee a speedup. Explicit labels
retain the previous behavior of planning after slicing.

Run `python -m benchmarks.runners.tn.benchmark_path_scores --cuda --slices-only`
for serial comparisons with optional cotengra 0.8.3. The two-rank command
above reports manual and automatic cuts under tn_slices. Both benchmarks
start from the same greedy pair order. They measure full-state
forward contraction on 20, 24 and 28 qubits with one warmup and five timed
calls. Each result is checked against unsliced execution. Timings include
local slicing and output reduction. Peak allocated bytes measure additional
PyTorch allocations including the output, excluding the resident oracle
and external NCCL allocations. The dual-device measurements take the
maximum over ranks. Full-state output storage scales as 2^n on every rank.

### Joint subtree and slice optimization

Pass `reconfigure=True` to `capture_distributed_training` with automatic
cuts to enable the optional planning pass. The default remains fixed-order
selection. Use `plan_reconfigured_slices` in the simulation layer for
forward contractions. The pass starts with a representative slice, runs up
to 12 local subtree iterations with six leaves per subtree and maps the
resulting pair order back to the original inputs. It then compares keeping
the original cuts against selecting new ones.

The planner retains the initial plan unless a candidate improves at least
one estimate without increasing any of the following measures.

- Work and intermediate writes on the busiest rank
- Total contraction work
- Largest intermediate in elements

These estimates exclude layout copies and collective overhead. Reuse the
plan when possible to amortize search. Compare the `auto` and `subtree`
cases in the slice benchmark above. The report includes planning time
separately and the selected plan source, including any fallback.

### Budgeted hyper search

For reusable forward plans, call the simulation planner before distributing
slice tasks.

```python
from flagquantum.simulation.tensor_network.hyper_slice import search_hyper_slices

result = search_hyper_slices(
    nodes, output_labels, world_size=2, max_slices=2, max_time=0.5, seed=42
)
slicing = result.plan
```

Each serial trial samples a greedy path and varies internal slicing
temperature, subtree size and iteration count. The planner ranks executable
paths by peak elements, busiest-rank work, total work and per-slice writes.
The deadline is soft. A started trial finishes and is eligible to win.
Use a fixed repeat count without a time limit for reproducibility. Select
once and share the resulting cut and path across ranks.

The slices-only benchmark reports hyper and hyper_cotengra when cotengra
0.8.3 is available. Both use a 500 ms budget and at most 128 trials under
the same schedule. Search time includes trial setup, conversion and scoring.
The five execution samples use the same FlagQuantum executor. The two-GPU
benchmark runs native search on rank zero and broadcasts the selected
binary cut and pair positions before execution. Inspect trial counts,
actual elapsed times and winning parameters alongside the contraction times.

### Persistent joint search results

```python
from flagquantum.runtime.executors.tensor_network.reusable_hyper import (
    ReusableHyperSliceOptimizer,
)

optimizer = ReusableHyperSliceOptimizer("work/tn-plans")
result, hit = optimizer.search(nodes, output_labels, world_size=2, max_time=0.5)
slicing = result.plan
```

The joint cache stores executable pair steps, cuts, costs and the original
trial statistics. The key includes ordered node names, labels, shapes,
dtypes, output order, rank count, budgets, seed and software versions.
Gate values and device placement can change. A hit retains the original
search duration. Time the lookup separately. No tensors or CUDA graphs
are serialized. Use a trusted writable POSIX directory shared by participating
processes. The first writer holds a per-key lock through planning and
atomically publishes the record. Invalid checksums cause a fresh search
unless `cache_only=True` is set. Use `overwrite=True` to refresh a plan.

The slices-only benchmark creates an empty temporary directory, measures
cold lookup including publication, then loads the record five times with
fresh readers before contracting the restored plan. Reads can benefit from
the OS page cache. Cache timing excludes contraction and rank broadcast.
