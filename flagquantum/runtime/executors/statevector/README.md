# Statevector runtime

Coordinate exact statevector execution and differentiation from one device to
amplitude shards distributed across ranks. Capacity expansion must come from
partitioning one state, with bounded local storage and communication buffers.

This package owns layout, transport, replay, checkpoints, gradient reduction,
and optimizer lifecycle. Gate and adjoint mathematics belong in Simulation;
public use stays centered on `fq.Circuit`, `fq.plan`, and `fq.run`.

## Local Triton execution

[triton_local.py](triton_local.py) adapts a circuit to matrix evolution.
[graphs/adaptive.py](graphs/adaptive.py) decides when capture pays off.
[graphs/parameters.py](graphs/parameters.py) prepares replayable parameter buffers.

## Distributed forward code map

- [Planning](sharding/planning/) selects rank placement, partitions the circuit,
  and compares candidate schedules. Start with [policy.py](sharding/planning/policy.py) for two ranks or [multirank.py](sharding/planning/multirank.py) for four and eight.
- [Communication](sharding/communication/) selects exchange partners and binds
  buffers. Start with [exchange.py](sharding/communication/exchange.py).
- [Execution](sharding/execution/) prepares kernels and replays the chosen plan.
  Start with [replay.py](sharding/execution/replay.py). The outer loop remains
  in [forward_sweep.py](forward_sweep.py).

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
operations end a group. For runs of 4 to 512 local CX gates, the automatic
forward sweep composes the binary address map A over GF(2). If A² = I,
each orbit is a fixed point or a disjoint pair. Only the smaller address
exchanges the two complex64 amplitudes. A rank-one change A − I uses one
parity mask and one flip mask. This covers common targets, fan-out and
some mixed networks. The two kernels work in place, including above
512 MiB, without allocating a second state. Build with `--kind shard` for
precompiled `shard-parity` and `shard-involution` kernels, or use JIT.

Other runs can use an out-of-place permutation up to the smaller of
512 MiB and the exchange buffer budget. Above that bound the executor
tries 32, 16, 8 and 4 gate prefixes before reverting to individual gates.
The in-place path never crosses a layout change. When an automatic two-rank sweep already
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
are registered one- and two-qubit unitaries with matching arity. The
partitioner composes their actual matrices. The separate mixed rotation
and CX kernel still accepts only CX as a two-qubit operation.
A single-qubit gate joins the preceding two-qubit factor on that
qubit, or the first following factor if none precedes it.
This preserves gate order on each qubit while allowing unrelated gates
to move. A dependency graph schedules ready factors by remaining path
length. When every pair is CX, short or serial intervals and long CX
permutations with too few rotations keep the earlier execution paths.
Other pairs use their full matrices even in serial intervals.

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

Automatic placement can also pack dependent pairs into partially filled
eight-wire bridges. Unused slots hold identity factors. The replay model
charges for all six factors and compares complete schedules within each
fixed-layout interval. It uses A100 bandwidth probes for the low-bit
penalty and leaves rank placement unchanged. A missing bridge manifest
disables partial bridges. Set `FQ_STATEVECTOR_SHARD_PATHS=0` before
preparing a new plan to restore the previous local schedule and scoring.

Within a fixed local interval the replay planner can retain up to four
partial schedules, comparing independent tiles with connected paths.
Candidate orders for the same ready gates share connector checks. Each
order still chooses its own disjoint paths and padding wires.
It keeps the existing schedule unless the estimated total cost falls.
This search can add first-call planning time. It caches only factor indices
and padding axes, never gate values or live amplitudes. The same
`FQ_STATEVECTOR_SHARD_PATHS=0` control disables this search.

For automatic four- and eight-rank placement, long programs with 512 to
2048 gates and at least 25 local bits can also move gates within a
continuous window of local residency. The planner compares middle and
latest legal positions without changing the exchange groups. It prices
partial bridges and credits at most half a pass for a split-safe leading
tile after a packed joint exchange. Eight ranks can also search backwards
for lower-traffic cuts. A second eight-rank search compares routes at
equal byte budgets. Joint swaps of two or three bits send six or seven
eighths of each shard. This can justify more swaps than the first search
when both transmitted bytes and estimated total cost decrease. The
original fixed-order plan still bounds the swap count. Both searches
share a lazily built reverse dependency graph during a single placement.
The placement cache retains no reference to that graph or its input circuit.
These estimates assume available variants on
every rank and never query a local artifact cache. Extra candidate
scoring can increase cold planning latency. To restore the previous
placement, set `FQ_STATEVECTOR_FUSION_CUTS=0` on all workers before
preparing the plan.

The forward search establishes a traffic budget. A reverse candidate must
fit that budget and improve both estimated communication and total cost.
Each worker thread retains at most 32 eligible layouts keyed by gate names,
ordered wires, rank count and placement policy. A cache hit rebinds the
current instructions and parameters. Explicit rank profiles bypass it.

The shard bundle includes partial bridge specializations. A compile-time
mask elides only identity factors inserted by the scheduler. Missing
variants use the complete six-factor operation. To compare the two paths
set `FQ_STATEVECTOR_BRIDGE_SPECIALIZE=0` before preparing a fresh plan.

During preparation the scheduler reuses the dependency graph for up to
64 recent factor sequences. Each traversal owns its mutable indegrees.
Plan validation indexes peers once per trace. Literal CX gates without
metadata or custom matrices share one read-only matrix within a batch.

For noncontiguous joint exchanges, the shard bundle can gather all
outgoing sectors in one Triton launch per wave and scatter incoming
sectors in another. When the highest bit is free, each wave addresses
one half of the shard. The NCCL peer order, message sizes and staging
capacity stay unchanged. Missing binaries fall back to tensor copies.
Set `FQ_STATEVECTOR_SECTOR_COPY=0` to compare the copy paths.

### Single-node communication policy

Omit `persistent_qubit_layout` in `execute_torch_distributed_statevector`
for automatic placement. Explicit True requests persistent scheduling and
False retains the chosen static layout. Automatic placement targets
2, 4 or 8 local NCCL ranks, complex64 and no-grad execution with
canonical input, no preferred local wires and cross-shard fusion enabled.
Require at least 21 local address bits, giving total widths of 22–31,
23–32 and 24–32 qubits respectively.
Programs over 4096 gates, custom matrices, measurements, observables,
gate metadata and gates wider than two wires retain the original layout.

For two workers, starting from zero lets the executor assign an unused wire to the rank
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
`FQ_STATEVECTOR_MERGE_EXCHANGES=0` to omit the second placement trial,
global residency search and contiguous relabeling.
For fused transpose and one-qubit gates with at least 128 MiB per transfer,
`FQ_STATEVECTOR_OVERLAP_TRANSPOSE=1` allows two aligned chunks, overlapping
packing and Triton execution with NCCL. This is opt-in because two A100s
showed no consistent end-to-end gain. `pipeline_pair_exchange=False`
disables it. Communication counts include physical chunks. Bytes count
outbound payload per rank. Set the same policy on every rank.

#### Four and eight workers

[Multi-rank placement](sharding/planning/multirank.py) accepts registered
unitaries with literal scalar parameters that fit the local shard,
including phase and controlled phase. CCX and CSWAP participate in
dependency search but stay outside two-qubit partitions and their
cost model. Custom matrices, metadata and channels stay outside this
search. A diagonal gate alone never requires an exchange. Only CX can
use the rank-control rule with a local target.

The planner starts with two or three rank
address bits and tracks the union of the dependency cones blocked by
those bits. Each search round releases one wire and evicts a local wire.
A beam of eight candidates and a 64-round budget bound the search.
The fixed-order persistent plan supplies the fallback and bounds the
swap count. A lower swap count need not give the lowest elapsed time.

Independent work can move to the next interval when all wires used by
that work remain local. For repeated common-target CX groups, distinct
controls can rotate through one local slot. This places a one-qubit gate
and CX immediately after each receive. Pairwise NCCL sends target the
process-group rank obtained by flipping the selected address bit. A
contiguous send uses the existing shard view directly. Each worker can
reuse bound local launches and eligible fused receive kernels. The optional
whole-plan scope below can capture the bound exchanges with local work.

When `FQ_STATEVECTOR_RANK_COSTS` is set, a second beam favors reusing the most recently released wire. For each
eligible route the planner prices local tiles, simultaneous half-shard
transfers, packing and receive traffic before and after deferring work.
The model reuses the local tile admission rules, factor dependencies and
4/6/8-wire schedules. It also estimates the cost of splitting a fusible
CX run, using the default gather budget and ignoring rank-local caches.
A new route must save more than one estimated streaming pass over the
prior route. This is a heuristic and does not predict exact timing.
The planner assigns the busiest slots to the cheapest rank bits.
Common-target runs can use joint exchange or fused serial receives.
Without a profile, eligible multi-bit transposes also compete against a
bounded search over whole exchange groups. The first cut favors blocked
suffixes that leave enough finished wires to replace every active rank
wire. Later cuts prefer reusing incoming slots for contiguous sends.
Both searches share dependency masks and traverse initial rank sets once.
They update the count of active rank wires from retained and incoming
dependencies, rank lightweight candidates and expand parent chains only
for the selected beam. The mixed search releases each bucket after use.
They keep the best eight starts per policy. The automatic planner compares
exchange geometry before remapping gates, so only the winning route needs
a rewritten circuit. The grouped search considers up to eight boundaries
with eight candidates per round. It prunes paths when the swaps already
spent, the incoming group and the minimum required return swaps would
exceed the single-swap plan's budget.
A grouped route must use no more swaps, send fewer bytes and save more
than one modeled launch. The decision depends only on shared inputs.
For fragmented layouts with at least three swaps per rank bit and at most
24 swaps, [variable-width search](sharding/planning/cuts.py) can release any nonempty
subset of active rank wires at each boundary. It compares six candidates
at equal swap count and retains the incumbent prefix as a fallback. Each
subset considers the five local wires blocking the fewest additional gates.
A candidate must reduce outbound bytes and estimated exchange time.
For up to two finalists, the planner estimates local tile rounds from
wire dependencies and the four-factor limit per tile. The predicted
combined savings must exceed one local streaming pass. This extra search
can increase first-call planning time. It never changes collective order
based on device-local data, timings or available kernel artifacts.

Set `FQ_STATEVECTOR_SHARD_COST=0` to disable
this ranking even when a profile is present. Benchmark both policies
for the intended workload. Reducing packing can split local fusion groups
and increase overall execution time.

To calibrate once per node and rank placement, run the probe separately
with the same visible devices and rank ordering as the application.

```bash
torchrun --standalone --nproc-per-node=8 tests/distributed/statevector_rank_costs.py > links.json
export FQ_STATEVECTOR_RANK_COSTS="$(cat links.json)"
```

Each JSON pair gives startup microseconds and one-way decimal GB/s for
peers differing in rank bit 0, 1, then 2 (omit bit 2 for four workers).
The probe uses the median slowest rank over nine synchronized samples at
1 and 128 MiB. The estimate extrapolates beyond those sizes. A changed
profile invalidates cached placement. Never vary the profile between
workers because this can change NCCL peer order and hang execution.

Use the same settings on all workers. Explicit persistent and canonical
requests retain their original behavior. Run the multi-rank regression
test with four or eight processes on a single node.

```bash
torchrun --standalone --nproc-per-node=4 tests/distributed/statevector_shard_multirank.py
torchrun --standalone --nproc-per-node=8 tests/distributed/statevector_shard_multirank.py
```

### Multi-node 2x8 exchange

On two nodes with eight visible GPUs each (`world_size=16`,
`local_world_size=8`, NCCL), eligible four-wire rank boundaries use the
hierarchical exchange by default. Node-local traffic stays on the node and only
cross-node payloads use the inter-node link. The exchange paths and message
sizes must match on every rank. Set
`FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE=0` on all workers to disable the
hierarchical path. The `FQ_STATEVECTOR_HIERARCHICAL_PIPELINE` and
`FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST` switches default to enabled.

Cross-node payloads are `complex64` by default. Setting
`FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8=1` opts into block-scaled dynamic
int8 cross-node transport with int8 or float16 node-local transport
(`FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE`,
`FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE`). This path is lossy and is not
bit-exact with `complex64`; validate fidelity and conversion accuracy for the
target circuit. It applies only when every boundary is an eligible
four-wire hierarchical boundary and the half-shard element count is a multiple
of `8 * FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE`. Run the same settings
on every worker. The multi-rank regression test also covers the 16-rank
hierarchical correctness path:

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node_rank=<0|1> \
  --master_addr=<node0-host> --master_port=<port> \
  tests/distributed/statevector_shard_multirank.py
```

### Offline shard kernels and cost model

Supported CUDA wheels built with the existing Triton 3.7.1 builder
(`--kind all --include-sm90`) include the sharded kernels. No circuit-specific
build step is needed. The loader uses the existing exact device allowlist
(A100-SXM4-40GB and A800-SXM4-80GB for SM80; H800 and H100 80GB HBM3 for
SM90). These kernels handle a single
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

`sharding.planning.cost.ShardCost` scores local memory passes and half-shard exchanges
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

### Global residency and contiguous exchange

For eligible two-rank plans with multiple exchanges, [Residency search](sharding/planning/residency.py)
tracks which gates depend on the first pending use of each possible rank
wire. Gates outside that successor set can execute before bringing the wire
back. A reverse dynamic program compares the resulting intervals, minimizing
exchanges under fixed per-wire dependencies and a requirement that each
gate execute locally. This is a restricted objective. The executor keeps the
prior schedule unless the candidate also improves the estimated cost.

There is a separate equal-traffic option for repeated runs of one-qubit
gates followed by CX gates with distinct controls and one common target.
Those CX gates commute. Alternating two eligible controls lets each incoming
rotation and its CX execute together. A streaming pass must cost more than
a launch in the shared model to consider this variant. Decisions affecting
collective order use only the shared circuit and configuration.

A local wire permutation puts the most frequent swap on the high local
address bit for eligible two-wire programs. The previous kernel writes
the outgoing half contiguously, so NCCL can read the view directly.
Other positions retain the packing copy. A verified `shard-receive-cx`
kernel can consume the received half with the retained half, mix the
incoming qubit and flip the CX target in one pass. Both target values are
owned by the same lane. The loader falls back to separate gates with older
artifact sets. Build with `--kind shard` to include the new kernel.

### Prepared exchanges and overlap

A warmed two-rank plan stores the physical address bit, pack geometry,
mapping update and optional transpose implementation for each eligible
single swap. Replay binds the current amplitudes, exchange slots and process
group. A recorded post-swap gate is kept separate from local graph spans so
a span cannot cross an exchange. Ineligible joint swaps, explicit
checkpoint retention, and two-rank point-to-point paths use the regular dispatcher.

For an optional overlap experiment set `FQ_STATEVECTOR_SHARD_PIPELINE=1`
on all workers before execution. All ranks must use the same collective
settings. On two workers with at least 128 MiB to send and two independent halves, both
asynchronous AllGathers are submitted before waiting for the first. The
first half can be unpacked or transformed while the second is in flight.
The split is determined by geometry and configuration, independent of local
kernel availability and cache hits. It doubles the message count for a split
exchange while keeping total bytes constant. This is off by default because
extra launches and bandwidth contention can outweigh overlap. The older
two-rank point-to-point pipeline uses
`FQ_STATEVECTOR_OVERLAP_TRANSPOSE` separately.

On four and eight local NCCL workers the same pipeline switch posts
two disjoint point-to-point transfers before consuming either. Strided
exchanges split along the outer dimension. Contiguous exchanges preserve
the distance between amplitude planes and restrict the verified receive
kernel to the arrived slice. A CX target spanning the cut prevents the
split. If a contiguous consumer lacks the required cubin it can wait for
both transfers without changing peer order. A prefetch count records
scheduled overlap opportunities, not measured GPU concurrency.

For automatic four- and eight-rank placement, set
`FQ_STATEVECTOR_JOINT_SLOTS=1` consistently on every worker to try a
local wire permutation after the dependency search. This keeps existing
direct boundaries and the high local bit fixed. It promotes a joint
group to contiguous slots only when estimated communication and total
replay cost decrease without increasing payload. The physical output
mapping can change. No extra exchange buffer is needed. The option is
off by default and does not affect explicit rank cost profiles.

For a rank-count policy, set `FQ_STATEVECTOR_JOINT_SLOTS=auto` on all
workers. This tries joint placement on four and eight workers and also
tries wider sectors on eight. Explicit `FQ_STATEVECTOR_WIDE_SECTORS`
settings take precedence. The policy is opt-in. An unset joint slot
switch keeps the original placement.

On eight workers with joint slots and wide sectors enabled, the planner
can retry a rejected lower-traffic route by delaying gates within their
local residency. It keeps the same exchange cost for that route and
requires a lower combined estimate including local fusion. It rejects
routes with more estimated peer sends before slot placement. This retry
does not replace a winner from the original traffic search.

For the same automatic layouts, `FQ_STATEVECTOR_WIDE_SECTORS=1` tries
to keep the five lowest address bits out of exchanges. It moves those
axes only to unused local slots outside the direct prefix, after any
joint slot placement. It rejects a higher estimated local replay cost.
All workers must use the same setting. This optional permutation changes
the output mapping without changing the peer sequence or payload.

For packed joint transposes of at least 2^25 amplitudes, two NCCL waves
complete one half of the shard at a time. When the high local bit moves,
odd XOR patterns arrive first. Otherwise both waves contact every peer
with half-sized messages. The latter can increase message count while
preserving total payload and scratch capacity. The schedule is identical
on cache hits and misses. A warmed Triton batch can run independent tiles
on the first half during the second transfer. Tiles crossing the high bit
and their dependents wait for both halves. With joint slot placement
enabled, the local scheduler can also try to keep the first three tiles
independent of the high bit. It accepts a replacement only if the estimated
cost of the entire local schedule does not increase. This extra search
affects preparation time and leaves peer order, message size, and exchange
buffers unchanged. Direct exchanges and smaller
shards keep their original schedule. Set `FQ_STATEVECTOR_JOINT_PIPELINE=0`
on all workers to disable this optimization independently of pairwise
pipelining.

On four or eight workers the default `FQ_STATEVECTOR_JOINT_EXCHANGE=auto`
considers independent swaps at one instruction with at least 25 local
bits. For each sector the planner charges the slowest participating XOR
link, including its startup, and adds the packing and receive traffic.
The estimated saving over serial exchange must exceed one launch.
Without a shared profile all dimensions use the same bandwidth estimate.
No worker probes its local device while choosing peers. Set the switch to
`0` for serial exchange or `1` to force eligible groups. Each worker
sends exactly one sector to each
other rank in the addressed subgroup. Two bits send 3/4 of a shard and
three send 7/8, compared with 1 and 3/2 shards for serial swaps. Contiguous
sectors use one grouped submission. Strided sectors reuse the existing
half-shard buffers in two rounds. Repeated local or rank positions and
full checkpoint retention keep serial execution. At 25 or more local bits
a selected common-target run with enough independent controls alternates two sets
of controls through the leading local positions. This may trade fused
receive kernels for lower traffic. Both switches are optional and must
match on all ranks.

The default two-rank path can capture **local** runs of bound kernels.
On the second call for a complete, eligible literal plan, it splits runs at
unrecorded steps, including exchanges. Each captured run uses fixed private
buffers on the worker's preparation stream. The rank still issues every
collective normally, even if its peer loses the cached program. Automatic
replay retains a private shard and optional permutation and exchange
buffers. It clones the final result so detached views remain independent.
Set `FQ_STATEVECTOR_SHARD_GRAPH=0` to bypass this local optimization.

The admission estimate uses the A100 launch and bandwidth constants in
`ShardCost`. It subtracts a streaming read/write time from each dispatch,
credits no savings to bridge kernels and subtracts two launches per run.
The total estimated saving must exceed one output copy. This heuristic
targets repeated, launch-limited programs. Capture time can outweigh the
savings for infrequent calls. No graph is recorded for large shards where
one streaming pass already covers dispatch time.

**Whole-plan capture including NCCL** is opt-in and takes precedence over
local capture. Use the following internal executor scope
on all workers (two, four or eight) after selecting each worker's CUDA device and initializing
the NCCL group. Exit the scope before destroying the group.

```python
import torch
from flagquantum.runtime.executors.statevector import (
    execute_torch_distributed_statevector as execute,
)
from flagquantum.runtime.executors.statevector.sharding.execution.graph import (
    distributed_graph_replay,
)

with torch.no_grad(), distributed_graph_replay():
    for _ in range(20):
        result = execute(ir, device=device, local_world_size=torch.distributed.get_world_size())
```

With an empty preparation cache the first invocation warms the literal
plan. The next eligible call captures initialization, bound Triton work,
layout copies and NCCL operations on a private stream and runs the graph.
Four and eight workers can capture warmed grouped point-to-point traffic
when every exchange has a bound replay step. The scope pins the send and
receive buffers and the constant matrix operands. A replay still performs
one host-visible readiness vote. By default a returned shard owns a clone, so a later
replay cannot overwrite an earlier result. The graph retains private
state, exchange storage and any permutation scratch until eviction or
scope exit. A warmed graph reuses its private shard and exchange slots
without allocating or zeroing another input. A failed readiness vote
restores fresh initialized storage before ordinary execution. The caller must run compatible circuits and enter the same
scope on all workers. Use the ordinary executor outside the scope for
training, external graph capture or changing programs.

For a serial inference loop that discards each result, use
`distributed_graph_replay(reuse_output=True)` on all workers. Treat the
amplitudes as a read-only view until the next call. Finish consuming them
on the calling stream, or clone the shard before retaining it. Nested
scopes must use the same ownership mode. The readiness vote still runs.

For contiguous joint transposes with two or three incoming wires, the
optional `shard-joint2` and `shard-joint3` kernels combine sector assembly
with one rotation per incoming wire followed by a common-target CX fan.
Rotations alone remain available for longer local tiles.
Only the unsent sector is copied while transfers are outstanding. Missing
artifacts or incompatible gates keep the same peer schedule and use the
ordinary assembly path.

The scope owns one executable. On replacement, disagreement or exit,
including exception unwinding, the owner synchronizes its private stream
and resets the CUDA graph before the group is destroyed. Do not retain
or replay internal handles outside the scope.

Each scoped automatic call reuses stream-local vote storage for a two-int32 MIN
AllReduce. A cache miss or disagreement runs the ordinary sweep on all
workers. Communication counters describe statevector payloads and omit
this control collective. Graph capture requires verified offline shard
kernels and eligible prepared steps. Explicit checkpoint retention and
two-rank point-to-point layout exchange bypass this path. Capture errors propagate
to the caller. The synchronization and full output copy can outweigh
launch savings, especially for large shards. Measure repeated calls and
peak allocation before enabling the scope in an application.

Run the lifecycle and asymmetric cache test with compatible artifacts
and two local NCCL ranks.

```bash
torchrun --standalone --nproc-per-node=2 tests/distributed/statevector_shard_graph.py
```

## Explicit replay with GPU angles

The experimental local executor can capture a fixed circuit once on an H800
and run it with a different CUDA float32 vector each time. Use an existing
single-device Triton statevector plan with no noise or measurements.

```python
import torch
from flagquantum.runtime.execution_plan_contract import plan_execution_program
from flagquantum.runtime.executors.statevector.graphs.parameters import (
    prepare_parameter_graph,
)

program = plan_execution_program(plan)
runner = prepare_parameter_graph(program, "cuda:0")
angles = torch.tensor(
    [program.instructions[i].params[key] for i, key in runner.slots],
    device="cuda:0",
    dtype=torch.float32,
)
first = runner.replay(angles)
angles[0].add_(0.01)
second = runner.replay(angles)
```

The slots refer to compiled instructions. Compilation may merge, reorder
or remove source gates. Rebuild the runner if the compiled structure
changes. Replays start in the zero state and return independent complex64
outputs. The runner captures on a private stream. Calls on the stream
that prepared the runner can replay directly there. Other streams use the
private stream with ordered handoffs. The runner serializes access to its
buffers and clones the output before the next update, so earlier results
remain valid. It retains device memory until released.

The H800 factorized path described above requires 25–27 qubits and
32–1,200 instructions. A100-SXM4-40GB also supports calibrated factor
schedules at 22–27 qubits. For short programs with 1–16 qubits and fewer
than 12 instructions, explicit replay requires a compatible precompiled
matrix kernel for every step. See the [parameter sweep example](../../../../examples/simulation/README.md#stream-parameter-sweeps-on-one-cuda-gpu)
for automatic admission on A100. All paths require the highest float32
matmul precision. The runner accepts H, CX, CZ and scalar RX,
RY, RZ, U3, RXX, RZZ and controlled phase gates. At least one angle must
be present. Preparation includes a warmup and graph capture. Unsupported
inputs raise an error. Use the ordinary executor for one-off runs and
the existing training path for gradients.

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
