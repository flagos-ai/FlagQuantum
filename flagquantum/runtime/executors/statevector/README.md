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

With one NCCL rank, the distributed forward entry point also selects
local CUDA kernels and tiled execution for eligible complex64 circuits.
It keeps canonical order and uses no peer communication. This applies to
20–30 qubits and up to 4096 one- or two-qubit gates with plain numeric
parameters under the default automatic layout and fusion settings.
Tensor parameters, gate metadata, custom matrices, measurements,
observables, autocast, parameter batching and explicit layout choices
bypass this optimization. The ordinary local execution API is unchanged.
Use the explicit canonical layout with fusion disabled for an independent
reference. Compare single-rank and multi-rank runs using the same build.

For repeated multi-rank CUDA complex64 forward calls with canonical input,
each worker thread retains one validated plan, wire mapping, optional
persistent layout and gate matrices. The key includes literal gate values,
stream and execution settings. Each call gets fresh state and communication
resources. Tensor parameters, custom matrices, measurements, observables,
programs over 4096 gates, gradients, autocast and graph capture bypass this
preparation cache. Set `FQ_STATEVECTOR_PLAN_CACHE=0` to disable plan caching.

On CPU, a separate per-thread entry holds the latest eligible validated
plan and gate matrices. Default multi-rank forward execution can reuse
them on repeated literal circuits with one or two wires per gate and
at most 4096 gates. If the structural cache returns the same frozen plan,
the executor can retain its validation report. With unchanged execution
settings and circuit metadata, changing a scalar rebuilds all matrices
of that gate type and reuses the other types. Rebuilding a whole family
releases all cached views of the previous rotation batch together. No caller-owned IR, state or process
group is retained by this entry. Tensor arguments, carried matrices,
persistent layouts, batch windows, autocast, active dispatch modes and
the mutable legacy gate registry bypass this cache. The same
`FQ_STATEVECTOR_PLAN_CACHE=0` setting disables it.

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

For a shard of at least 2^23 amplitudes, an eight-wire tile can move the
lowest address bits toward the low lane bits. This applies when the first
four positions contain bit 0 or 1 and the last four contain neither.
The launcher reverses four disjoint pairs or exchanges two complete
four-wire paths with their connectors. It preserves the order within
each pair and skips bridges with an omission mask. Changing the order
of independent factors can change floating-point rounding.

Automatic placement can also pack dependent pairs into partially filled
eight-wire bridges. Unused slots hold identity factors. The replay model
charges for all six factors and compares complete schedules within each
fixed-layout interval. It uses A100 bandwidth probes for the low-bit
penalty and leaves rank placement unchanged. A missing bridge manifest
disables partial bridges. Set `FQ_STATEVECTOR_SHARD_PATHS=0` before
preparing a new plan to restore the previous local schedule and scoring.

On supported SM80 devices, the CUDA wheel automatically uses a one-warp
kernel for eight-wire tiles on shards of 2^23 through 2^27 amplitudes
when at least three of address bits 0 through 3 are active. This also
applies to full bridges and the partial bridges listed in
`LOW_BRIDGE_MASKS`. Both direct execution and recorded replay use two
groups per block for these kernels. Older bundles without the matching
variant retain the regular launch geometry. No tuning flag is required.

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
On distributed CPU and CUDA sweeps, repeated scalar RX, RY, RZ, CRX,
CRY, CRZ, RXX, RYY and RZZ gates can build matrices in one call per
family. Tensor parameters, custom operators and metadata keep their
individual construction. Parameter batch windows disable this grouping.

For a fresh, statically placed CPU or CUDA forward shard with at least
ten local bits, default fusion recognizes a complete first layer of
independent single-qubit gates with scalar parameters. Each wire must
occur exactly once in that layer. The sweep then composes any following
eligible single-qubit gates on each wire in circuit order, stopping at
the first multi-qubit gate, tensor parameter, custom matrix or metadata.
For example, after one RY per wire, RX and RY on a rank bit can both
be folded into that wire's initial factor without an exchange.

The first column of each composed matrix supplies a factor. Rank bits
select entries before two local vectors form the outer product directly
in the shard. Both vectors must fit the chunk limit individually.
Gradient-tracked matrices and persistent layouts keep the usual sweep.
Composition can change floating-point rounding.

On NCCL, a complete scalar product layer followed by at least four
diagonal gates can stay in canonical order throughout the forward pass.
The initial layer selects its rank factors locally. The remaining gates
only multiply amplitudes, so changing rank ownership would introduce
unnecessary communication. The sweep applies compact phase tables with
at most eight local bits and 32 gates per block. This path requires the
default automatic layout options, complex64 or complex128, 20–30 local
address bits, the total width limits below and at most 4096 one- or two-qubit
gates. Explicit layout requests, tensor parameters, custom matrices,
gate metadata, measurements and observables retain ordinary dispatch.
Repeated forward calls can reuse up to 64 compact phase tables from the
current stream's prepared literal circuit when no persistent layout is
active. A table depends on the rank, starting instruction and table width.
The maximum retained table data per preparation is 128 KiB in complex64
or 256 KiB in complex128. Further blocks use temporary tables. Each call
creates a fresh output shard. Changing literal parameters invalidates
the prepared circuit, and disabling the plan cache disables reuse across
calls. Zero peer bytes in this path do not establish inter-node scaling.

On CPU inference shards with at least 4096 amplitudes, default fusion
also groups adjacent scalar diagonal gates in blocks of 4 to 32. Rank
bits select entries before the local phase table is broadcast over the
shard. The table uses at most eight local bits and fits in one chunk.
Set `fuse_cross_shard_gates=False` to disable these paths along with
other cross-shard fusion.

For noncontiguous joint exchanges, the shard bundle can gather all
outgoing sectors in one Triton launch per wave and scatter incoming
sectors in another. When the highest bit is free, each wave addresses
one half of the shard. The NCCL peer order, message sizes and staging
capacity stay unchanged. Missing binaries fall back to tensor copies.
Set `FQ_STATEVECTOR_SECTOR_COPY=0` to compare the copy paths.

### Automatic communication policy

Omit `persistent_qubit_layout` in `execute_torch_distributed_statevector`
or `runtime.run_native(..., mode="distributed_statevector")` for automatic
placement. Both accept `qubit_layout`, `preferred_local_qubits` and
`persistent_qubit_layout`. Explicit True requests persistent scheduling and
False retains the chosen static layout. Automatic placement targets
2, 4 or 8 NCCL ranks on one host, or two hosts with 4 or 8 ranks each.
It supports complex64 and complex128, 20–30 local address bits and at
most 32 total qubits, with the narrow extension below. Use canonical input,
no preferred local wires
and cross-shard fusion. The production runtime reads torchrun placement
unless a policy or FQ_LOCAL_WORLD_SIZE explicitly sets the local count.

At 33 qubits the default complex64 forward path also considers automatic
placement on two hosts with four ranks each. Each rank still owns 30 local
address bits (8 GiB). Use literal gates as described below. Full checkpoint
retention and CUDA stream capture exclude this extension. Before selecting
a layout, the group takes a minimum vote on available memory. Each device
must report at least 20 GiB free to the CUDA driver, allowing another
8 GiB for the two half-shard buffers and 4 GiB of headroom. Cached allocator
reservations can make this estimate conservative. A failed free-memory
query or a low vote keeps the previous static default on every rank.
The vote is a control collective outside the logical state payload counters.

Passing `process_group=torch.distributed.group.WORLD` uses the same
launcher placement as omitting the group. An active `fq.distributed`
scope that created its own full group retains the scope's local rank
count in direct forward and reverse execution as well. This distinction
affects layout selection and reporting of inter-host traffic. A custom
subgroup outside the scope can have a different rank order, so its size
alone cannot establish placement. Supply `local_world_size` explicitly
to the direct forward executor for a custom group spanning multiple hosts.

The ordinary forward entry point automatically scopes gradient recording
off during preparation and execution for eligible literal circuits. The
caller retains its gradient mode. This applies to 1–4096 gates with at most
two wires, plain Python float or int parameters, no gate metadata, custom
matrices, measurements or observables, and no CUDA autocast or parameter
batch window. Tensor parameters keep the caller's gradient mode, even
when requires_grad is false. Explicit layout choices retain their behavior.

For eligible complex64 and complex128 forward calls, an initial layer of
single-qubit gates covering every qubit can also eliminate shard exchanges.
If a qubit occurs twice before full coverage, the static layout considers
all rotations up to the first multi-qubit gate. Each rank composes them
in circuit order before selecting its initial amplitudes. For repeated
rotations on one host, every selected rank qubit must remain idle
afterwards. On two hosts, complex64 execution with CX packing and local
single-qubit acceleration enabled can also keep controls and diagonal
operands on rank bits. A rank-controlled CX with a local target reuses
the prepared matrix block and the sweep's local kernel selection.
The inactive rank can skip the amplitude pass.

With the literal plan cache enabled, a prepared product layer can keep
two small vectors for the most recent rank on its CUDA stream. For a
shard with L local address bits the vectors contain 2^floor(L/2) and
2^ceil(L/2) complex values. Each run writes their outer product into
its own shard. Changing rank recomputes the factors. A different
literal circuit or stream replaces the preparation. Set
`FQ_STATEVECTOR_PLAN_CACHE=0` to bypass preparation reuse entirely.

For an initial layer of one gate per qubit, the planner can also use
qubits that only participate in diagonal gates or act as controls of
supported gates. It assigns eligible qubits to rank bits, preferring
less active qubits. On a single host, complex64
shards with 26 or more local address bits require all selected wires to
be idle after initialization. At these sizes, processing rank controls
separately can cost more than the tiled local execution it replaces.
Across hosts the planner still considers control-only and diagonal wires
to avoid network transfers. Each rank selects its own
initial factors and executes the remaining gates locally. Existing
phase and cut shortcuts take priority.

On two hosts with four or eight ranks each, even a single stationary
wire can suffice to keep exchanges within each host. When the ordinary
plan swaps the host bit and the first layer has exactly one gate per
qubit, the planner also considers the gates after that layer. It adopts that
layout only if it needs fewer swaps and all remaining swaps are within
a host. Each rank prepares the initial
layer in the new order before following the swap schedule. This path
uses eager execution and requires enough exchange buffer space for the
initial factors. If the checks fail the ordinary plan stays in effect.
Inspect inter-node bytes separately from total peer bytes when measuring
network performance.

To compare repeated rotations on eight ranks, run
`benchmarks/statevector_strong_scaling.py` under torchrun with
`--n-wires 26 --depth 5 --family product-control --repetitions 20`.
Use `product-simple-control` for a single RY per qubit before the same
control pattern, or `product-idle` to leave three qubits untouched after
repeated rotations.
Use `product-mixing` to rotate the controls between entangling layers
and exercise the ordinary planner. No layout options are required.

For literal complex128 circuits the automatic planner can also reduce
memory traffic inside a shard. The local FP64 route combines consecutive
gates on the same ordered pair and at most one following single-qubit
gate on either operand, up to 32 gates total. The group stops before a
planned layout swap. This leaves the peer transfers unchanged and uses
the current physical mapping for the fused launch. Small matrix products
use a direct reduction to avoid reserving a BLAS workspace.

For example, inside each initialized torchrun worker with the local CUDA
device already selected, the following uses the default placement policy.

```python
import torch
import flagquantum as fq
import flagquantum.runtime as runtime

circuit = fq.Circuit(24).ry(0, 0.3).cx(0, 23)
result = runtime.run_native(
    circuit, mode="distributed_statevector", device=torch.device("cuda", torch.cuda.current_device())
)
print(result.summary()["logical_to_physical_wires"])
```

The returned shard uses the published mapping. Its local indices refer
to physical positions. Read logical observables through that mapping.

For two workers, starting from zero lets the executor assign an unused wire to the rank
address without moving any data. With every wire active it estimates
canonical exchange volume in half-shards, counting diagonal operations
and built-in rank-controlled pairs with local targets as local.
Across nodes, the planner keeps dependency edges on the control even
when a rank-local target lets that control stay on a rank bit. This
applies to built-in controlled pairs throughout search, retiming and
local cost estimation. A rank owning control zero can skip the local
memory pass when all gates in the region are literal controlled pairs
with identity on that sector. A fused RZZ phase or a differentiable
parameter keeps the matrix application.
Consecutive controlled and diagonal gates on the same ordered pair can
share one local matrix application. A layout swap ends this fusion. When
both operands are rank bits, each rank communicates only with the peer
that differs in the target bit. For CPU Gloo, the eager forward sweep
posts matched nonblocking sends and receives directly. If every gate in
the group is a literal built-in controlled pair, both peers in the
control-zero sector can keep the owned shard unchanged and issue no
requests. Their gate counters record local work. A mixed phase such
as RZZ or a target-only rotation still requires both sectors. Batched
transports including NCCL retain full participation, as do programs
without an inference workspace. Direct peer operations translate
group-local rank bits to global peers and preserve the chunk tags.

A standalone built-in SWAP in an eager forward sweep can exchange
only amplitudes whose two address bits differ. With one local and one
rank bit this moves half the shard on CPU or CUDA. With two rank bits
on Gloo, unequal-bit ranks exchange a shard directly with their unique
partner. Equal-bit ranks keep their data and issue no peer requests.
Other backends retain the existing subgroup path for two rank bits.
The logical wire mapping stays unchanged. Contiguous runs send from
the shard, and strided runs pack into the existing exchange workspace.
Each transfer obeys the chunk limit, including when a single run is
larger than the limit. The path requires an owned inference buffer and
does not handle carried matrices, metadata or index-validation mode.

For a single built-in RXX or RYY on one rank bit and one local bit,
only equal-parity basis states can mix. After the usual peer exchange,
the eager inference path reads each local sector and the opposite peer
sector. This removes four zero terms per pair of output rows and avoids
saving a local sector. Packed tiles and aligned chunks use the same
update. Custom matrices and fused regions retain the general arithmetic.

For a local control and a rank target, the default eager inference path
packs only control-one amplitudes for CPU and CUDA. A controlled pair
fused with a diagonal operation still needs just one half-shard exchange.
The control-zero sector receives its phase locally. A gate that mixes
the control sectors requires the full exchange. Aligned tensor fallback
chunks can select complete runs directly without allocating integer
indices. Set `FQ_STATEVECTOR_CROSS_SHARD_CX_PACK=0` to disable packing
on all ranks for comparison. The two-rank planner charges each fused
region for the widest exchange it needs.

When a run of literal controlled gates is immediately followed by a
non-diagonal rotation on its rank target, the default forward sweep can
apply the rotation to both control sectors in the same peer exchange.
The peer sends one shard in total. With a local control, this replaces
a half-shard transfer followed by a full one. With a rank control, each
worker selects the target block for its own control bit. All workers
still participate. Local controls may split communication tiles at
arbitrary positions. The executor handles the edge runs directly and
updates complete pairs of runs together, with no extra state-sized
scratch. Diagonal-only tails keep the previous packed exchange.
Tensor parameters, custom matrices, metadata, layout changes, index
validation or disabled packing keep the original paths.

On a distributed CPU shard the built-in native extension can apply a
shared one-qubit matrix directly to each pair of amplitudes in an owned
contiguous buffer. It reads both inputs before writing either output.
Each worker owns disjoint pairs, including when their stride exceeds the
exchange chunk size. This needs no second shard or amplitude scratch.
It supports complex64 and complex128. An unavailable extension, batched
matrix, gradient, tangent, index validation or separate output retains
the tensor path. Set `FQ_NATIVE_CPU_ROTATION_FUSION=0` to disable native
rotation dispatch, including this path.

The default CPU inference sweep can also perform a local CX followed
by a non-diagonal one-qubit gate on either operand in one traversal.
It reads each quartet before writing any of the four amplitudes and
uses no amplitude scratch. This requires built-in literal gates, an
owned contiguous buffer and the native CPU extension. A layout swap,
a second gate on the same tail wire, a tensor parameter, an explicit
matrix, metadata or index validation keeps the existing dispatch.
Both original gates still count as local operations. Disabling native
rotation fusion or passing `fuse_cross_shard_gates=False` disables this
fusion. The CUDA and single-process paths are unchanged.

For two local operands, built-in controlled gates can update just the
control-one sector of a contiguous CPU or CUDA inference buffer. The
fallback saves one quarter of the shard while updating the target pair.
It requires that quarter to fit the chunk budget. Explicit matrices,
batched matrices and differentiable inputs keep the general path.
An accelerated CX kernel still takes precedence. With default fusion, a
non-diagonal controlled gate on this path can absorb subsequent literal
controlled gates on the same ordered pair, up to 32 gates total. Only
the control-one target block is applied. Matrix overrides, metadata,
tensor parameters, layout changes and gates with a nontrivial inactive
sector such as RZZ end the run. Local gate counters retain the original
instruction count. These groups do not count as cross-shard exchanges.

For an owned inference buffer on CPU or CUDA, the pair exchange consumes
the remote chunk only after both communication requests have completed.
The local contribution can overwrite that chunk's original input. A gate
on one rank bit needs no extra combination buffer. A gate on one local
and one rank bit saves one half-chunk while updating the other half
when both sectors fit the requested chunk. If the local stride would
force a larger chunk, the inference path packs two equal runs per message.
Each slot holds both the send and receive payload. The two result rows
write directly into the original disjoint sectors after completion.
The number of messages increases, while the total logical send volume
remains one shard per rank. Two slots fit the four-chunk exchange budget.
A single-amplitude chunk uses just one slot for the minimum two inputs
and two peer values. The budget excludes other gate workspaces, allocator
overhead and communication-library memory.
The scratch counter for this path includes all reserved exchange slots,
including pipelined receives, and any separate packed send chunks.
It is a logical buffer count. Device peak allocation and process resident
memory must be measured separately. A persistent dependency schedule groups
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
a rewritten circuit. The initial grouped search considers up to eight boundaries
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

On one host with eight ranks and at least 25 local bits, a circuit of
2049 to 4096 instructions can use a second grouped search. If the initial
plan sends more than eight full three-bit exchanges, the planner tries
up to 18 boundaries. This search can spend more swaps than the first
candidate, up to the original fixed-order plan's swap count. It must
reduce both outbound bytes and estimated exchange time, and save more
than one modeled local pass after accounting for fusion. The search
keeps the original route if no candidate qualifies. Set
`FQ_STATEVECTOR_FUSION_CUTS=0` on every worker to disable this retry.

For a winning long eight-rank route with 29 local bits and complex64
amplitudes, the planner also scores possible half-shard axes. It counts
up to five initial tiles per joint interval that can execute without
touching each axis. A new leading axis must expose at least one extra
tile per full joint boundary on average. The permutation preserves rank
ownership and the five lowest address bits. It can change the physical
output mapping and split transfers into more messages. The estimate uses
only circuit dependencies, independent of local kernel availability.
Disabling joint pipelining, sector copies or plan fusion also disables
this placement.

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

Control-one packing and unpacking reuse the bundled two- and three-bit
sector copies for aligned half-, quarter- and eighth-shard intervals.
For a full control-one subspace, the two slots follow the highest free
bit in increasing order. This preserves compressed indexing even when
the control is the highest bit. Batches, smaller sectors (under 256
amplitudes), irregular chunks and unsupported layouts retain the existing
Triton path.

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

### Local X-basis initialization

The default distributed forward path can combine an initial layer of
independent RY gates on every local qubit with a long local CX/RX interval.
The X basis makes RX diagonal and reverses the direction of CX. A backward
walk computes the input label and rotation signs for each output label.
A single kernel writes the product and phase directly to the shard. Up to
four groups of Hadamards restore the computational basis before exchange.
This preserves the original layout and communication schedule.

This optimization requires literal complex64 inputs, zero-state initialization,
two or four GPUs on one host, 24 to 29 local bits, and a prepared replay
with verified shard artifacts. The planner requires enough saved passes to
cover the phase calculation. Short intervals, unsupported gates, mutable
angles, gradients, and missing artifacts use the existing execution paths.
With at least 64 phase terms, the planner checks groups of eight masks.
If at least half of the groups ignore the three bits just below the top
local bit, the optional `shard-x-shared` writer can reuse each such sum
across eight amplitudes. Other groups keep the original addition order.
Ranks with zero support and installations without the extra artifact
continue to use `shard-x-basis`.

Build the CUDA bundle with the existing shard builder to include both writers.
No runtime flag is required. To compare against the unfused canonical
reference, use the strong-scaling benchmark from the repository root.

```bash
torchrun --standalone --nproc-per-node=2 benchmarks/statevector_strong_scaling.py \
  --family chain --n-wires 28 --depth 6 --dtype complex64 \
  --warmup 3 --repetitions 10 --json-output chain-2.json
```

### Verify the two-host network inside the worker environment

Check the same container image and device mappings used by the workers.
An active Ethernet port on the host does not establish that NCCL can
use RoCE. Check for the RDMA device nodes, the verbs library and the
provider for the installed NIC. For example, on a Linux mlx5 deployment
run the following inside each worker container.

```bash
ls /dev/infiniband
ldconfig -p | grep libibverbs
ibv_devices
```

If the tools are unavailable, use a compatible image with the RDMA
userspace stack and diagnostic utilities. Before reserving GPUs, check
that a small host-memory transfer works in both worker containers.
Select the HCA, port and GID index on each host for the intended fabric.
For RoCE v2, verify the GID type and associated interface, then run the
same test once per intended pair of ports. Use a free TCP port for the
control connection and the same port number on both hosts.

```bash
port_dir="/sys/class/infiniband/$HCA/ports/$IB_PORT"
cat "$port_dir/state" "$port_dir/gid_attrs/types/$GID_INDEX"
cat "$port_dir/gid_attrs/ndevs/$GID_INDEX"
args=(-d "$HCA" -i "$IB_PORT" -g "$GID_INDEX" -p "$CONTROL_PORT" -s 4096 -n 32 -r 8 -e -c)
# Start on the first host.
timeout 18 ibv_rc_pingpong "${args[@]}"
# On the second host, run this instead while the first is listening.
timeout 18 ibv_rc_pingpong "${args[@]}" "$FIRST_HOST"
```

Check both exit codes and the expected 262144 bytes for 32 round trips.
This test uses host buffers. It cannot measure GPU bandwidth or establish
that NCCL selected RDMA. For a diagnostic GPU run use
`--transport standard` with `NCCL_DEBUG=INFO` and
`NCCL_DEBUG_SUBSYS=INIT,NET`. Inspect the network selected on each rank
and the inter-host channel lines. For example, `Using network Socket`
indicates the Socket backend. A bootstrap interface alone does not
identify the payload path. Check the deployment before applying any
Socket-specific settings. Leave network selection to NCCL for the
initial comparison.

### Single-host forward startup

For a fresh dedicated worker on eight A800 GPUs, the default
`--transport auto` can request `NCCL_CUMEM_ENABLE=0` before creating the
process group. This selects the conventional NCCL device allocator for
32-qubit complex64 literal forward circuits that require exchange. All
eight ranks must agree. The report records `transport_decision` as
`cuda_malloc` and `nccl_cumem_enable` as the requested setting.

The worker ignores the image version label `NCCL_VERSION` for admission.
It preserves explicit `NCCL_*` and `FQ_STATEVECTOR_*` settings
and skips this choice when a system or user NCCL configuration file
exists. Use `--transport standard` to keep the default NCCL allocator
policy. The dedicated worker restores the environment on exit. NCCL
can cache settings for the process lifetime, so start fresh processes
for each comparison. Calls with an existing process group are unchanged.

Run the default policy from the repository root on one eight-GPU node.

```bash
torchrun --standalone --nproc-per-node=8 benchmarks/statevector_strong_scaling.py \
  --family random --n-wires 32 --depth 80 --seed 778 --dtype complex64 \
  --warmup 2 --repetitions 5 --json-output sv-32-auto.json
```

### Two-host forward transport selection

For a dedicated forward benchmark on two A800 hosts, the runner can
choose a transport profile before initializing NCCL. With four A800 GPUs
per host, the default `--transport auto` tries four NCCL channels per
network peer for eligible 26-qubit complex64 circuits. Each worker must
see at least four accessible mlx5 devices with active Ethernet ports and
all eight must agree. This is a hardware hint. NCCL still selects the
network. Verify the actual transport and GPU Direct paths in NCCL logs.
The policy leaves existing channel counts, explicit network choices and
IB or P2P overrides alone. The result records `net_peer_channels` as a
requested value. NCCL may use a different count. The setting is scoped to
the dedicated `forward_group` context and cannot tune an existing group.

The Socket profile in auto mode requires `NCCL_NET=Socket`. On a cluster
already known to use Socket, `--transport socket-auto` confirms the
deployment without forcing a network backend. Use `--transport standard`
to preserve the existing settings. Use identical arguments on every rank.

```bash
python -m torch.distributed.run --nnodes=2 --nproc-per-node=4 \
  --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  benchmarks/statevector_strong_scaling.py --transport socket-auto \
  --family random --n-wires 26 --depth 80 --seed 618 --repetitions 16
```

For an unknown network, use `--transport detect` in a dedicated worker.
After unanimous eligibility, the runner sets Socket helper counts before
initialization without forcing a network. It reads each live communicator's
NCCL selection from a private temporary INFO log. Only unanimous Socket
evidence enables the SV routing overrides. On missing or mixed evidence,
the Socket helper counts remain set for this group but SV routing stays
unchanged. Existing NCCL debug settings suppress detection. The runner
replays NCCL warnings at teardown and removes the temporary logs. Use
`standard` when immediate NCCL diagnostics are required.

The selector considers complex64 literal circuits on 26–28 qubits with
two or four GPUs per node. It uses relaxed dependency cones to check
whether a projected first boundary and local swaps could avoid further
host transfers. If so, the ordinary path stays active. The rendezvous
store collects each worker's decision. The Socket profile uses two helpers,
one socket per helper, serial rank swaps and disabled inter-node ket
checkpoints. Explicit statevector or helper
overrides take priority. The runner records the decision, settings and
maximum group setup time separately from simulation latency.

Use fresh workers for each circuit and control run. This policy is scoped
to one forward workload. It does not reconfigure existing process groups
or trainable adjoint jobs. It can change physical placement. Compare
logical observables across profiles and inspect latency tails as well as
medians. A faster median does not guarantee faster individual calls.

### Benchmark an installed wheel

Use an isolated worker interpreter to exclude the checkout and PYTHONPATH.
Set `WHEEL` to the local path of the same wheel on each host. Install it
in a fresh environment with a supported CUDA PyTorch runtime. For two hosts
with two visible GPUs each, set `NODE_RANK` to 0 or 1 and use the same
rendezvous address and port. Run from the repository root on each host.

```bash
python -m pip install "$WHEEL"
export TRITON_CACHE_DIR="$(mktemp -d)"
python -I -m torch.distributed.run --nnodes=2 --nproc-per-node=2 \
  --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  --no-python "$(command -v python)" -I -B benchmarks/statevector_strong_scaling.py \
  --installed-wheel "$WHEEL" --family random --n-wires 28 --depth 14 \
  --dtype complex64 --warmup 3 --repetitions 10 --json-output wheel-4.json
```

Before timing, each worker checks the imported package location, distribution
version and package files against the wheel, excluding Python bytecode.
Leave `FQ_TRITON_AOT_DIRECTORY` unset so external kernels cannot replace
the bundle. Workers compare wheel and runner digests before simulation.
The JSON includes `installed_wheel` on each rank and in the summary.
With an explicit Triton cache directory, each rank also reports newly
observed cubin files during execution and validation separately. Use a
fresh directory per host per launch. Ranks sharing a cache can observe
each other’s files. This check covers package contents. It does not establish which kernels
ran or qualify the measurement as release evidence.

### Direct initialization after a layout change

On two hosts with two or four GPUs each, the default complex64 forward path
can skip the state transfer at the first layout change. The change
may exchange any subset of rank qubits with distinct local qubits.
Up to 512 gates may precede it. They must act entirely on local qubits
starting from zero, using CX, CZ or literal RX, RY, RZ, CRX, CRY or CRZ
rotations with absolute angles at most eight radians.

On a single NCCL host with two, four or eight ranks and at least 23 local
qubits, the same optimization applies when the first change swaps all
rank qubits with the leading local axes. A 32-qubit eight-rank sweep
with 2049 to 4096 gates and multiple boundaries can also project when
axis zero moves to a middle slot. The first cut must select local axes
1 and 2 plus one axis from 3 through 23. This retains at least 32
contiguous amplitudes per slice. This path accepts up to 512
gates under the same gate restrictions. If the X-basis writer is selected,
every rank builds the common state and applies the Hadamard passes before
selecting its own sector. Without projection only rank zero has support
before the first exchange.

Each process evolves the same prefix in its own shard. At the first
layout change, rank qubits that stay in place still have value zero.
A rank requiring one on any such qubit clears its shard. Other ranks
select the slices matching their exchanged bits, move them to the zero
positions of the incoming local axes and clear the remaining entries.
The operation uses disjoint slices of the existing shard. Swapping all
rank qubits with the leading local axes uses one contiguous sector.

On two hosts, when this is the only change, a prefix of up to 256 RX, RY,
RZ and CX gates on the first local qubits can use a smaller initialization. It
must cover at least as many qubits as there are rank bits and at most 12.
Each process retains at most 4096 complex
amplitudes and writes only its own sector into the zeroed shard.

After projection, a literal CX with a rank control and a local target
can reuse the prepared matrix block and the local single-qubit kernel
selected for the shard. This requires CX packing. A rank with control
zero can skip the local pass when updating in place.

Subsequent layout changes use the ordinary exchange path with its
transport buffers and graph checks. When the first change is also the
last, no exchange buffers are needed. Unsupported prefixes and requests
for all intermediate checkpoints retain the ordinary path throughout.
No extra option or artifact is needed.

For each rank assignment the default topology planner scores an eligible
first change using local copy and clear costs. It charges the full transport
cost of subsequent changes. This can place the inter-host rank bit in the
first change and keep later exchanges within each host. A route requiring
no state transfers takes priority to avoid exchange buffers. Explicit
`FQ_STATEVECTOR_RANK_COSTS` and full checkpoint requests disable this
scoring adjustment. The placement cache distinguishes prefix eligibility
without storing rotation angles.

On two hosts with four ranks each, the default complex64 planner tries
an additional route when the selected exchanges still send at least a
shard per rank across hosts. It reserves a rank slot for a qubit whose
next blocking gate can wait until another qubit finishes. In the meantime
the other slots may change within each host. If the incumbent needs
at least three cross-host boundaries, the planner tries up to eight
candidate qubits, in order of projected remaining work, stopping at the
first reduction in cross-host bytes. This longer search also applies
to two hosts with two ranks each and allows a temporary replacement.
When all remaining gates depend on bringing the host qubit
back and no finished qubit is available, the planner tries the local
qubit that blocks the fewest remaining gates. It keeps the new route
only when the placed schedule sends fewer bytes across hosts. This can
increase local traffic.

For two-host plans with initial projection enabled, the planner
counts changes to each rank slot after the first boundary. Even
the least frequently exchanged slot sends half a shard per change
if assigned to the host bit. When this lower bound exceeds the
current cross-host volume, the planner skips rebuilding the gate
list and pricing local tiles for that candidate. Equal bounds still
require a full comparison because local costs may break the tie.

When the current plan still needs at least four cross-host boundaries,
the planner can extend a search from eight to twelve boundaries, with
at most ten swaps per rank bit and no more swaps than the original
fixed-order plan. Shorter routes retain priority. The search skips
candidates when even a free initial projection and unrestricted
within-host exchanges cannot reduce the crossing count. The same
checkpoint and rank-cost exclusions apply.

If that search cannot reduce a plan with four or more cross-host
boundaries, a second pass checks which host qubits can still finish
with fewer transfers. It tries up to eight such starting qubits and
checks each temporary replacement against the remaining transfer
budget. This estimate assumes free within-host swaps. The planner
still verifies the actual cross-host bytes before accepting a route.
For example, with four GPUs per host, try `--family random --seed 618
--n-wires 28 --depth 46 --dtype complex64`. The projected first
boundary and three subsequent exchanges send 384 MiB per rank
across hosts. No environment settings are required.

To exercise this search with four GPUs per host, run
`benchmarks/statevector_strong_scaling.py` under two-node torchrun
with `--family random --seed 29 --n-wires 28 --depth 26 --dtype complex64`.
Inspect the inter-node logical bytes per rank. The seed selects the
circuit and defaults to 618 for all non-fixed families.

Zero state exchange bytes in the result describe avoided communication.
The strong-scaling benchmark still reports missing inter-node communication
evidence for this case. Use the raw timings for a matched circuit comparison
and a communicating workload to measure transport.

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

For packed joint transposes of at least 2^24 amplitudes, two NCCL waves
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
pipelining. For complex64 on two hosts with two ranks each, joint
exchanges default to one wave. Keeping each peer transfer intact avoids
extra messages when both halves would contact every peer. Set
`FQ_STATEVECTOR_JOINT_PIPELINE=1` on every rank to restore two waves
for eligible exchanges. Scratch capacity and payload stay the same.

For automatic merged complex64 forward execution on two hosts with four
CUDA ranks each, 30- and 32-qubit plans can move the local split axis
within the first three positions. The change must free the leading bit at
two additional inter-host boundaries. Rank ownership stays fixed. At 32
qubits the new split must also remain legal after the initial projection.

For 32-qubit complex64 forward plans on two hosts with four CUDA ranks
each, a split transfer can send all seven remote sectors of a half-shard
in one submission. The eighth sector stays local. This also applies when
the original placement already permits splitting every exchange after the
initial projection. Outside graph scope, a worker with at least 8 GiB free
after state allocation attempts two 1.75 GiB buffers. A group vote selects
these buffers only when every worker succeeds. Otherwise each worker
uses two 1 GiB buffers and divides each half into two submissions. A worker
can temporarily hold the larger pair before a peer declines. Set
`FQ_STATEVECTOR_JOINT_PIPELINE=0` on all workers to disable axis selection.

On two hosts with four ranks each, a packed three-bit forward exchange
can put all four cross-host peers in its first batch. This happens when
the highest local address bit swaps with the rank bit selecting the host.
For complex64 shards of 2^24 or 2^25 amplitudes, the default mixes local
and cross-host peers in both batches in that case. Each peer still
receives one sector and the staging buffers keep the same size. Explicit
`FQ_STATEVECTOR_JOINT_PIPELINE=1` restores half-shard ordering. Direct
transposes keep their existing peer order.

For a single point-to-point swap with fresh output and no receive
workspace, a contiguous shard without gradients copies its retained
half while the transfer is pending. A contiguous incoming sector lands
in its final position. Strided sectors still unpack after completion.
This avoids copying the outgoing half into a result that overwrites it.

On one host with four or eight workers, the default
`FQ_STATEVECTOR_JOINT_EXCHANGE=auto` considers independent swaps at one
instruction starting at 22 local bits for complex64 (32 MiB per rank)
and 25 for complex128. This favors repeated calls. Connecting to more
peers can increase the first call's latency. Cross-host plans use their
own link costs without this size cutoff.
For each sector the planner charges the slowest participating XOR
link, including its startup, and adds the packing and receive traffic.
The estimated saving over serial exchange must exceed one launch.
Without a shared profile all dimensions use the same bandwidth estimate.
No worker probes its local device while choosing peers. Set the switch to
`0` for serial exchange or `1` to force eligible groups. Each worker
sends exactly one sector to each
other rank in the addressed subgroup. Two bits send 3/4 of a shard and
three send 7/8, compared with 1 and 3/2 shards for serial swaps. Contiguous
sectors use one grouped submission. Strided sectors normally reuse two
half-shard buffers in two rounds. At 23 local bits, automatic complex64
forward execution with four CUDA ranks on each of two nodes uses one
contiguous allocation for these halves. A packed joint exchange can
stage every sector there before receiving into the old amplitude buffer.
Each Triton pack or unpack call includes the retained sector in the last
slot. The executor waits for all peers before unpacking into staging. The buffers trade roles, so the
next gate reads the new state. Setting `FQ_STATEVECTOR_SECTOR_COPY=0`
on all workers keeps the ordinary two-round path.

For automatic forward-only complex64
runs on two nodes with four ranks each and at least 28 local bits, the
executor uses two quarter-shard buffers if every communicating boundary
can split joint sectors along the free leading axis and at least one
exchange involves all eight ranks. Each half then takes
two submissions. This saves half a shard per rank (1 GiB at 31 qubits)
without changing the exchanged bytes. Subgroup-only sweeps and sweeps
with an incompatible boundary keep the larger buffers to preserve overlap. Repeated local or rank positions and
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

A standalone literal CZ can be recorded without storing a matrix.
The replay plan selects the local amplitudes whose two physical bits are
both one and negates them in place. A fixed zero rank bit makes this an
identity on that rank. Both cases count toward the diagonal gate total.
Unrecorded diagonal gates still prevent whole-plan capture.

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
