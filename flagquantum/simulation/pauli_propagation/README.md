# Exact batch Pauli readout

The simulation module can prepare a Clifford CircuitIR once and propagate
independent observables through its adjoint. Each call starts with the labels
supplied by the caller. The prepared plan owns the translated gates and can
serve more batches without revalidating the circuit. Prepare a new plan after
changing the circuit. The stable top-level exports are unchanged.

The CPU path needs NumPy. For a single NVIDIA GPU, install CuPy matching the
CUDA toolkit (for example, `cupy-cuda12x` on CUDA 12). Use `device="cuda"`
when preparing the plan on the desired CuPy device. Device requests never
fall back to CPU. Neither path needs the Stim SDK.

```python
import flagquantum as fq
from flagquantum.simulation.pauli_propagation.batch import PauliBatch

ir = fq.Circuit(2).h(0).cx(0, 1).to_ir()
plan = PauliBatch(ir)
assert [r.expectation for r in plan.readout(["XX", "YY", "ZZ"])] == [1, -1, 1]
assert plan.readout(["YY"])[0].phase == 2
```

For many observables, pass a uint8 array shaped `(batch, wires)` to
`readout_codes`. The codes are I=0, X=1, Z=2 and Y=3. Wire zero is the first
column. Each row represents an unsigned Pauli. The result contains output
codes, powers of i (0 or 2) and signed expectations on the zero state. The
arrays stay on the input device, and validation reads one scalar maximum from
the GPU. The CPU equivalent takes NumPy arrays.

```python
import cupy as cp

gpu = PauliBatch(ir, device="cuda")
rows = cp.asarray([[1, 1], [3, 3], [2, 2]], dtype=cp.uint8)
codes, phases, values = gpu.readout_codes(rows)
assert values.tolist() == [1, -1, 1]
```

Both paths derive their local updates from the scalar adjoint tables. CPU
packs each wire's X and Z bits across the batch and evaluates the sign as a
Boolean polynomial. CUDA assigns one observable to each thread, reads a
wire-major byte array and uses shared memory up to 768 wires, then global
memory for wider inputs. Storage grows with batch size times width plus gate
count. Split large batches if working memory is limited. The string interface
also constructs Python results on the host.

The optional comparison in `benchmarks/internal/evidence/pauli_batch.py` needs
an embedded Stim wheel built with `FQ_BUILD_EMBEDDED_STIM=1`. Run the script
against the installed wheel from outside the source checkout. It checks signed
results against the embedded Stim loop and reports synchronized single-device
timings. CUDA context startup and first-time compilation are excluded.

## Sparse propagation through rotations

Use `SparsePauliPlan` when a single input Pauli may become a weighted sum.
The plan snapshots static CircuitIR gates up to 1024 wires. Supported rotations
are RX, RY, RZ, RXX, RYY, RZZ, phase, T and its adjoint, together with the
Clifford gates accepted by the batch route. Angles must be finite real scalars
in radians. For a longer Pauli product, lower the rotation into basis changes,
a CX parity ladder, RZ and the inverse ladder and basis changes. The
`test_adaptive_budget_and_multiqubit_generator` example checks XYZ.

```python
import math
import flagquantum as fq
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan

ir = fq.Circuit(1).ry(0, 0.1).to_ir()
plan = SparsePauliPlan(ir)  # or device="cuda" with CuPy
full = plan.readout("X", return_terms=True)
assert math.isclose(full.expectation, math.sin(0.1))
assert full.term_count == 2
approx = plan.readout("X", error_budget=0.1)
assert approx.term_count == 1
assert abs(approx.expectation - full.expectation) <= approx.discarded_l1
```

The implementation stores two bits per wire in a little-endian array of
uint64 words (32 wires per word) and real
float64 coefficients. Each rotation maps an anticommuting term Q to
cos(theta) Q + i sin(theta) P Q for generator P. Merge duplicate keys
before pruning. The CUDA kernel fuses a run of Clifford instructions with
the following rotation in the reverse walk. When branches can overlap, the GPU builds an
open-addressed hash table and compares every word on lookup. Each term
can have only one partner under XOR with a fixed generator. The CPU uses
lexicographic sorting. GPU compaction stays on device. Dynamic sizes and pruning totals can synchronize with the host.
Only request `return_terms=True` when a Python dictionary is needed.

By default there is no truncation. The number of terms can grow exponentially.
Use `max_terms` to cap the number retained after each rotation. Intermediate
arrays can contain twice that many candidate terms plus merge and pruning workspace.
For up to 2048 candidates the GPU uses a shared-memory stable sort for
caps and adaptive budgets. Larger sets use device-wide sorting. Ties follow
the incoming row order, which can differ between CPU and GPU.
A positive `cutoff` removes coefficients with smaller absolute magnitude.
With only `error_budget`, the plan divides the remaining allowance among
remaining rotations and drops the smallest terms that fit each share. With
an explicit cutoff or cap, exceeding the budget raises `CapabilityError`.
An aggressive budget can remove all terms. Sorting can cost more time than
it saves, particularly for small expansions.

A discarded sum has operator norm at most the sum of the absolute discarded
coefficients because each Pauli has norm one. Unitary conjugation preserves
the norm, so summing that loss over all steps bounds the absolute expectation
error on any normalized state. `discarded_l1` measures truncation only and
excludes floating-point roundoff. The returned expectation uses the zero
state. There is no gradient, noise-channel or dynamic-circuit support.

For the independent benchmarks, run `benchmarks/internal/evidence/sparse_pauli.py`
with Qiskit Aer and CuPy. Add `--obp` for full coefficient comparisons with
Qiskit Addon OBP. Both measurements use prebuilt input circuits. The
coefficient comparison includes plan construction and host output for both
FlagQuantum paths. The expectation comparison reports prepared plans and
a separate GPU timing including construction. All timings exclude first JIT.

### Scalar readout dispatch

The packaged CPU extension runs scalar readouts in C++ with the GIL released.
It packs only wires touched by the circuit, preserving their relative order.
Idle X or Y letters force a zero expectation while leaving term counts and
pruning losses intact. Fixed-size keys allow vectorized XOR. The final run
of one-wire Clifford gates becomes a diagonal test and a sign mask. Source
trees without the extension and CPU calls with `return_terms=True` use NumPy.
Rebuild the native extension after updating the source.

CUDA plans with 1 to 16 branching rotations, at most 256 gates and provably
disjoint branches can evaluate one path per thread in one kernel launch for
unpruned scalar readout. The host sums one count and value per block. Work
scales with the number of possible paths, even if some paths have zero weight.
Other CUDA calls retain the general sparse algorithm.

### Wide-register benchmarks

Run from the repository root with FlagQuantum installed. For Julia, clone
PauliPropagation.jl at commit `16ef1405088ee7f66b91c4567074a5b0bdc3195c`
and set `PP` to that checkout.

```sh
julia --project="$PP" -e 'using Pkg; Pkg.instantiate()'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
julia --project="$PP" -t1 benchmarks/internal/evidence/wide_pauli.jl
python benchmarks/internal/evidence/wide_pauli.py
python benchmarks/internal/evidence/wide_pauli.py --device cuda
python benchmarks/internal/evidence/wide_pauli.py --device cuda --scaling
python benchmarks/internal/evidence/wide_pauli.py --full-width
```

Compare the term counts and zero-state expectations first. The paired
scripts report median wall times over nine warm calls with prepared
inputs. FlagQuantum reuses a plan. Julia calls Performance.propagate on
a gate vector and then overlapwithzero. GPU timings include scalar readback.
The 8 to 18 active wires span the register. Register width does not imply
a dense circuit. The separate scaling run measures seven warm calls per
case and reports discarded L1 mass alongside latency.

The full-width run applies H on every wire, a nearest-neighbor CNOT ladder
and 12 evenly spaced RZ rotations. Compare the same script with and without
the CPU extension. Verify the native entry point before timing a built wheel
with `from flagquantum.simulation.kernels.native_cpu import _C` followed by
`assert callable(_C.sparse_readout)`.

### Mixed rotation workloads on CUDA

For plans with at most 512 compiled gates and at least one branching
rotation, a single CUDA block can process the initial expansion across
multiple rotations. The disjoint scalar path above still takes precedence.
Each step reads at most 1024 terms and may produce up to 2048 candidates.
The block compares every word when matching XOR partners, applies pruning
after merging, and compacts in primary-then-secondary order. Two 2048-row
buffers alternate. If more than 1024 terms survive, the general algorithm
resumes at the next gate with the current loss and remaining rotation count.
A cap of 1024 or less keeps the entire propagation in the block. Output
reduction, optional dictionary conversion and status readback are separate.

Run `python benchmarks/internal/evidence/mixed_pauli.py --device cuda`
on both revisions using the same script. It interleaves CX, CZ and RZ
with repeated generators on 9, 14 and 19 active qubits. Each case reports
the median of nine warm readouts, retained count, zero-state expectation
and discarded L1 mass. Compare each pruning mode against the same mode.
The hard cap of 512 terms does not enforce the adaptive budget of 0.01.

### Million-term CUDA runs

With at least 8192 input terms and no hard cap, CUDA stores the two
branches in a contiguous buffer. Blocks count survivors and discarded
mass before an ordered scatter. The host reads the size and loss together.
For power-of-two tables the merge first tries an XOR stride inferred from
the first key. Both full keys must match the generator relation. Other
pairs use the hash table. If the primary rows alone survive intact, the
plan reuses the existing keys.

Adaptive pruning partitions absolute coefficients into 1024 ordered
buckets using the high bits of each float64 magnitude. The sum of each
bucket determines which bucket contains the budget boundary. Only that
bucket needs a stable sort and cumulative sum. This step may synchronize
to determine the bucket size. Equal or very similar magnitudes can put
most terms in one bucket. As with the general path, floating-point
reduction order can affect decisions at the exact budget boundary.

Run `python benchmarks/internal/evidence/million_pauli.py` with CuPy on
both revisions, using the same script. The split cases use H and RZ.
The other cases add repeated rotations, CX and CZ. The output reports
seven-call medians after two warmups and the final reservation in a fresh
CuPy pool per case. These reservations exclude allocations outside the
pool and do not measure peak device usage.

## Experimental single-node sharded scalar readout

Use the opt-in `ShardedPauliPlan` for an exact zero-state expectation
when many independent rotations produce a dense Pauli expansion. Existing
CPU and single-device sparse dispatch remain unchanged. Plans bind one
observable at construction time.

```python
import math
import flagquantum as fq
from flagquantum.simulation.pauli_propagation.sharded import ShardedPauliPlan

c = fq.Circuit(24)
for q in range(24):
    c.h(q).rz(q, 0.2)
plan = ShardedPauliPlan(c.to_ir(), "X" * 24, devices=(0, 1))
out = plan.readout()
assert out.term_count == 2**24
assert math.isclose(out.expectation, math.cos(0.2)**24)
assert sum(r.stop - r.start for r in out.rank_placement) == plan.size
```

Each independent branching generator adds a binary coordinate. Clifford
gates update the basis. A dependent rotation combines partners related
by an XOR mask. The planner places frequently used coordinates in the low
bits. Each device owns a disjoint interval of candidate coordinates. The
interval can include zeros, so compare the nonzero term count separately.

When every partner stays in its 256-thread tile, a single kernel exchanges
contributions with warp shuffles or shared memory. A rotation crossing tile
boundaries ends a kernel segment. The next segment reads the incoming
coefficient at the XOR offset. If a partner is on another device, the high
mask bits identify the peer rank. CUDA events order the two directions of
the exchange and protect the outgoing buffer until its consumer finishes.
The general segmented path transfers only branch coefficients.

A compact kernel handles a prefix of independent splits followed by
single-bit partner rotations and an optional Clifford tail, with at least
256 slots per rank. It remaps five partner bits into a block, reconstructs
keys from four byte-indexed tables, and skips all-zero local tiles. These
skips apply to one stage only. A later rotation can repopulate the tile.
At a rank boundary the kernel reads the partner's coefficient directly
while processing the local tile. Commuting terms need no remote load.
This requires peer-accessible device allocations (the standard CuPy pool).
The workspace still reserves space for the full coordinate interval.

For repeated CUDA calls, optionally time each power-of-two prefix of an
ordered device list. The tuner returns the fastest feasible plan and a
dictionary of median seconds keyed by rank count. It runs two warmups
and five timed readouts per candidate, so reuse the returned plan.
Explicit construction continues to use exactly the requested devices.

```python
best, seconds = ShardedPauliPlan.autotune(c.to_ir(), "X" * 24, devices=(0, 1))
assert len(best.devices) == min(seconds, key=seconds.__getitem__)
```

This is one process with one logical rank per selected device. Choose a
power of two distinct visible CUDA ordinals, at most the number of
coordinates. Off-device pairs require CUDA peer access. For small tests,
`backend="cpu"` mirrors rank ownership and XOR routing in NumPy. Each
rank emits a count and expectation for host reduction. The communication
fields count logical sends, including 8 bytes per slot for each cross-rank
rotation across the full plan and 16 bytes per CUDA rank for final readback.
Direct reads retain the same logical vector accounting even when lanes
skip loads. These counts do not measure physical link traffic.
CPU transfer counts model the exchanges. They exclude setup, kernel launch
parameters and runtime overhead.

The compact kernel needs 8 bytes per local slot for block-only merges
or 16 bytes with peer reads, plus output reduction storage.
The general segmented path needs 32 bytes per local slot for keys, coefficients
and two alternating branch buffers, in addition to output reduction storage.
The CPU mirror may also need large chunks to cover the local XOR span.
The workspace field excludes plan data, temporaries and allocator overhead.
The dense layout admits 1–32 qubits and up to 31 independent generators. Candidate
count grows exponentially and can exceed available memory. Use
`SparsePauliPlan` for sparse problems, pruning or full term export.
This experimental path does not implement gradients, training or
multi-node execution.

Run `python benchmarks/internal/evidence/sharded_pauli.py` with CuPy and
up to eight visible GPUs. The script measures a depth-one weighted MaxCut
star edge correlation, a transverse-field Ising chain after one Trotter
step, and repeated rotations with an analytic result. It reports prepared
plan medians over nine timed readouts after two warmups, including host
reduction. Pool reservations are measured after the calls and exclude
allocations outside the pool. They are not peak device memory.

For multi-layer weighted MaxCut on a star graph, run
`python benchmarks/internal/evidence/multilayer_pauli.py`. The script
measures the ZZ correlation of edge (0, 1) for two and three layers.
It compares each readout with a circuit statevector and checks nonzero
counts and expectations across device counts. It uses two warmups and
seven timed calls per configuration. Inspect `p2p_counts` to distinguish
block-only merges from actual peer exchanges. More devices can increase
latency when transfers and launches dominate computation.

Pass `--autotune` to the multilayer script to measure device selection.
Pass `--large` to include 15 qubits at depth three, which requires over
4 GiB of available memory for the single-GPU run.

### Sparse rank layout

Use `layout="sparse"` when the live expansion is much smaller than its
coordinate space. This opt-in mode accepts 1–1024 wires, including plans
with more than 31 independent generators. The default layout is dense.

```python
import flagquantum as fq
from flagquantum.simulation.pauli_propagation.sharded import ShardedPauliPlan

chain = fq.Circuit(128)
for i in reversed(range(127)):
    rotate = chain.rxx if i % 2 == 0 else chain.rzz
    rotate(i, i + 1, 0.91)
plan = ShardedPauliPlan(
    chain.to_ir(), "Z" + "I" * 127, devices=(0, 1), layout="sparse"
)
assert plan.size == 2**127
assert plan.readout().term_count == 128
```

The rank intervals refer to logical coordinates. The planner assigns
each high bit to a split that no subsequent partner mask can flip.
Projecting those branches gives disjoint sets of keys even after later
Clifford gates and local merges. A rank can end up empty. If there are
too few invariant coordinates, request fewer devices. One device always
satisfies the partition constraint. Dense autotuning does not apply here.

CUDA stores multiword keys and FP64 coefficients, hashes matching XOR
partners and compacts survivors without thresholding. For ranks with at
least 2^28 logical positions, up to four disjoint early splits distribute
work across up to 16 independent blocks. Each block reserves two banks of
2048 rows. A block exceeding 1024 live terms resumes in the general
sparse implementation. Plans longer than 512 compiled gates use that
implementation directly. Large expansions can still exhaust memory.

Workspace varies with the active terms, so sparse rank records use
`workspace_bytes=None`. There are no inter-device coefficient sends.
The communication field counts the 48-byte status returned per persistent
block or an 8-byte scalar per rank without a prefix. It excludes local
continuation bookkeeping and allocator traffic. This experimental layout
supports exact forward readout only.

Run `python benchmarks/internal/evidence/live_pauli.py` to compare the
ordinary sparse plan and the sparse rank layout on 24, 64 and 128 wires.
The 24-wire case also runs the dense layout. The script checks an
analytic expectation and live count, then reports the median of seven
readouts after two warmups and each device's final pool reservation.
