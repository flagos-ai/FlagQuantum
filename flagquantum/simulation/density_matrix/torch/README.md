# Torch density-matrix numerics

This package contains the existing exact Torch implementation, moved without
changing gate/channel semantics, precision policy, sampling or differentiation.

- `evolution.py` owns state construction, circuit evolution, dynamic classical
  ensembles, channel application, partial traces and Z expectations.
- `local.py` contracts ordered target axes for unitary gates and Kraus channels.
- `measurement.py` owns terminal measurement adapters and instrument weights.
- `reduction.py` owns compensated complex reductions and projection products.
- `repeated_reset.py` owns the checked repeated-reset shortcut.

Catalog authorization remains in `../dispatch.py`; kernel definitions and launch
implementations remain in `simulation/kernels/`. These modules consume Core
semantics and do not select resources or organize Runtime execution.

The density-matrix package retains its published entry points. Runtime, Circuit
and algorithm consumers retain that package seam so replacing the numerical
implementation continues to work. Framework-specific imports remain inside the
implementation package.
JAX and Triton directories retain their documented reserved status; this move
adds no supported framework/device combinations.

## Local density updates and static replay

For contiguous CUDA complex64 or complex128 inputs, up to four operators on one wire
or two operators on two wires can use the cataloged Triton density kernel.
Each lane owns a disjoint density block. First-order reverse mode uses
the adjoint map for the input gradient and reduces block contributions
for operator gradients. Higher-order derivatives use differentiable Torch
operations. Other widths, larger Kraus sets and mixed input dtypes retain the Torch
contraction path. Warm up before timing to exclude initial compilation.

Public local products return a separate result. For eligible static
inference in complex64 starting from the zero basis state at 14 or more wires, the
simulator can reuse its own storage across steps. A 16-wire complex64
density matrix takes 32 GiB (4^n elements). Training, unsupported steps
and copies of graph outputs can require additional full matrices.

For repeated evaluation of a fixed complex64 or complex128 CircuitIR, prepare a CUDA graph
once on the stream that will execute it. The plan snapshots its matrices,
starts every replay from the all-zero basis state and returns a fresh output.
Rebuild after changing frozen parameters. Use ordinary density_matrix_from_ir for
dynamic circuits, training or other initial states.

```python
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.simulation.density_matrix import prepare_density_replay

ir = CircuitIR(2, (Instruction("h", (0,)), Instruction("cx", (0, 1))))
run = prepare_density_replay(ir, return_cpu=True)
rho = run()  # Independent pinned CPU tensor with shape (1, 4, 4).
assert abs(rho[0, 0, 3].real.item() - 0.5) < 1e-5
```

Omit return_cpu for a CUDA result. Preparation includes operator construction,
kernel warmup and graph capture. Measure this cost separately from replay.


## Parameter updates and fusion

Pass zero-based instruction positions in `parameter_indices` to bind native
RX, RY and RZ angles on every replay. Positions can be in any order. Supply
a non-trainable CUDA tensor (float32 for complex64, float64 for complex128)
of shape `(count,)` for shared angles or
`(count, bsz)` for distinct angles in each batch row. Keep the circuit
topology, device, stream and batch size fixed. Every call copies the new
values into the graph's input buffer before computing the rotation matrices.

```python
import torch
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.simulation.density_matrix import prepare_density_replay

ir = CircuitIR(2, (
    Instruction("ry", (0,), params={"theta": 0.0}),
    Instruction("cx", (0, 1)),
))
run = prepare_density_replay(ir, parameter_indices=(0,), return_cpu=True)
angles = torch.tensor([0.0, torch.pi], dtype=torch.float32, device="cuda")
assert run(angles[:1])[0, 0, 0].real.item() > 0.999
assert run(angles[1:])[0, 3, 3].real.item() > 0.999
```

Double-precision replay keeps CZ and other diagonal gates separate from dense
rotations. It combines adjacent maps on the same wire and applies a real
4-by-4 matrix independently to real and imaginary components when the local
superoperator is real. Complex maps retain their full complex coefficients.
A fixed one-wire input can be folded into a following dense two-wire
operator across disjoint gates. Channel operations on the same wire and
parameter slots prevent reordering across those steps.

Both precisions can combine runs of three or more fixed two-wire monomial
gates (one nonzero per row and column). The table stores a source index
and complex weight for each basis row, using the input precision. At 14
or more wires, a nontrivial permutation is split into two in-place swaps
of disjoint pairs, avoiding a second full matrix for the permutation.

Single-precision preparation can delay a fixed single-wire map across disjoint operations
and fold it into the next two-wire gate touching its wire. The embedding
preserves control and target order, including nonadjacent physical wires. Maps on the same
ordered wires compose via pairwise Kraus products, up to four terms for one
wire or two for two wires. Independent adjacent one-wire gates can share a
two-wire update. Variable rotations are fusion boundaries. Set `fuse=False`
to preserve the original steps and floating-point operation order.

For one-off execution, `density_matrix_from_ir(ir, device="cuda", return_cpu=True)`
copies the full result to pinned memory and synchronizes before returning.
The default keeps results on the execution device. Use the regular API for
differentiation. Replay is an inference interface.

## Checkpointing static training circuits

Use a positive instruction count to trade extra computation for a smaller
activation footprint. The default stores ordinary autograd intermediates.
For example, to recompute groups of twelve instructions during backward:

```python
from flagquantum.simulation.density_matrix import density_matrix_from_ir

rho = density_matrix_from_ir(ir, device="cuda", checkpoint_interval=12)
```

The non-reentrant Torch checkpoint path supports `torch.autograd.grad`.
It retains segment inputs and replays operations as needed for backward.
Keep the IR and its tensor values unchanged until differentiation finishes.
Classically controlled circuits and dynamic instructions require the default
path. Each segment boundary may retain a full density matrix, so smaller
intervals can increase memory use. Measure both peak allocation and time
for the actual circuit.

## Fixed-map specialization

With fusion enabled, replay inspects frozen matrices during preparation.
This may synchronize small device-to-host copies. Shared CX, CZ and diagonal
matrices can use dedicated in-place updates on private graph storage. For
large matrices the planner retains the dense kernel for low-bit swaps,
general diagonals and short Kraus lists. An initial layer covering each
wire exactly once with equal, normalized first-column entries can initialize
the entire density matrix with one scalar fill. Every output still contains
all 4^n elements.

Single-wire channels with a real superoperator separating populations
from coherences admit two independent 2-by-2 maps in the bases (00, 11)
and (01, 10). The planner composes consecutive eligible channels in
execution order when a direct product would exceed four Kraus terms.
This includes common combinations of Pauli noise, amplitude damping and
phase damping. The structural check uses the supplied matrices, without
thresholding small nonzero coefficients. Parameters bound for replay
remain fusion boundaries. Use `fuse=False` to disable these optimizations.

## Three- and four-wire fusion in static replay

With fusion enabled, a run of at least three fixed two-wire gates can be
compiled when every matrix has exactly one nonzero in each row and column.
Examples include CX networks, CZ and ZZ phase layers. The planner composes
the ordered operators in blocks covering at most four wires, then combines
their basis permutations and complex weights in a lookup table with one
entry per basis index. This avoids a full-system operator. Each density
element reads the corresponding pair of source indices and applies the
row weight and conjugated column weight. Channels, variable rotations and
batched operators break a run. Unsupported runs keep the local path.

Diagonal runs update the private graph buffer in place. Other runs use a
gather on small registers. At 14 or more wires, two involutions implement
the permutation in place, with the phases applied during the second pass.
Each table uses three FP32 values per basis index. Preparation can include
CPU permutation processing and device synchronization. Measure preparation
separately when deciding whether to reuse a fixed plan.

## Training with changing rotation angles

`prepare_density_training` captures a scalar objective and its first derivatives
on a single CUDA stream. The circuit topology is fixed. Every call supplies
a float32 vector with one angle per selected RX, RY or RZ position, in the
specified order. Other matrices are frozen snapshots. The plan returns a
detached scalar and a detached gradient, both independent of future calls.
The caller owns parameter updates. This interface supports one complex64
density matrix per call.

```python
import torch
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.simulation.density_matrix import prepare_density_training

ir = CircuitIR(2, (
    Instruction("ry", (0,), params={"theta": 0.0}),
    Instruction("cx", (0, 1)),
    Instruction("rx", (1,), params={"theta": 0.0}),
))
theta = torch.tensor([0.3, 0.4], device="cuda", requires_grad=True)
optimizer = torch.optim.SGD([theta], lr=0.1)
plan = prepare_density_training(
    ir, parameter_indices=(0, 2), loss_fn=lambda rho: rho[0, 0, 0].real
)
for _ in range(8):
    optimizer.zero_grad(set_to_none=True)
    value, theta.grad = plan(theta)
    optimizer.step()
```

Prepare outside capture. Use the preparation stream for every call. The
objective runs during setup with zero angles and must be graph-safe, without
host reads, parameter-dependent Python branching or external trainable
values. Keep captured tensors alive. Rebuild after changing the topology,
fixed inputs or objective. Use `fuse=False` to profile the graph without
unitary fusion. Use `density_matrix_from_ir` with regular autograd for
higher derivatives, trainable Kraus operators or checkpointing.

## Hermitian lower-triangle inference

`packed_density_from_ir` starts directly in packed storage and evolves a
single static CUDA complex64 or complex128 density matrix. It supports 1 through 17 wires,
one-wire operators with up to four Kraus terms, and two-wire operators with
up to two terms. Supply fixed parameters and no classical control. This path
is inference-only and does not use the training graph.

```python
from flagquantum.simulation.density_matrix import packed_density_from_ir

packed = packed_density_from_ir(ir)
probabilities = packed.diagonal()
first_rows = packed.rows(0, 2)
```

For dimension D, the read-only lower triangle contains D(D+1)/2 complex
entries. Set the IR dtype to `"complex128"` to keep complex coefficients
and storage in double precision. For 16 wires this takes 32 GiB plus
512 KiB, excluding working memory. In double precision, adjacent maps on
one wire can share a Kraus update and fixed two-wire sequences whose
product is diagonal can share a packed diagonal pass. Set `fuse=False`
to preserve the original operation boundaries.

Use `packed.rows(start, stop)` for bounded reads. Calling `packed.to_dense()`
allocates another D-by-D matrix on the same GPU. To avoid that allocation,
use `packed.to_dense(return_cpu=True)` to expand 64 rows at a time into
a CPU tensor of shape (1, D, D). The host still needs 64 GiB for a 16-wire
complex128 result. For repeated exports, keep the first output and use
`next_packed.copy_to_cpu(output)` to overwrite the same contiguous CPU
buffer. Do not reuse a buffer that a downstream consumer is still reading.
A 17-wire complex128 triangle alone exceeds 128 GiB.

## Differentiable packed probabilities

For a single static CUDA complex64 circuit with up to 16 wires, use a
float32 vector containing one angle per selected native RX, RY or RZ.
The output contains all computational-basis probabilities in IR order.
Ordinary PyTorch losses may consume them.

```python
import torch
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.simulation.density_matrix import packed_probabilities

ir = CircuitIR(3, (
    Instruction("ry", (0,), params={"theta": 0.0}),
    Instruction("cx", (0, 2)),
    Instruction("rx", (2,), params={"theta": 0.0}),
))
angles = torch.tensor([0.8, 0.4], device="cuda", requires_grad=True)
optimizer = torch.optim.SGD([angles], lr=0.1)
optimizer.zero_grad(set_to_none=True)
probabilities = packed_probabilities(ir, angles, parameter_indices=(0, 2))
loss = 1 - probabilities[0]
loss.backward()
optimizer.step()
```

Backward propagates the diagonal loss derivative through the adjoint
channels. It recomputes the input of each selected gate and evaluates its
local derivative as a signed pair of shifted sandwiches in one kernel.
The Hermitian inner product counts off-diagonal entries twice. This keeps
two triangles live during backward, at the cost of prefix recomputation
that can be quadratic in circuit length. Only first-order derivatives of
the selected angles are supported. Other gates and channel matrices are
fixed. The static packed operator limits above still apply.

## Single-GPU probability replay

For repeated exact probabilities or scalar objectives on a fixed noisy
circuit, capture a probability plan on one CUDA stream. This API needs no
process group. It uses conditional density matrices and an early readout
order. It does not compute the full final density matrix. Preparation
copies fixed gates and channels, warms up kernels and captures a CUDA graph.
Measure setup separately when estimating the benefit for short workloads.

```python
import torch
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.simulation.density_matrix import prepare_probability_replay

ir = CircuitIR(2, (
    Instruction("ry", (0,), params={"theta": 0.0}),
    Instruction("cx", (0, 1)),
), dtype="complex128")
probabilities = prepare_probability_replay(ir, parameter_indices=(0,))
train = prepare_probability_replay(
    ir, parameter_indices=(0,), loss_fn=lambda p: (p[3] - 0.7).square()
)
angles = torch.tensor([0.6], dtype=torch.float64, device="cuda")
p = probabilities(angles)
value, gradient = train(angles)
angles.add_(gradient, alpha=-0.1)
```

Use detached float32 inputs for complex64 IR or detached float64 inputs
for complex128 IR. Every replay reads the current angles in the specified
RX, RY or RZ slot order and returns independent device tensors. The loss
must be a capture-safe function of the probability vector and fixed
device inputs. It must return a real CUDA scalar. Only first derivatives
are provided. Keep captured inputs alive and replay on the preparation
stream. A new topology, objective or fixed channel requires a new plan.

The experimental API handles 1 to 16 wires, one sample, at least one
rotation slot and one bounded readout batch. It accepts one- or two-wire
operators with up to four or two Kraus terms respectively. It raises a
validation error for schedules requiring multiple batches.

## Experimental single-node sharded inference and gradients

Use `torchrun --standalone --nproc-per-node=4 example.py` on four CUDA
devices. Packed inference with `sharded_density_from_ir` supports two,
four or eight NCCL ranks for complex64 and complex128. The training
example below requires four or eight ranks. Each process must set its
own device and initialize the same NCCL
world. All ranks must supply the same IR with identical fixed parameters
and call collectives in the same order. The following example is the body
of the worker script.

```python
import os
import torch
import torch.distributed as dist
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.simulation.density_matrix.torch.sharded import sharded_density_from_ir

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
try:
    ir = CircuitIR(5, (Instruction("h", (0,)), Instruction("cx", (0, 4))))
    shard = sharded_density_from_ir(ir)
    trace = shard.trace()
    first_rows = shard.rows(0, 2)
finally:
    dist.destroy_process_group()
```

The last two wires use a basis of 16 Pauli products in I, X, Y, Z order.
The coefficient of each product is a packed Hermitian matrix on the other
wires. Each rank owns a consecutive group of 16 / world_size
products. Gates on the high register run locally. Tiled NCCL all-to-all
exchanges regroup coefficients by spectator index and restore ownership
after each transfer. An arbitrary two-wire gate can span both registers
in either operand order. Inference composes compatible adjacent transfers
by default. Set `fuse=False` to separate them. The `exchange_bytes` field
estimates logical bytes sent per rank during evolution, including padding.
Both `trace()` and `rows(start, stop)` are collective. Read at most 128
rows per call with identical bounds on all ranks.

For training, replace the contents of the try block above with the following
code. Each process runs the same optimizer and evaluates the same objective.

```python
from flagquantum.simulation.density_matrix.torch.sharded_grad import sharded_probabilities

angles = torch.tensor([0.6], device="cuda", requires_grad=True)
ir = CircuitIR(5, (Instruction("ry", (0,), params={"theta": 0.6}),
                   Instruction("cx", (0, 4))))
optimizer = torch.optim.SGD([angles], lr=0.1)
for _ in range(3):
    optimizer.zero_grad(set_to_none=True)
    probs = sharded_probabilities(ir, angles, parameter_indices=(0,))
    probs[-1].backward()
    optimizer.step()
```

The indices select RX, RY or RZ instructions whose angles come from the
local float32 vector. Probabilities and first derivatives are replicated.
Do not reduce the gradients again.

The probability interface also accepts a one-rank NCCL group. For
complex128 IR pass float64 angles and full-precision fixed matrices.
Double precision, a single rank or more than 18 wires each require
a bounded early readout plan. It raises an
error without attempting a full density allocation if no such plan fits.
For example, launch the training example with one process per node on a
single GPU. Sharded full density rows require two, four or eight ranks.

When selected rotations span more than four distinct wires, or when
early readout is required, the probability
backend compares natural and reversed wire orders with a greedy order
that minimizes the number of live wires after adding each readout's
dependencies. It prefers fewer sequential batches, then lower estimated
total and peak element counts.
It executes each channel only after its predecessors on both wires. After the
last channel on a wire, only the two diagonal blocks can influence the final
probabilities. Each block stays unnormalized. Other wires keep separate row
and column indices until their own readout. The first log2(world_size)
bits in the chosen order select the rank. Further bits can split each
rank into sequential batches of disjoint output labels. After gathering probabilities
the backend restores computational basis order. Backward applies the
inverse permutation to the loss cotangent and differentiates one batch
at a time, accumulating the partial gradients before one collective sum.
This path is exact up to arithmetic precision, uses no samples and does not
materialize a final full-register density matrix.

The schedule is limited to 256 instructions. Through 18 wires the planner
allows up to 8 batches per rank with 2**22 estimated complex elements per
event and 2**24 summed over a batch. For 19 to 24 wires the limits are
64 batches, 2**25 elements per event and 2**27 per batch. Output storage
alone requires a replicated float32 vector of length 2**n_qubits. These are dispatch heuristics, not allocation guarantees.
The checkpoint limit only applies to the packed replay path. Circuits with
many simultaneously active wires may still need exponential storage.

If this schedule is skipped, the backend checks the suffix starting at the first
selected rotation. If that suffix has at most 64 instructions, touches
at most four wires including the final two layout wires, and has at
least one spectator sector per rank, a principal-block path is used.
The fixed prefix still evolves a full packed density shard per rank.
Every suffix channel acts as the identity on spectator wires. Thus
the output diagonal for a spectator label depends only on the principal
block with that same label on both axes, even for an entangled prefix.
These blocks retain their original weights and are never renormalized.
A reduce-scatter combines Pauli contributions and gives each rank a
disjoint batch. A gather restores probability ordering. Backward replays
the local channels with autograd and sums the angle gradients once.
The block path does not retain full snapshots or use the checkpoint limit.
It cannot return arbitrary final coherences. Use sharded_density_from_ir
for full density rows. For complex64 comparisons, disable TF32 in
environments that force it on, e.g. set NVIDIA_TF32_OVERRIDE=0 before launch.

For other circuits, backward uses two working shards per rank.
By default, up to three additional packed snapshots are saved at evenly
spaced parameter boundaries. Each derivative replays from the nearest
preceding snapshot. All ranks use the same budget, limited by the smallest
estimated available memory. Pass `max_checkpoints=0` on every rank to replay
from the initial density and avoid snapshot storage. A dense snapshot
costs `8 * (16 // world_size) * d * (d + 1) // 2` bytes per rank, where
`d = 2 ** (n_qubits - 2)`. For prefixes touching at most ten high wires
and leaving at least one high wire untouched, only the lower triangle on
the touched wires and its int64 packed addresses are retained. With k
touched high wires this takes `8 * (16 // world_size + 1) * m * (m + 1) // 2`
bytes per rank for `m = 2 ** k`, excluding allocator rounding. Untouched
wires remain in the initial zero projector. Restoration zeroes scratch
before scattering these entries. No value threshold or quantization is
used. If the proposed snapshots exceed the budget, the implementation
falls back to fewer dense checkpoints or prefix replay.
Consecutive operations on the final two wires
share an exchange within a replay, forward or adjoint segment. Release any
unused inference shard before training. Capacity depends on available
memory and allocator fragmentation.

This experimental implementation supports static single-sample complex64
and complex128 density inference on 3 to 18 wires (up to 24 for eligible probabilities and
gradients), with up to four fixed Kraus terms on one wire
or two on two wires. No production readiness or scaling claim is implied.
