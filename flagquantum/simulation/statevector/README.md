# Statevector numerics

This package owns dense statevector numerical algorithms. It does not choose
devices, plan shards, perform distributed communication, or assemble Runtime
evidence.

- Start in `local.py` for initial-state construction, the local execution loop,
  dense observables, and sampling.
- Start in `instruction.py` for gate application, layout, matrix composition,
  fusion, and rank-local tensor operations.
- For Triton matrix evolution, follow the dependency order. `triton/schedule.py`
  orders gates and selects factor schedules. `triton/tiles.py` compares candidate
  tiles and dense regions using the cost tables in `triton/cost.py`.
  `triton/program.py` executes the selected steps, handles gradients, and records
  successful launches for future cost estimates. Keep scheduling independent of
  the execution loop.
- Start in `batching.py` for parameter windows and rotation-region angle packing.
  Compiled real scalar slots with matching dtype/device are packed together;
  other forms retain the existing per-gate parameter conversion and validation.
- Start in `two_qubit_cpu.py` for the CPU kernels that apply a dense two-qubit
  gate directly to the contiguous four-amplitude blocks of an index-adjacent
  qubit pair.
- Start in `adjoint.py` for local adjoint and gradient primitives.
- Start in `noisy.py` for one already-lowered batch of noisy trajectories.
- Start in `split_real_imag.py` for split-storage FP32 and selective
  Double-Single numerical primitives.
- Start in `double_single.py` for full Double-Single state evolution,
  normalization, and observable reduction.
- Start in `double_single_host_gates.py` for explicit CPU reference gate
  encoding.
- Start in `double_single_device_gates.py` for device-resident FP32 gate
  encoding without host fallback.
- Start in `small.py` for specialized exact kernels limited to very small,
  deep statevector workloads.
- The stable user entry points remain `fq.Circuit`, `fq.plan`, and `fq.run`.

For a small parameter-binding change, run
`python -m pytest tests/unit/test_statevector_bound_rotation_regions.py -q`.
It exercises ordinary Module Adam updates with shared nonlinear parameters,
trainable features and scalar broadcasting against the unpacked implementation,
plus vector/cast/constant handling and malformed batch refusal. Use the existing
`python -m benchmarks.module_execution_matrix --output /tmp/fq-module-matrix`
for public-entry timing; an internal packing microbenchmark alone does not
establish ordinary training performance.

Dynamic trajectory collapse is implemented in `measurement_ops.py`; one static
Instruction acts through `instruction.py`. Runtime supplies its generator and
coordinates feedback/shot lifecycles. Simulation does not choose seeds or
controllers. Forward/reverse local block composition shares the numerical tensor
product in `simulation/gate_matrix.py`; admissibility and scratch evidence stay
with their Runtime sweeps. Start with `tests/test_dynamic_circuit.py` and
`tests/test_dynamic_conformance.py` for the trajectory path.

## Internal helper ownership

Import readout from `measurement_ops.py`, dense/diagonal actions from their
CPU or dispatch modules, and compiled step records from `program.py`.
`local.py` and `operations.py` retain execution/compilation and their actual
dependencies; they do not re-export unused helpers for consumers.
Run the sample-request, single-wire, diagonal-catalog and operations-numerics
scenarios when updating these imports. Existing algorithm and dispatch
assertions remain authoritative.

## Experimental CUDA Graph replay

Set `FQ_CUDA_STATEVECTOR_GRAPH=1` and run an existing `fq.plan(circuit)` inside
`torch.inference_mode()` to enable CUDA Graph replay for eligible local
`complex64` statevectors. The first run prepares the plan normally. Its next
run in the same context captures the prepared single-batch program. The
supported program consists of cached constant single-qubit matrices and CNOT
sequences executed by Triton from the zero state.

The plan keeps one capture and its buffers in process memory. Changing the
caller stream or other preparation context requires a new warmup and capture.
Every replay returns an independent state tensor. Explicit state inputs,
tensor gate parameters, active autocast, and other programs use eager execution.
If PyTorch rejects a pageable host transfer during capture, execution resumes
in eager mode after the capture closes and its stream synchronizes. The
current preparation remembers the refusal and skips further capture attempts.
Capture finalization or synchronization failures propagate to the caller.

## Final trajectory sampling

`measurement_ops.py` also owns the single and batched final-trajectory draws.
Runtime supplies the state and explicit generator, then applies readout noise,
frame corrections and feedback/evidence policy. The distinct original
multinomial defaults and output shapes are preserved.

## Weighted observable scalar

`adjoint.py::_weighted_observable_expectation` owns the existing native attempt
and Tensor fallback for an already-owned real diagonal. Cache admission,
allocation, eviction and lifecycle stay in Runtime; the public native provider
and its ABI are unchanged.

## JAX in-process shard updates

`jax/kernels.py::jax_apply_gate_to_shard_arrays` applies an already-admitted
diagonal or dense gate to a complete in-process collection of shard arrays.
It owns basis grouping, diagonal factors, matrix multiplication, functional
updates and the existing missing-amplitude refusal. It neither creates Runtime
shard records nor chooses devices, ranks, transport or claimability. Runtime
validates the gate shape and reconstructs records with the original index and
shard metadata references. This development calculation is not a collective.

Start with `tests/unit/test_jax_shard_gate_numerical_ownership.py` for dense
forward/gradient parity, missing coverage, metadata preservation and replacement
of the numerical implementation without modifying the Runtime consumer.


## Fixed CPU Toffoli

`reversible_cpu.py` owns the exact control-selected target permutation for a
fixed Toffoli. `operations.py` dispatches fixed CPU gates and `local.py` tracks
whether the state buffer belongs to the executor. Only owned, nondifferentiable
states reuse storage; caller inputs and gradient graphs are preserved. An
explicit matrix retains its matrix path and GPU execution retains catalog
admission. Run `python -m pytest tests/unit/test_statevector_reversible_cpu.py -q`
for all four-wire placements, basis states, strided/conjugate gradients and the
public circuit chain. `fq.Circuit(3).x(0).x(1).ccx(0,1,2).state()` has its only
nonzero amplitude at index seven. The original Maxwell workflow is exercised
without changing any phase row, wire, operation or numerical assertion.


## Dense and diagonal matrix selection

Apply one already-built gate matrix with the kernel that fits it.

``_apply_matrix`` lays the state out, permutes the gate's qubits to the front
and permutes back, which a single-qubit gate does not need.
``_apply_diagonal_matrix`` keeps the layout but replaces the batched matmul
with an elementwise multiply, which only a diagonal matrix may take.

``uses_diagonal_kernel`` says the matrix is known to be diagonal, so the
diagonal kernel is available here. It is not a preference: where the
elementwise single-qubit kernel applies as well, that kernel wins, because it
drops the layout permutation the diagonal kernel still pays for, and it
agrees with both of them to under an ulp on every shape measured. It is not
bitwise equal to either, which is why the switch licensing it is off by
default.

## Calibrated Triton CUDA scheduling

The Triton CUDA statevector executor has an offline cost profile for eager,
gradient-free execution with 24–27 qubits on the NVIDIA A100-SXM4-40GB,
Torch 2.13.0+cu126 and Triton 3.7.1. It estimates the cost of each of the
existing four bounded diagonal schedules from launch measurements. The
coefficients reflect state width, kernel family, fusion length, and how many
target wires use the three lowest state-index bits. The estimate includes
small matrix products in fused single-qubit regions.

The weighted state-pass estimate first selects an incumbent. The calibrated
profile can replace it when the predicted gain reaches 1% against an already
optimized incumbent, or 3% and two single-qubit launches against the greedy
schedule. Other configurations use the weighted estimate where bounded search
applies. Compiler selection still uses the device-independent estimate.
Execution performs a table lookup and caches the selected schedule.

Run these on an idle CUDA device using the native Triton CUDA environment.

```bash
python -m benchmarks.statevector_triton_cost_calibration --device cuda:0
python -m benchmarks.statevector_triton_schedule_validation --device cuda:0
python -m benchmarks.statevector_triton_schedule_validation --device cuda:0 --disagreement --repeats 13
```

Each profile row rounds the median across representative wire placements to
the nearest microsecond. Measurements include the warmed launch wrapper
and its device work, excluding the construction of input gate matrices.
The circuit benchmark checks statevectors and the gradient control, reports
how far each selector is from the fastest measured candidate, and times the
first replay after clearing the schedule cache separately from warmed replays.

## Register-resident amplitude tile experiment

The CUDA experiment combines adjacent statevector steps that cover at most
eight gates on two or three active wires and replace at least three existing
state passes. Each Triton program loads independent amplitude tiles into
registers, applies the ordered gates, and writes the final tile once. CNOT
permutes tile lanes, CZ and RZZ scale them, and other one- and two-wire gates
apply their matrices. Wire positions are runtime arguments. The relative gate
pattern is specialized by Triton, so first use of a pattern can incur JIT cost.

Run the experimental modes and the automatic route on an idle CUDA device
with the native Triton CUDA environment.

```bash
python -m benchmarks.statevector_triton_amplitude_tiles --device cuda:0 --repeats 13
```

The modes replay the same FlagQuantum plan and compare the resulting
statevectors. The benchmark measures synchronized wall time and the CUDA stream
event interval. It reports the first replay separately from warmed medians
and counts full-state launches by family. Logical state bytes use one
complex64 load and store per amplitude per full-state launch. Physical DRAM
traffic also depends on access coalescing, repeated loads, and cache reuse.

### Dependency-aware groups and reusable kernels

The experimental dependency planner examines at most 64 instructions from
each seed. It grows connected words of up to eight gates on up to three
wires. Each gate moved forward preserves its order relative to every gate
on a shared wire. The planner compares predicted weighted state passes
against the contiguous tile schedule and selects the dependency schedule
when its estimate is lower.

The specialized tile unrolls its relative gate sequence at compile time.
The reusable tile specializes on active width and launch shape. It accepts
the gate count, gate descriptors, matrix data, and physical wire positions
at runtime. Both execute the gates in order while keeping intermediate
amplitudes on chip. The specialized tile is available through the explicit
benchmark modes.

The benchmark compares the standard and automatic routes with contiguous
specialized tiles, dependency-aware specialized tiles, and dependency-aware
reusable tiles.
It checks full statevector parity and counts distinct tile binaries by their
compiled hash. The count is scoped to amplitude tile kernels.

```bash
python -m benchmarks.statevector_triton_amplitude_tiles --device cuda:0 --repeats 13
TRITON_CACHE_DIR="$(mktemp -d)" python -m benchmarks.statevector_triton_amplitude_tiles --mode dependency-specialized
TRITON_CACHE_DIR="$(mktemp -d)" python -m benchmarks.statevector_triton_amplitude_tiles --mode dependency-generic
```

These benchmark commands measure the standard route before the selected
tile mode. First replay costs include work for the selected mode after
reusing common kernels from earlier replays. To estimate total
time for a known replay count, add first replay wall time to the warmed
median multiplied by the number of remaining replays.


### Automatic A100 tile selection

The regular Triton CUDA route evaluates reusable tiles in eligible eager,
gradient-free 24–27 qubit circuits using the matching A100-SXM4-40GB
profile. It compares the ordinary schedule with one bounded tile
candidate and executes the selected schedule once. The tile estimate uses
the warmed cost by state width, active wire count, low index bits, region
length, and dense two-qubit gate count. A descriptor preparation allowance
covers the first upload of a gate table.

A reusable tile width with no available binary receives a 600 ms JIT
allowance. The policy requires an estimated gain of at least 5% and the time of two
single-qubit launches. A matching disk binary can qualify using an
incremental load allowance when the estimated savings cover it. The
ordinary matrix kernels and reusable tiles both pay the common
Triton CUDA startup on their first use.

```bash
python -m benchmarks.statevector_triton_cost_calibration --tiles-only
python -m benchmarks.statevector_triton_amplitude_tiles --holdout --repeats 9
TRITON_CACHE_DIR="$(mktemp -d)" python -m benchmarks.statevector_triton_amplitude_tiles --case holdout-deep-cold --isolated-mode auto
```

The holdout report includes statevector parity and the fastest measured
candidate. Use a separate process and empty cache for each isolated
mode to compare first execution on an equal cache footing.

### Precomposed dense regions

The calibrated A100 route considers contiguous regions with at least
16 gates and dependency-ordered words with at least four gates on two or
three active wires. The latter use a 64-instruction window and preserve
each wire's original gate order. A gate can cross skipped gates only on
disjoint wires. Pure CNOT and controlled phase words retain their
specialized candidates. The selector compares precomposition, ordinary
execution, and reusable tiles, including preparation and startup.
The precomposed candidate estimates a first-use cost by active width when
the binary needs compilation, no load cost after an in-process launch,
and the same 8 ms load allowance as reusable tiles when the local Triton
cache contains their shared CUDA binary and metadata. The disk check applies to
the calibrated Triton version and its default local cache manager. If the
check cannot establish a hit, the selector uses the compile cost.
Candidate estimates record schedule, preparation, and startup costs
independently. The selector evaluates the possible hit and miss states for
the two supported tile widths using one set of schedule estimates. It reads
the disk cache for a width only when changing that width's cache state can
change the selected execution.

#### Static factor schedules on A100

The A100-SXM4-40GB profile uses measured SM80 costs for 22–27 qubits.
At 23–27 qubits the planner checks for an initial partition with bounded
crossing rank on 64–1,200 instructions. An eligible compact product
subsystem takes precedence. The factor profile does not enable Hopper-only
kernels or CUDA Graph capture.

The partition search computes prefix cut weights for all candidate wire
orders in one batch. For temporal cuts, it scans the two-wire operations
backwards once to record which later operations depend on each edge.
After the crossing budget is exhausted, the union of those dependencies
gives the exact set of operations requiring full-state execution. This
preserves the forward scan's scoring and tie order within the 1,200
instruction search bound.

When no cut or phase layer schedule applies, the full-state path can
precompose scalar one- and two-wire gates for circuits with at least 32
instructions and eight two-wire gates. It plans at most 1,200 instructions
at a time. Each window consumes the previous output in logical wire order,
including a final window with just one gate. Only the first window starts
from the zero state. Disjoint factors can share a pass within a window.
If a required kernel is unavailable, execution restarts from the original
program. The four-entry matrix cache can evict earlier windows during replay.

Reproduce the cost table with
`python -m benchmarks.statevector_triton_factor_calibration N` for each
width on an idle A100 with the release bundle. Times are in microseconds.
The executor verifies the required binaries before using a schedule and
can fall back to the existing matrix path when artifacts are missing.

#### Optional offline SM80 kernels

The three-wire runtime tile can also load a supplied CUBIN through the
CUDA Driver API. The artifact must match the kernel source, ABI, target,
and Triton version. The selector can then price it as a reusable binary.
Pure offline dense schedules can launch on the current PyTorch stream
without initializing the Triton CUDA launcher.

Build on SM80 with Triton 3.7.1 and point a fresh process at the output
directory.

```bash
python -m flagquantum.simulation.kernels.triton.statevector.build_runtime_tile_aot artifacts/sm80
python -m flagquantum.simulation.kernels.triton.statevector.build_runtime_tile_aot artifacts/sm80 --kind dense
python -m flagquantum.simulation.kernels.triton.statevector.build_runtime_tile_aot artifacts/sm80 --kind inplace
python -m flagquantum.simulation.kernels.triton.statevector.build_runtime_tile_aot artifacts/sm80 --kind product-prefix
python -m flagquantum.simulation.kernels.triton.statevector.build_runtime_tile_aot artifacts/sm80 --kind product-expansion
python -m flagquantum.simulation.kernels.triton.statevector.build_runtime_tile_aot artifacts/sm80 --kind wide-matrices
python -m flagquantum.simulation.kernels.triton.statevector.build_runtime_tile_aot artifacts/sm80 --kind small-matrices
FQ_TRITON_AOT_DIRECTORY=artifacts/sm80 TRITON_CACHE_DIR="$(mktemp -d)" python run_circuit.py
```

Distribute each CUBIN with its matching JSON manifest. Deployments can
also place them in `flagquantum/simulation/kernels/triton/statevector/_cuda_aot`
inside the installed Python package for default discovery. The regular
wheel requires no artifact. Debug and instrumented kernel launches use the
Triton launcher.

The optional `--kind small-matrices` bundle contains `matrix_sm80_w1`
and `matrix_sm80_w2`. The same binaries accept different circuit sizes,
ordered wire positions and complex64 gate matrices as runtime inputs.
The calibrated CUDA planner can also fold unary predecessors on both
operands into a two-wire region. It preserves wire dependencies and prices
that region alongside the ordinary and three-wire schedules. One- and
two-wire CUDA updates up to 30 qubits can reuse runtime-position JIT
kernels. The generic matrix path uses 64-bit amplitude indexing above
30 qubits. Controlled-phase gates also participate in the dependency-aware
diagonal regions used for CUDA statevector simulation.

On the calibrated 28- to 31-qubit A100 route, the planner also prices pair-only
fusion using measured matrix and paired unary launch costs. It checks that
two state buffers fit before selecting the plan. The grouped CUDA kernel
loads four amplitudes per group and shares those loads across four outputs.
The 31-qubit runtime kernels use 64-bit addressing. A sealed plan that has
already executed may amortize a two-wire JIT launch over repeated execution.

An eager 28- to 31-qubit plan can execute consecutive, disjoint two-wire
regions in one factorized CUDA update. The kernel loads each group of 16
amplitudes and applies two separate 4×4 matrices. The calibrated selector
compares the fused layout with the two individual passes. Layouts with
three or more consecutive active low index bits use the individual passes.
The optional `--kind wide-matrices` bundle covers four-wire factor pairs,
grouped two-wire updates, and remaining single one- and two-wire updates.
The executor resolves every kernel used by the plan before allocating the
state. A missing or incompatible artifact selects the existing JIT route.

Repeated execution of a sealed 28- to 31-qubit plan can use six-wire
updates. These fuse three consecutive two-wire regions with disjoint
operands. The selector compares measured one-, two-, and three-region
costs over the remaining sequence. A matching six-wire artifact in the
wide-matrices bundle also supports the first execution. Older bundles can
use four-wire AOT on the first execution and compile the reusable six-wire
runtime kernel when a later execution selects it.
The current bundle adds eight-wire updates. These apply four disjoint 4×4
matrices to groups of 256 amplitudes, reusing the loaded amplitudes across
all four factors. The measured A100 cost table covers layouts with at most
one active bit among the three lowest index bits. The selector compares
unfused two-wire regions and four-, six-, and eight-wire updates across the
plan. A bundle without the eight-wire artifact can still execute the
previous six-wire offline schedule. Without matching offline kernels,
repeated execution can use the runtime eight-wire kernel when the weighted
schedule selects it.

For an eager 28- to 31-qubit execution from the zero state, the
wide-matrices bundle can initialize the state from a prefix of at least
eight precomposed two-wire regions. Disjoint regions contribute their
first columns directly. If the disjoint prefix is too short, the planner
can evaluate overlapping regions in independent connected components
of up to eight wires. It stops before joining components that exceed
that limit or can no longer fit within two 16-wire tables. The executor
writes the full state once, with untouched wires initialized to zero.
It verifies the initializer and the remaining offline kernels before
choosing the prefix route. Existing bundles can execute the original
schedule when they lack the initializer.

For small circuits, the A100-SXM4-40GB route uses the small-matrix artifacts
for a complete ordinary matrix schedule
of at most 11 gates on at most 12 qubits. A missing or incompatible
artifact for any required width, matrix gradients, and CUDA graph capture
use the existing JIT route. The artifacts bypass Triton's JIT cache lookup,
including on the first call with an empty JIT cache.
New small-matrix manifests carry a SHA-256 digest of the installed kernel
source. In a fresh process with the matching upstream Triton distribution
and default compilation settings, the loader can verify and launch the
artifact without importing Triton. Older manifests still use the Triton
source key. An active Triton runtime is checked for debug settings and
hooks before a precompiled launch.

The optional `--kind dense` bundle applies a single 8×8 matrix
without reading a gate descriptor or dispatching a gate word. It takes
precedence for eligible precomposed three-wire regions. The
`dense_tile_sm80_w3` binary groups threads by neighboring amplitudes.
The `strided_tile_sm80_w3` binary instead groups threads by neighboring
tiles when all active bits are above the lowest three. The bundle can be
installed on its own. Its availability does not lower the estimated
startup cost of the shared runtime gate-word kernel.

Place the optional `--kind inplace` bundle alongside the dense artifacts
to reuse the local executor's private complex64 state buffer for supported
three-wire matrix updates. Each kernel owns disjoint amplitude groups and
loads its input amplitudes before writing them. Capture, live gradients,
and unsupported or missing artifacts use the existing update path.
A schedule with other out-of-place gates can still need a second full
state buffer.

For regions confined to the lowest two or three state index bits, the
selector can also price a CUDA BLAS candidate. The state can be viewed as
rows of four or eight contiguous amplitudes and multiplied by the
transposed precomposed matrix. Its estimate includes a first-use BLAS
allowance, and executing this candidate needs no Triton JIT. The
candidate uses a view of the existing state layout and applies only to
the contiguous low bits.

Planning checks the selected NVIDIA device and whether the Triton package
is installed. CUDA execution validates the actual target before launching
a Triton kernel. A program fully covered by CUDA BLAS fusion or
product-state materialization can finish without initializing the Triton
driver.

The executor constructs the 4×4 or 8×8 product before preparing individual
device matrices. It multiplies the gates in application order with a
complex128 accumulator and uploads the final complex64 matrix. The per-device
cache includes the ordered operators, relative wires, and bound scalar values.
Changing a bound value produces a distinct cache key. Programs carrying
explicit matrices or tensor-valued parameters use the existing execution
paths. The shared width-specific Triton binary remains available for dense
regions without a compatible dedicated artifact. Automatic precomposition applies to eager
complex64 execution on the calibrated A100 configuration.

To reproduce the launch calibration and ordinary-route check:

```bash
python -m benchmarks.statevector_triton_cost_calibration --dense-only
python -m benchmarks.statevector_triton_amplitude_tiles --holdout --repeats 9
```

### Direct product-state initialization

On the calibrated A100 route, an eager zero-state program with scalar gate
parameters can consume its leading single-qubit gates on the host. The
prefix must cover at least eight distinct wires. Each wire retains its
original gate order and untouched wires retain their zero-state factor.

A uniform prefix initializes the device with a single complex fill. A
general product prefix uploads two cached half-state factors and writes the
full state in one CUDA outer product. The cache key includes the bound
scalar values. The executor then plans and runs the rest of the circuit
from this initialized state, including any selected precomposed region.
Both initialization paths use existing PyTorch CUDA operations and share
the same statevector ordering as the gate executor.

An admitted product prefix can also absorb complete leading precomposed
regions in the selected dependency order. With uniform spectator factors,
the host evolves each connected component on at most eight wires and
combines up to 14 active wires into a compact table before one full-state
write. The optional `--kind product-prefix` bundle extends absorption when
the components fit into two tables of at most 14 wires each. On this route,
components of up to 13 wires can consume three-wire fusion regions through
local matrix contractions on their compact amplitudes. The Triton kernel
uses the original state index to read both tables and writes each amplitude
once. Without a compatible bundle, the executor uses the single-table limit.
Nonuniform spectators use the existing contiguous low-bit layout when it
applies. The remaining regions evolve the materialized state in the selected
order.

When only one three-wire precomposed region remains and the indexed prefix
and final region together fit on at most 19 active wires, the executor can
apply its in-place artifact to a private compact state before broadcasting
uniform spectators. This path requires at least three spectator wires and
compatible indexed-product and in-place artifacts.
The optional `--kind product-expansion` artifact writes the finished state
using the original wire order and packed complex amplitudes. Without it the
executor expands the same compact state through PyTorch.

When the remaining scalar gate word has at least 16 gates and touches at
most three wires, the executor can evolve just those wires on the host.
The other wires retain their prefix factors. Uniform spectator factors
allow a broadcast copy even when the active wires are separated in the
state index. General spectator factors are supported when the active wires
are the contiguous lowest bits, using two compact tables and one outer
product. These paths materialize the full state only after the active
subsystem has evolved. Other layouts use the regular prefix and gate
executor.

For a tail with several disconnected interaction components, each
component preserves its own gate order after the product prefix.
The partition route requires every component to fit on at most three
wires and a cut in the original state-index order that keeps every
component intact. Each side of the cut has at most 14 wires. The host
assembles the two compact tables, and a single CUDA outer product writes
the result. Circuits with larger components or without a suitable cut
use the existing gate schedule.
