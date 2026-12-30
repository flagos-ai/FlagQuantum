# Two-site DMRG on open chains

Use the experimental solver to minimize a static spin Hamiltonian.
For two spins with unit antiferromagnetic Pauli couplings the singlet energy is −3.

```python
import flagquantum as fq
from flagquantum.algorithms.many_body.spin import heisenberg_chain_hamiltonian

h = heisenberg_chain_hamiltonian(2)
result = fq.experimental.simulation.run_dmrg(h, n_qubits=2, max_bond=4)
assert result.converged
assert abs(result.energy + 3.0) < 1e-8
print(result.energy_history, result.energy_variance)
```

A sweep visits each bond from left to right and then from right to left.
The result records the normalized energy after both passes, the largest
pre-truncation local Ritz residual and the sum of squared discarded singular
values per sweep. The energy is the Rayleigh quotient
`<psi|H|psi> / <psi|psi>`. The final variance is
`||(H - E) psi||² / <psi|psi>`. The solver never constructs the full
statevector or Hamiltonian.

The requested `dtype` controls MPS storage, truncation and the Lanczos basis.
It is reported in `result.precision`. With `torch.complex64`, the solver
accumulates the left and right environments in complex128. The unrestricted solver removes a
scalar identity shift from the local operator before casting to complex64
for repeated contractions. This reduces cancellation on long chains.
The shift leaves eigenvectors and residual norms unchanged.

The projected eigensolve and Rayleigh quotients use double precision.
The solver checks the rounded candidate vector against the original
complex128 environments with the same scalar shift. For complex states, the final energy
and variance also use complex128 on the same device. This increases
environment storage and verification cost. It cannot recover information
lost during truncation. A tolerance below the attainable precision of
the stored vector may prevent convergence.

The stopping test requires consecutive sweep energies within the absolute
`tolerance` and every local solve in the last sweep within `local_tolerance`.
Inspect `converged`, `energy_variance` and `discarded_weights` together.
A stable energy at a small bond cap may still have a large variance. An
eigenstate can also be excited. Check multiple seeds and increase `max_bond`
before interpreting a low energy as a ground-state estimate.

Use `initial_state=result.state` to continue from a private copy with the
same device and precision. The new cap must accommodate its bonds. By default
a seeded random product state is used. The first forward pass perturbs the
local solver seeds to explore directions outside an invariant starting
subspace. Set `n_particles` to preserve a chosen U(1) sector.

Supported inputs are real, static Pauli sums with identity, one-site and
adjacent two-site terms on an open chain. Use CPU or one CUDA device,
`torch.complex128` or `torch.complex64`. For single precision, start with
`tolerance=1e-5` and `local_tolerance=1e-5` and check residuals against the
energy scale. Gradients, batching, arbitrary long-range interactions and
multi-node execution are unsupported. The experimental API may change.

## Fix particle number with U(1) blocks

Use `n_particles=k` to search only computational basis states with exactly
`k` ones. A zero is spin up and a one is spin down, so total spin along Z
is `n_qubits / 2 - k` in units of ℏ. Extreme sectors 0 and `n_qubits` are
valid. Omit the argument for the usual unrestricted MPS.

```python
import flagquantum as fq
from flagquantum.algorithms.many_body.spin import heisenberg_chain_hamiltonian

h = heisenberg_chain_hamiltonian(8)
r = fq.experimental.simulation.run_dmrg(
    h, n_qubits=8, n_particles=3, max_bond=16, solver="thick_restart",
)
print(r.converged, round(r.energy, 8))
print(r.state.stored_elements, r.state.dense_elements)
```

This gives energy about −11.92896195 in the three-particle sector. The
unrestricted minimum is lower. Always compare to a reference in the same
sector. The benchmark below diagonalizes the corresponding submatrix of
dimension 56 on CPU after solver timing. Dense reference checks are limited
to ten sites.

```sh
python -m benchmarks.runners.tn.benchmark_dmrg --model heisenberg --sites 8 --particles 3 --bond 16 --solver thick_restart --exact --output /tmp/sector.json
```

The block path accepts identity shifts, on-site Z, adjacent ZZ, XX + YY
and XY − YX terms with real, site-dependent coefficients. It sums repeated
strings and checks each bond for equal XX and YY coefficients and opposite
XY and YX coefficients. A transverse X field or an isolated XX term raises
an error. The solver never projects away a symmetry-breaking term.

Each site stores matrices keyed by incoming charge and physical bit. An
outgoing charge equals their sum. Initialization uses seeded paths with
one vector per retained feasible charge. A two-site update includes all
compatible intermediate charges, even ones absent from the previous bond.
It solves only for the allowed blocks. On CUDA, bounded batches of small
complex128 contractions can use padded matrix products. Large complex128 windows group contributions that share an exterior
overlap, applying it once per group. Only exact identity matrices are
skipped. Complex64 uses individual block products. Complex states use complex128
for environments, verification and the final QR variance contraction. The block iteration
omits the additional local centering used by the unrestricted solver.

Each middle charge has its own SVD. All singular values then compete for
one global `max_bond` limit and cutoff. At least one value survives. A
zero cutoff preserves zero singular values within the limit. The
`gesvd` and `auto` settings both use standard block SVD when truncation
is possible. With zero cutoff and enough space for every block rank,
the split uses an identity gauge or reduced QR. The `split_counts` keys
`u1_exact`, `u1_svd` and `u1_gram_eigh_fp64` count two-site updates.
The Gram count includes mixed updates with at least one Gram block.
In distributed mode the method counts describe the local blocks on each rank.
Small caps can remove physically important sectors from a virtual bond.
Check the final energy variance even when the particle count is exact and
the stopping test passes.

For a restart, pass `initial_state=r.state` with the same `n_particles`,
precision, device and a sufficient cap. The solver validates and copies
the right-canonical blocks. Unlabelled MPS inputs are rejected. To use
existing MPS observables, explicitly expand the virtual bonds with
`r.state.to_mps()`. This creates an independent MPS and costs additional
memory. It does not construct a statevector.

The result dictionary reports the final stored element count and the
equivalent dense count at exactly the same bond dimensions. The
`peak_window_elements` and `peak_dense_window_elements` fields give the
separate maxima over visited two-site windows. These counts exclude
workspace and metadata. Compare benchmark `peak_allocated_bytes` and
elapsed time separately. Many small blocks can cost more time than a
single dense matrix product.

### Shard a U(1) sweep on one node

Pass an initialized PyTorch process group explicitly to
`fq.experimental.simulation.run_dmrg`. Every rank must call the solver with
the same valid model, settings and charge layout. Bind each CUDA process to
a different local GPU before initializing NCCL. CPU runs use Gloo. The
caller owns group creation, timeout and teardown. Omitting the group keeps
the single-device path, even under `torchrun`.

| Feature | One device | Single-node process group |
| --- | --- | --- |
| Particle number | Optional | Required |
| Precision | complex64 or complex128 | complex128 or float64 for real operators |
| Local solver | Lanczos, thick restart or Davidson | Lanczos with optional restart |
| Split driver | gesvd, auto or CUDA Gram | gesvd or explicit CUDA Gram |
| Storage | Local | Sharded Krylov basis, split factors, MPS sites and cached environments |

Save the following as `solve.py` and run
`torchrun --standalone --nproc-per-node=2 solve.py` on two GPUs.

```python
import os
import torch
import torch.distributed as dist
import flagquantum as fq
from flagquantum.algorithms.many_body.spin import heisenberg_chain_hamiltonian

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
try:
    result = fq.experimental.simulation.run_dmrg(
        heisenberg_chain_hamiltonian(8),
        n_qubits=8, n_particles=3, device="cuda",
        process_group=dist.group.WORLD,
    )
    assert abs(result.energy + 11.92896195105) < 1e-8
    print(result.energy, result.to_dict()["peak_window_elements_by_rank"])
finally:
    dist.destroy_process_group()
```

Each window assigns whole middle charges to factorization ranks, placing
the largest first on the least loaded rank. The Krylov basis normally uses
the same layout. For windows with at least 2²⁴ elements and a maximum
rank load above 125% of the mean, the solver also tries grouping each
charge by the first or second physical bit. This cuts the charge matrix
into block rows or block columns. It adopts a layout only if it lowers
the largest vector length. A single physical block stays intact.

For a tiled window the solver enumerates actual MPO transitions before
binding the operator. It tries moving tiles closer to their readers, then
allows swaps with tiles on a destination rank. A change must lower the
sum of remote payloads per application without raising the maximum local
vector length. Multiple paths reading one source on the same rank count
once. The global `estimated_halo_avoided_bytes` accumulates that reduction
over operator calls with a persistent binding, relative to the initial layout
of each window. Streamed calls may repeat a read and contribute no estimated savings. Read it on one rank. It does not include factorization transfers
or predict the traffic of a separate run.

Each rank requests the site factors and exterior matrices needed for its
local outputs. A missing physical transition contributes zero. The action
exchanges remote source blocks on each application. Lanczos reduces inner
products, projections and norms. After the solve, only the optimized
vector moves to the factorization ranks and any participating helpers. All ranks use one global
singular-value budget. Each retained pair of site factors stays on the
rank that performed its split.

Splitting a charge can increase communication and change the assignment
of random perturbations. Compare variance and energy across runs since
identical seeds need not produce identical trajectories.

For each new environment layer the ranks first enumerate allowed MPO
transitions using charge labels and matrix shapes. Each output matrix
has one owner. That owner requests the source channels and site blocks
it needs, then contracts its assigned matrices. The action uses the same
approach to read only the boundary matrices required by local outputs.
A block used by several paths on a remote rank travels once per exchange.
Device-local reads reuse storage. The two scalar identity boundaries remain local.

For a large layer, ranks walk the same ordered list of transitions in
batches. Each batch budgets 4 GiB across ranks for source, bra and ket
inputs, counting repeated inputs before deduplication. One transition
can exceed that budget. A block may travel again in a later batch.
Multi-batch updates tile the first matrix product by rows (128 MiB
target) and accumulate the second product into the owned output.
The layer outputs, a single transition and backend workspaces must
still fit on the device.

On CUDA, a completed boundary layer larger than 8 GiB globally moves
to host memory, retaining its distributed ownership. Reads stage only
the requested blocks back to the device. Allow enough host RAM for
the sum of these cached layers. This trades additional copies for
lower GPU residency. The two-site action uses the following separate policy.

The solver streams the effective Hamiltonian on each Lanczos application
if the global charge-compatible window exceeds 48 GiB or any rank would
receive more than 28 GiB for either boundary. All ranks derive this
decision from shared layouts before binding. Each remote matrix counts
once per reader even if it contributes to multiple transitions. On CUDA,
it first moves the two joined site factors to host memory until their
replacement at the split. The maximum local size of this pair appears in
`memory.peak_local_host_pair_bytes` when offloading is active.

The planner packs transitions into the earliest round that fits, keeping
the original accumulation order for each output. For each of the left
boundary, right boundary and vector routes, it budgets 4.5 GiB per rank
for distinct inputs and another 4.5 GiB for outgoing copies. Reading a
block twice on the same rank in one round counts once. Sending it to two
different ranks counts twice on the sender. A single oversized transition
can exceed a budget. The three live inputs, communication buffers, Krylov
basis and output require additional space. Products use row tiles with
a 128 MiB intermediate target.

Each rank reserves up to 5 GiB of logical block space for frequently
used boundary matrices. Any spare capacity goes to matrices used once
per application, since later Lanczos iterations reuse them. The cache
fills on demand and expires with the bound action.
Vector inputs are exchanged afresh on every application.
Read `memory.peak_local_action_cache_bytes` for the largest planned cache
on that rank. Include both `action_sent_bytes` and `halo_sent_bytes`
when measuring traffic. Before scheduling, the owners check overlap
matrices for exact identity and share a mask.
Identity factors require no transfer or multiplication.
Near-identity matrices still use the full contraction. The first application can transfer more than
later applications in the same window.
The default smaller-window path binds the boundary matrices once per solve.

After the last sweep, the solver releases the environment caches. It
contracts the shifted Hamiltonian and MPS inward from both ends. Each
output charge uses its own orthonormal basis on each side. The two halves
meet on the same rank for a given charge. This avoids transferring the
largest residual matrices past the cut. The solver sums matching channels
in tiles of at most 1024 rows before squaring, reduces the squared norm,
and restores the complete MPS on each rank for the return value.

Rank zero supplies warm-start values. First-pass perturbations use
rank-specific streams, so changing the group size can change the trajectory.

For a matched full-sweep comparison, run the following once per group size.

```bash
for ranks in 1 2; do
  torchrun --standalone --nproc-per-node="$ranks" -m benchmarks.runners.tn.dmrg_u1_sharded \
    --bond 4096 --krylov-dim 8 --output "/tmp/dmrg-$ranks"
done
```

Compare the slowest rank and maximum `peak_allocated_bytes` across rank
files. The CUDA allocator measures live PyTorch allocations and excludes
external NCCL allocations. For the largest global window, `rank_ownership`
maps each middle charge to its factorization rank. Each row of
`krylov_ownership` lists incoming charge, first bit, second bit and Krylov
rank, in that order. The middle charge equals incoming charge plus first
bit. The entries of `peak_window_elements_by_rank` count Krylov elements
at that window. The field `tiled_windows` counts updates that changed the
layout across all sweeps.

The independent maxima `memory.peak_local_vector_bytes` and
`memory.peak_local_factor_input_bytes` cover one local Krylov vector and
the local input to factorization respectively. A rank participating in a
two-rank projection counts its own panel plus any ordinary charge blocks.
The field `memory.peak_local_whole_charge_bytes` describes the input size
if every charge stayed on its original factorization rank. These maxima
may occur at different windows. They exclude communication and
decomposition workspaces.
For each of `mps` and `environment`, compare three byte counts under
`memory` during the sweeps. For example, `peak_global_mps_bytes` measures
the largest logical MPS. Summing `local_mps_bytes_at_global_peak` across
ranks recovers that total. The independent `peak_local_mps_bytes` maxima
can occur at different windows. These counts exclude staging buffers,
scalar boundaries, caller inputs and the final result.
Environment counts include cached host tensors. The separate
`peak_local_host_environment_bytes` reports each rank's maximum
offloaded cache size at the sampled sweep boundaries.

### Restart sharded Heisenberg sweeps

By default the diagnostic runs one forward and reverse sweep in float64
with the Gram driver, two Lanczos iterations per window and a fixed seed.
Use a fresh directory on a shared local POSIX filesystem. Set the same
directory, PyTorch version, device type, rank count and solver settings
on restart. Only load checkpoints produced by a trusted run.

```bash
run_sweep() {
    torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29401 \
        -m benchmarks.runners.tn.dmrg_u1_resume --device cpu --bond 8 \
        --output ./sweep-checkpoint "$@"
}
run_sweep --until 4
run_sweep --resume --until 10
run_sweep --resume
run_sweep --resume --sweeps 2
```

Here `--until` is an absolute number of completed window updates. A bond
cap of 8 gives eight sites and fourteen updates per sweep. The final
command extends the completed first sweep to a total of two sweeps.
Only the first forward pass perturbs the initial state. For the 36-site case,
use `--bond 131072 --device cuda` with eight workers and allow space for
all distributed site tensors plus both versions of the pair being updated.
The checkpoint directory must survive the launcher and container.
Budget host memory for the distributed MPS and offloaded environments.
The runner keeps saved and reloaded site blocks on the host between
updates. Each rank transfers only the blocks needed by the next operation.

Each rank first saves its owned blocks for every site. Later commits
write only the two updated sites and rank metadata. Rank zero replaces
`latest.json` after all writers finish. An interrupted update resumes at
the last published boundary, repeating any unfinished window. The rank
metadata records site versions, shapes, ownership, RNG state and running
solver statistics. MPO environments are rebuilt on demand. Restarting
does not require collecting the full MPS on one rank.

Follow `rank-0.jsonl` for progress. Each invocation produces one report
per rank. Memory, communication and timing apply to that invocation.
Iteration totals and split counts cover all completed updates.
Each entry in `sweep_history` records the energy, squared norm, maximum
local residual and sum of discarded weights for one completed sweep.
Older single-sweep checkpoints can be extended. On the first such restart
the runner remeasures the energy and norm from the saved sites.

The diagnostic runs the requested budget. At a sweep boundary it reports
`converged` if the last two energies differ by at most 1e-8 and the latest
maximum local residual is at most 1e-9. It does not compute a final
variance or certify global optimality. Public solver defaults are unchanged.

### Choose precision and factorization for a sharded sweep

The defaults remain `torch.complex128` and `svd_driver="gesvd"`. For a
real Hamiltonian such as the open Heisenberg chain, set
`dtype=torch.float64` to use real storage, matrix products, Krylov
vectors and communication buffers throughout. Each real entry takes
eight bytes. Imaginary hopping requires complex128 and is rejected in
real mode. A warm start must match the selected dtype. Changing
precision changes the random perturbations.

On CUDA, `svd_driver="gram_eigh_fp64"` uses a projected split for distributed
charge blocks with both dimensions between 128 and 24576 inclusive.
The tall case uses an additional QR to construct an orthonormal basis.
Ranks compute projected row norms and apply one global truncation
budget before gathering retained columns and rows from the local factors.
For these sizes a numerical failure on the owner falls back to standard
SVD. Oversized charges have a separate distributed path described below.
Zero-cutoff splits that fit without truncation still use the exact path.
Gram matrices square the condition number, so very small singular directions
can change. Check variance and neighboring bond sizes against the default.
The `auto` policy remains limited to single-device solves.

For a tiled CUDA window requiring truncation, the explicit Gram driver
can divide a wide or square matrix into two column panels. Both physical
columns must exist in the sweep direction. The largest eligible charges
choose partners first. Each rank participates in at most one pair per
update. The owner keeps the first panel and a helper with a light
whole-charge workload receives the second. Both form partial Gram matrices.
The owner sums them, computes the eigenbasis and sends it to the helper.
Each rank projects its own panel. Summing squared row norms gives the
weights for the same global budget as the other charges. Only retained
rows of the helper projection return to the owner.

The global field `panel_charges` counts successful two-rank charge
projections across all updates. If a panel eigensolve raises a numerical
linear algebra error, all ranks retry that update using the original
whole-charge dispatch. The field `panel_retries` counts these updates.
An allocation failure does not trigger a numerical fallback. In this
two-panel path the Gram matrix and eigensolver workspace still have to
fit on the owner.

### Distributed Jacobi for oversized charges

For a CUDA process group of size P, the explicit Gram driver switches to
block Jacobi if a charge needs truncation, its larger dimension exceeds
24576 and its smaller dimension is at least max(128, 2P). This dispatch
is independent of Krylov tiling. Smaller ineligible blocks use standard
SVD. Exact splits and the default driver are unchanged.

Ranks divide the oriented charge matrix A into 2P row stripes. Each rank
holds two stripes of the projected matrix and the corresponding rows of
the accumulated basis adjoint. A local eigensolve diagonalizes the Gram
matrix of a stripe pair. The rank applies the same unitary rotation to
both arrays and sends the stripes to their next partners. Each pass
covers every unordered pair once in 2P − 1 rounds. Alternating the rank
assignment of adjacent pairs keeps one stripe on each rank between
successive rounds within a pass. The final exchange restores the home
layout. A single contiguous device stripe can be sent directly.
For 48620 rows on
eight ranks a pivot has at most 6078 rows.

The initial pass rotates every pair. Later passes skip a pair when the
Frobenius norm of the off-diagonal part of its Gram matrix is at most
1e-13 times the squared Frobenius norm of A divided by 2P. Convergence
requires a complete pass without rotations. Near convergence, ranks can
freeze rotations for one pass and measure the global off-diagonal norm.
Every cross block is counted once in each orientation and each internal
stripe once. After the first frozen round only the cross block needs
a matrix product. This allows a pair to exceed its local share if the total
norm stays within 1e-13 times the squared Frobenius norm of A. A failed
check resumes ordinary passes. The global field
`max_jacobi_relative_offdiagonal` records the maximum accepted relative
bound across charges, or zero when unused. A failed pivot eigensolve
or lack of convergence after 24 passes raises an error across the group.
This avoids rebuilding an oversized Gram matrix on one device.

All ranks sort the projected row norms. The charge owner contributes
the resulting spectrum once to the existing global truncation. Retained
rows stream to that owner one stripe at a time. The owner must still fit
the retained factors. Check `jacobi_charges` and `jacobi_sweeps` for
global counts of distributed charge decompositions and total Jacobi
passes. These passes are internal to the split. The per-rank value
`peak_local_jacobi_pivot` reports the largest pair dimension. Take the
maximum across ranks. Factor input bytes include the local stripes and
exclude the accumulated basis, pivot workspace and exchange buffers.

To check a full synthetic central split with a known spectrum, use

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc-per-node=8 \
  -m benchmarks.runners.tn.dmrg_u1_split --bond 131072 --output /tmp/dmrg-split
```

The runner builds dense matrices from orthogonal sine transforms, prescribed
singular values and rotations coupling the two halves of each charge. It
checks the retained charge ranks, discarded weight and four random probe
vectors per retained charge against the analytic truncation. Timing covers
the split alone. The `synthetic_center_split_only` record includes neither a
Hamiltonian solve nor a ground energy. A full sweep also needs room for
Krylov vectors, exterior matrices, halo transfers and the returned state.

Use identical problem sizes and iteration limits when comparing modes.

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.runners.tn.dmrg_u1_sharded \
  --bond 8192 --svd-driver gesvd --output /tmp/dmrg-standard
torchrun --standalone --nproc-per-node=2 -m benchmarks.runners.tn.dmrg_u1_sharded \
  --bond 8192 --svd-driver gram_eigh_fp64 --output /tmp/dmrg-projected
torchrun --standalone --nproc-per-node=2 -m benchmarks.runners.tn.dmrg_u1_sharded \
  --bond 8192 --precision float64 --svd-driver gram_eigh_fp64 --output /tmp/dmrg-real
```

The real benchmark represents the same initial state with read-only
overlapping views of short impulse vectors. Alternating the reversed bond
index cancels each permutation with its neighbor. This saves memory for the
caller-owned initial state only. Each rank validates the input. During
distribution, rank zero sends the original blocks and each destination
copies only its local blocks before updates. This also applies to blocks
kept on rank zero. The solver never mutates caller tensors. The returned state still occupies its full size.

### Interpret distributed communication

Read `result.to_dict()["communication"]` on every rank. The fields count
logical solver payloads in bytes. They exclude launcher barriers, protocol
overhead and any internal copies made by the transport.

| Field or prefix | Payload |
| --- | --- |
| `all_reduce_input_bytes` | Local inputs to reductions, including checks, inner products, projections, spectra and norms |
| `warm` | Rank zero distributing the initial site factors |
| `join` | Inputs to two-site seeds |
| `advance_env`, `advance_site` | Boundary matrices and MPS factors needed to extend a stack |
| `action` | Exterior matrices used by the local operator |
| `halo` | Remote Krylov blocks exchanged on each operator application |
| `regroup` | Optimized Krylov blocks sent back to the factorization ranks |
| `jacobi_input` | Krylov tiles redistributed to initial row stripes |
| `jacobi` | Projected rows and accumulated basis rows exchanged between rounds |
| `jacobi_factor` | Selected rows streamed back to charge owners |
| `panel_input` | Krylov blocks routed into oriented column panels |
| `panel_gram` | Partial Gram matrices sent to owners |
| `panel_basis` | Eigenbases returned to helpers |
| `panel_factor` | Retained projection rows returned to owners |
| `measure` | Reconstructed boundaries for energy measurements |
| `residual` | Residual propagation and charge-resolved QR |
| `restore` | Complete sites for measurements and the returned state |

Each exchange prefix has `_sent_bytes` and `_received_bytes` suffixes.
Treat absent counters as zero. Sum sends across ranks and compare with
aggregate receives. Adding both would count each transfer twice. Report
reduction input separately because the backend chooses its communication
algorithm. A smaller reduction input alone does not establish a decrease
in network traffic.

For a four-rank capacity check on a single node, use a short restart cycle
and inspect the measured bond dimensions, convergence and variance.

```bash
torchrun --standalone --nproc-per-node=4 -m benchmarks.runners.tn.dmrg_u1_sharded \
  --bond 32768 --krylov-dim 4 --iterations 24 --sweeps 5 --output /tmp/dmrg-four
```

To inspect large-window placement, run the following on eight GPUs and
compare the two local byte counts, the halo traffic and the regroup traffic.

```bash
torchrun --standalone --nproc-per-node=8 -m benchmarks.runners.tn.dmrg_u1_sharded \
  --bond 8192 --krylov-dim 4 --precision float64 --svd-driver gram_eigh_fp64 \
  --output /tmp/dmrg-eight
```

A narrow sector can leave ranks empty. Warm-start validation and the final
return value still require a complete state on every rank. A single large
charge, QR workspace or temporary message buffer can limit capacity. The
diagnostics do not certify a speedup or a larger maximum solvable chain.

### Measure a full U(1) window

A bond cap alone says little about the work performed. For a reproducible
capacity check, use a power-of-two bond B. The benchmark pairs complementary
charge spaces around a central 01 on an open Heisenberg chain with
`2 * log2(B) + 2` sites at half filling. Both external legs of the central
window initially have dimension B. For B = 4096 this gives 26 sites and
10,400,600 allowed coefficients, compared with 67,108,864 in the
unrestricted two-site tensor. This particular window spans the full
half-filled sector. The benchmark does not build its Hamiltonian matrix.

Start with a small CPU run. For the GPU examples, expose one CUDA device
and check free memory before increasing the size.

```sh
python -m benchmarks.runners.tn.dmrg_u1_window --bond 16 --output /tmp/u1-small.json
python -m benchmarks.runners.tn.dmrg_u1_window --device cuda --bond 4096 --iterations 8 --output /tmp/u1-window.json
python -m benchmarks.runners.tn.dmrg_u1_window --device cuda --bond 4096 --iterations 24 --sweeps 5 --output /tmp/u1-sweeps.json
```

Without `--sweeps`, the benchmark solves a single window from a random
normalized vector with seed 143. The default precision is complex128.
The six stages measure environment construction, binding, one probe
action, Lanczos, the split and a left environment update. CUDA timings
include synchronization. Peak bytes count live PyTorch allocations.
Extra bytes exclude allocations live at stage entry. The reconstruction
check projects the unsplit vector onto the normalized truncated vector
and reports the squared residual. Compare this to the discarded weight.
A short local run can exhaust its iteration budget before convergence.

With `--sweeps`, the input is a normalized right-canonical block MPS.
The solver uses seed 0 for the initial perturbation, an eight-vector
Lanczos basis, zero cutoff and the requested per-window iteration budget.
Preparation precedes timing. The full run includes validation, both
directions of each sweep and the final variance. The reported
`final_center_bonds` give the left, middle and right bond sizes around
the central pair. Compare them to `initial_bond` and
`peak_window_elements`. Even at zero cutoff, global truncation can
redistribute charge multiplicities and reduce neighboring bonds.

For an opt-in CUDA comparison, repeat either GPU command with
`--svd-driver gram_eigh_fp64`. The single-device driver uses a double-precision Gram
projection on eligible blocks with 128 to 8192 rows and at least as
many columns, up to 8192. Shapes refer to the sweep direction, with
the orthonormal factor on the left. Tall and small blocks use standard
SVD. The Gram path ranks the actual projected row norms before global
truncation. This avoids treating a rounded Gram eigenvalue as a precise
discarded weight. Squaring the condition number can still disturb the
smallest directions. Check variance, retained charges and energy against
the default. A different final shape changes the work in subsequent sweeps.

## Reproduce a reference check

From the source checkout, run the following CPU command. The optional
reference diagonalizes a separate small Hamiltonian after timing the solver.

```sh
python -m benchmarks.runners.tn.benchmark_dmrg --model heisenberg --sites 8 --bond 16 --exact --output /tmp/dmrg.json
```

For longer open Ising chains with coupling 1 and field 0.7, the free-fermion
ground energy is minus the sum of the singular values of the bidiagonal
matrix with diagonal 0.7 and upper diagonal 1. This provides an independent
check without a matrix of dimension two to the power of the chain length.

```python
import torch
import flagquantum as fq
from flagquantum.algorithms import transverse_field_ising

n = 16
h = transverse_field_ising(n, field=0.7)
result = fq.experimental.simulation.run_dmrg(h, n_qubits=n, max_bond=32)
b = 0.7 * torch.eye(n, dtype=torch.float64)
b.diagonal(1).fill_(1.0)
reference = -torch.linalg.svdvals(b).sum().item()
print(result.converged, abs(result.energy - reference))
```

## Choose a CUDA bond decomposition

The default `svd_driver="gesvd"` uses the standard SVD path. On CUDA,
`svd_driver="gram_eigh_fp64"` opts into a double-precision eigendecomposition
of the smaller Gram matrix. This can speed up large bond splits on devices
with high FP64 throughput. It can also increase temporary memory or take
longer than the default. Compare both settings on the same device.

Use `svd_driver="auto"` to select FP64 Gram for square complex64 split
matrices of side 4096 through 8192 on NVIDIA A800 GPUs. Other devices,
including H800, and other shapes and precisions use the standard driver.
The policy uses the actual split shape. A large requested bond alone
does not activate it. This is a fixed heuristic based on the measured
endpoints. It does not profile the device or reserve workspace.

The Gram path retains the complete spectrum for cutoff selection and
discarded weight, but forms projected factors only up to the bond cap.
Forming a Gram matrix squares the condition number. Small singular values
near the cutoff can lose accuracy, particularly for nearly rank-deficient
states. Check the retained bonds, variance and energy against the default
before adopting this option. Use the standard driver when the smallest
singular values matter.

`result.svd_driver` records the request. `result.split_counts` counts the
actual decompositions over all sweeps, including QR for untruncated splits
with zero cutoff and `gesvd` when the Gram path is ineligible or fails.
For example, the following command reports both fields alongside the
solver diagnostics and a small dense reference.

```sh
python -m benchmarks.runners.tn.benchmark_dmrg --device cuda --model heisenberg --sites 8 --bond 16 --precision complex64 --svd-driver gram_eigh_fp64 --exact --output /tmp/dmrg-gram.json
```

## Bound Lanczos memory

With `solver="lanczos"`, the default `krylov_dim=None` keeps one fully reorthogonalized basis. For a
two-site window with external bond dimensions L and R, each complex64
vector uses `4 * L * R * 8` bytes. At L = R = 4096 this is 512 MiB per
vector, or 32 GiB for a 64-vector basis. The operator, environments, SVD,
verification and other live tensors need additional memory.

Set `krylov_dim` to an integer of at least two to cap the number of vectors
per cycle. The total `max_iterations` budget still applies to each local
solve. At the end of a cycle the solver checks the rounded Ritz vector,
releases the old basis and restarts from that vector if needed. A single
remaining iteration cannot expand the subspace and is left unused. A
smaller basis may require more iterations and more double-precision checks.
Compare residuals and variance at the same tolerance. A short restart
can slow down the solve even if it saves memory.

For example, this small CPU check uses an eight-vector basis.

```python
import flagquantum as fq
from flagquantum.algorithms import transverse_field_ising

r = fq.experimental.simulation.run_dmrg(
    transverse_field_ising(6, field=0.7), n_qubits=6,
    max_bond=8, krylov_dim=8, max_iterations=64,
)
print(r.converged, r.residual_history[-1], r.energy_variance)
```

Large single-state complex128 CUDA environment updates stream blocks of
the outgoing ket leg without reducing precision. Explicit
`gram_eigh_fp64` can use a single matrix up to 8192 by 8192, including
the square split at bond 4096. Automatic selection and batched limits
are unchanged. Inspect `split_counts` and compare with `gesvd` on the
target device. The Gram route may need more workspace.

## Choose a local solver and sweep schedule

The default solver remains `"lanczos"`. Both alternatives use up to
16 basis vectors unless you set `krylov_dim`. All solvers check the actual
Ritz vector before reporting convergence. Each solve has its own
`max_iterations` budget. Verification actions are additional work.

| Solver | Restart and storage | When to try it |
| --- | --- | --- |
| `lanczos` | Restarts from one vector only when a cap is supplied | Reference behavior |
| `thick_restart` | Keeps the lowest two Ritz vectors at capacity, or one with a two-vector cap | Closely spaced low energies with a limited basis |
| `davidson` | Retains Ritz vectors and their operator images, using roughly twice the basis memory | A useful diagonal approximation to the local Hamiltonian |

Thick-restart Lanczos uses the complex128 verification residual to restart
near the complex64 precision limit. This can correct a misleadingly small
projected residual. Verification also costs time. Davidson contracts the
diagonal directly from the two MPO cores and their environments. It
regularizes small denominators and uses the raw residual when the
preconditioned direction lies in the current subspace.

With `adaptive=True`, the initial cap is the larger of eight and the input
bond, bounded by `max_bond`. During warm-up the cutoff and local tolerance
are at least 1e-7 and 1e-5 respectively. If the cap is reached and the
sweep discards more than `cutoff ** 2` in total weight, the next cap doubles
up to the requested maximum. Otherwise the next sweep uses the requested
settings directly. The last two scheduled sweeps always use those settings.
Convergence requires two consecutive sweeps at the requested settings.
An input already at the cap skips warm-up. Leave adaptation off if zero
cutoff must hold from the first split.

```python
import flagquantum as fq
from flagquantum.algorithms import transverse_field_ising

r = fq.experimental.simulation.run_dmrg(
    transverse_field_ising(12, field=0.7), n_qubits=12, max_bond=64,
    solver="davidson", adaptive=True, local_tolerance=1e-9,
)
print(r.converged, round(r.energy, 8))
print(r.bond_limits, r.cutoffs, r.local_tolerances, r.iteration_history)
```

Each history contains one entry per sweep. Iterations sum the local solver
steps across both directions. The energy readout closes the cached right
environment after the return pass. The final variance still uses an
independent QR contraction. Check `r.state.max_bond` for the final bond.
`r.maximum_bond_dimension` includes the initial state and intermediate peaks.

## Refine a compressed state in double precision

If complex64 sweeps stall above the requested residual, use a loose first
sweep to compress the input and refine a higher precision copy with
Davidson. Each call runs its own first-pass perturbation and stopping test.
Promoting the tensors cannot recover discarded information. Check the
final variance and compare against a double-precision run when possible.

This example uses the source checkout's benchmark helper to make a
reproducible initial state. The helper and MPS constructor are internal.
Use an existing compatible complex64 MPS in place of the helper if available.

```python
import torch
import flagquantum as fq
from benchmarks.runners.tn.benchmark_dmrg import _initial_state
from flagquantum.algorithms import transverse_field_ising
from flagquantum.simulation.mps.state import MPSState

n, bond, device = 12, 32, "cpu"
h = transverse_field_ising(n, field=0.7)
initial = _initial_state(n, bond, device, torch.complex64, 143)
options = dict(n_qubits=n, max_bond=bond, device=device, krylov_dim=16,
               max_iterations=96, svd_driver="auto")
warm = fq.experimental.simulation.run_dmrg(
    h, **options, initial_state=initial, solver="thick_restart",
    dtype=torch.complex64, max_sweeps=1, cutoff=1e-6, local_tolerance=1e-5,
)
promoted = MPSState([site.cdouble() for site in warm.state.tensors])
refined = fq.experimental.simulation.run_dmrg(
    h, **options, initial_state=promoted, solver="davidson",
    dtype=torch.complex128, max_sweeps=10, cutoff=1e-12, local_tolerance=1e-9,
)
print(refined.converged, refined.energy, refined.energy_variance)
print(initial.max_bond, promoted.max_bond, refined.state.max_bond)
```

To repeat the large starting-state check on one 80 GB GPU, set
`n, bond, device = 26, 4096, "cuda"`. Compare the bonds printed at all
three stages. This experiment allows truncation throughout.

## Reproduce large-bond measurements

Run the following commands in a source checkout on one CUDA device with
sufficient free memory. Start with a smaller bond when estimating memory.
The window benchmark uses a synthetic open Ising chain with mirrored
isometries and a central tensor of shape `[bond, 2, 2, bond]`. It reports
synchronized seconds and peak PyTorch allocations by stage. Extra bytes
exclude allocations live at the start of that stage. Setup and the final
reconstruction check are outside those timings. The squared reconstruction
error can be compared with the reported discarded weight. The orthogonality
error is the Frobenius norm of the retained basis Gram matrix minus identity,
divided by the square root of its rank.

```sh
python -m benchmarks.runners.tn.dmrg_window --device cuda --bond 2048 --iterations 64 --krylov-dim 16 --svd-driver gram_eigh_fp64 --output /tmp/window.json
```

For a stricter two-site check with verified restarts, run the following
command on one GPU. The solver stage includes binding the local action and
is keyed by solver name. A converged window measures one local eigenproblem.
The global stopping test requires complete sweeps.

```sh
python -m benchmarks.runners.tn.dmrg_window --device cuda --bond 4096 --solver thick_restart --iterations 224 --krylov-dim 24 --local-tolerance 1e-6 --svd-driver auto --output /tmp/thick.json
python -m benchmarks.runners.tn.benchmark_dmrg --device cuda --model tfim --sites 26 --bond 4096 --solver davidson --adaptive --iterations 96 --krylov-dim 16 --local-tolerance 1e-9 --precision complex128 --sweeps 10 --output /tmp/adaptive.json
```

To time an entire sweep, initialize independent random isometries with
`--initial-bond` and an even site count. Use zero cutoff to retain the
specified dimensions where the chain permits. This deliberately retains
very small singular values. The peak includes the initial MPS, while timing
starts after preparing that state. For bond 4096 use 26 sites and change
both bond arguments to 4096. A single sweep tests capacity and cannot
satisfy the consecutive-energy stopping rule.

```sh
python -m benchmarks.runners.tn.benchmark_dmrg --device cuda --model tfim --sites 24 --bond 2048 --initial-bond 2048 --precision complex64 --cutoff 0 --iterations 8 --krylov-dim 4 --sweeps 1 --svd-driver gram_eigh_fp64 --output /tmp/sweep.json
```

To compare with an unrestarted solve, omit `--krylov-dim` while keeping
the same seed, precision and iteration budget. For accuracy studies,
increase the sweep and iteration budgets and check convergence explicitly.
