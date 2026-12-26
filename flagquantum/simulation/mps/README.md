# MPS numerics

This package owns matrix-product-state numerical data and algorithms. It does
not select devices, schedule distributed work, manage jobs, or produce runtime
evidence.

- Start in `models.py` for MPS configuration, compiled local schedules, and
  numerical result records.
- Start in `state.py` for the batched MPS representation, local state
  operations, observables, and truncation diagnostics.
- Start in `factorization.py` for QR/SVD execution, rank selection, discarded
  weight, and factorization fallback behavior.
- Start in `local.py` for the local noiseless IR execution loop and instruction
  fusion.
- Start in `noisy.py` for one already-lowered noisy trajectory with an explicit
  random generator.
- Start in `planning.py` for bond profiles, adaptive bond growth, local
  refinement plans, and state summaries.
- Start in `rank_local.py` for rank-local instruction dispatch, gate
  application, and tensor sizing.
- Start in `site_kernels.py` for eager and compiled site kernels and their
  bounded compile cache.
- Start in `compiled_layers.py` for equal-shape instruction packing, batched
  contraction, and factorization.
- Start in `brickwork.py` for shape-bucketed nearest-neighbour sweeps.
- Start in `static.py` for fixed-shape MPS programs and compiled VQE losses.
- Start in `tebd.py` for time-evolving block decimation workflows.
- Start in `dense_island.py` for experimental dense-island MPS numerics.
- Start in `canonicalization.py` for canonical-site factorization, transfer
  absorption, residuals, and center norms.
- Start in `canonical_chain.py` for checked batched prefix-Cholesky sweeps
  over consecutive equal-width sites.
- Start in `low_rank.py` for fixed-rank factorization primitives.
- Start in `observables.py` for local observable and MPO environment scans.
- Start in `reverse.py` for reverse factorization, projection, and local VJP
  primitives.
- Start in `entrypoints.py` for the stable MPS wrappers and Circuit/IR input
  adaptation; execution policy and trajectory lifecycle remain in Runtime.
- Import the owning submodule directly; this package does not re-export an MPS
  facade.
- Run `python -m pytest tests/test_mps.py -q` after a typical local change.

## Zero-state allocation on A800

With `FQ_MPS_AUTO=1`, a single-sample complex64 forward from 256 sites
can initialize all zero-state sites in one allocation. This path needs
gradients disabled and runs outside inference mode and CUDA graph capture.
Sites are disjoint views of the same allocation, so retaining an individual
site can keep the full initial buffer alive. Set `FQ_MPS_BATCH_ZERO=0` to
keep independent allocations.

## Batched truncation

Samples share tensor shapes, so each bond retains the largest rank required
by any sample after applying `cutoff` and `max_bond`. Taking the smallest rank
would discard another sample's singular values above the cutoff. Independent
bonds in a factorization bucket still choose their own ranks. Discarded-weight
diagnostics report the largest squared discarded singular-value norm across
samples. Run `tests/unit/test_mps_batch_truncation.py` to check statevector
conversion, pair splitting, bucketed splitting, and projected gradients.

## CPU QR recovery

Eager exact two-site splits on CPU check complex64 QR factors before
storing them. Compilation and function transforms such as vmap retain
the tensor-only path. A nonfinite sum triggers an elementwise check, since finite entries
can also overflow a reduction. Only matrices with nonfinite factors are
retried in complex128. Successful retries keep the reduced QR width and
the original storage dtype. Finite members of the same bucket retain
their original factors. The split raises an error for nonfinite inputs
on the retry path or if the replacement factors are nonfinite after
conversion back to complex64. A finite result alone does not certify
orthogonality or reconstruction accuracy.

## CUDA batched QR failure recovery

Set `FQ_TRITON_MPS_QR_RECOVERY=1` to authorize the cataloged Triton reduced QR
kernel only after a native batched CUDA complex64 QR returns nonfinite factors.
It does not enable the direct Triton QR route, change its truncation window,
or run on successful native batches. A finite Triton result keeps the reduced
QR width and complex64 storage. A rejected or nonfinite Triton result continues
to the existing complex128 retry. Graphs under capture, gradients, other
dtypes, and single-matrix native paths retain their original behavior.

## Checked local canonical chains

A canonicalization sweep in `runtime/executors/mps/canonicalization.py` can
group 2–8 consecutive local `complex64` sites of shape `[1, 64, 2, 64]` into
one batched prefix-Cholesky factorization. The batch lives in
`simulation/mps/canonical_chain.py`. With `FQ_MPS_AUTO=1` on an A800, the
grouped route is selected automatically when gradients are disabled, inference
mode is off, and no CUDA graph is capturing. Set `FQ_MPS_CHAIN_QR=1` or
`FQ_MPS_CHAIN_QR=0` to force the grouped or per-site route explicitly.

Each local run after an incoming rank boundary transfer is factored in
`complex128`, then stored back in `complex64`. Before any input is replaced,
the batch checks Cholesky status, input and output finiteness, an isometry
defect below `1e-9`, and the complex64 rounding reconstruction error. A failed
check returns control to the existing per-site QR steps without modifying the
state. The final site of every run still uses the existing step and transfer
path, so cross-rank message counts, communicated bytes, and canonicalization
accounting stay unchanged.

## Planning depends on the numerical state

`MPSPlanningMixin` is an abstract base for diagnostics and local refinement
planning. Its seven read-only properties describe state size, placement, and
bond dimensions. Its four numerical methods provide norms and canonical
residuals. `MPSState` supplies these implementations directly; there is no
adapter object, copied state, or second numerical implementation.

Keep numerical changes in `state.py` and planning decisions in `planning.py`.
When adding a planning dependency, declare it on the existing base and ensure
that the concrete state implements it. Do not model read-only properties as
mutable attributes merely to satisfy a checker. An incomplete numerical
implementation cannot be instantiated. Existing data-field declarations refer
to values initialized by `MPSState`; they do not create shared mutable defaults.

For this boundary, run `tests/test_mps.py` and the MPS initialization, noisy
lowering, and objective-pipeline tests under `tests/unit`. Preserve diagnostic
values, refinement decisions, and gradients. The abstract-base test verifies
that the base cannot be used as a standalone state and that a concrete Bell
state still produces a valid bond profile.

## Retained noisy-trajectory sampling

`sampling.py::_sample_retained_trajectory_mixture` owns the empirical mixture
draw used by the published Runtime result method. It receives retained states
and the caller generator, preserves per-batch RNG order and never reconstructs
a dense state. Lifecycle and result evidence remain Runtime.

## Wide forward rotation batches

With `FQ_MPS_AUTO=1`, local A800 execution can group consecutive unfused
RX, RY and RZ operations on distinct sites. This requires at least 256 sites,
one complex64 sample, spatial bucketing enabled and gradients disabled.
Inference mode and CUDA graph capture retain the existing path.
Set `FQ_MPS_ROTATION_BUCKETS=0` to disable this optimization independently.

A run needs at least four operations with plain Python float angles.
Repeated wires, bound parameters, metadata, explicit matrices and fused
operations end the run. Each group shares a gate type and site shape.
Batches contain at most 128 sites and 65,536 complex input elements.
Singletons use the scalar path. Output sites are disjoint views, so retaining
one site can keep its batch allocation alive.

## Product-state layers

Set both `FQ_MPS_AUTO=1` and `FQ_MPS_PRODUCT_LAYERS=1` to try this path on
an A800 with spatial bucketing. For complex128, also set
`FQ_MPS_DOUBLE_PRODUCT_LAYERS=1`. The extra switch defaults to off.
Site tensors and gate products retain the input precision. The path
requires one complex64 or complex128 product state,
zero cutoff, 10–64 sites and at most 256 prebuilt gates. Gradients,
inference mode and graph capture keep the normal route.

The executor tracks the original factor at each wire through exact swaps.
It can also skip a pair when one input is known to be zero in the
computational basis and the operator fixes both accessible columns.
This check requires a remote pair somewhere in the circuit unless every
pair is a swap. It reads current pair values and initial sites back to the
host once per attempt. Operators are rechecked even for cached circuits.

After respecting single-wire fusion, each factor must have the same
positive number of local operations. Otherwise execution continues on
the ordinary path without updating the state. Successful runs keep rank
one, count the logical pairs as eager regions and do not perform a split
or record artificial routing swaps. Site tensors are disjoint views of the
final batch. Retaining a site may retain the full batch allocation.

## Product-state permutations

With `FQ_MPS_PRODUCT_PERMUTATIONS=1`, local forward execution can exchange
site tensors directly when every initial bond has width one and every
two-site instruction is an exact SWAP. Single-site operators preserve
the product structure. This also works for nonadjacent endpoints and
batched states. The exchange creates no routing swaps or split records.

The proof requires zero cutoff and disabled gradients. It checks native
SWAP and carried `prebuilt` or `swap` matrices for exact equality on
each execution, even when the instruction schedule is cached. This check
synchronizes CUDA and is disabled during graph capture. A different
pair operator, an unsupported instruction or a failed equality check
keeps the whole circuit on the usual execution path.

With `FQ_MPS_PRODUCT_FORWARD=1`, a certified swap circuit can also fold
all single-site gates carried by each logical factor into one matrix
history and apply the histories in a single batched contraction. This
covers batched and complex128 states on CPU and CUDA. The executor first
validates every instruction without writing state, caps the padded matrix
history at 1,048,576 elements, and commits the new site tensors only after
the complete action succeeds. CUDA graph capture and the same cutoff,
gradient, bond-width and exact-SWAP requirements apply.

## Open chains of diagonal gates

On A800, enable `FQ_MPS_AUTO=1` and `FQ_MPS_DIAGONAL_LAYERS=1` with
spatial bucketing and `torch.no_grad()`. The second flag defaults to off.
This path accepts one complex64 product state with 10–32 sites, zero
cutoff and a finite bond cap of at least `2**depth`. Here depth counts
the two to four layers of adjacent diagonal gates.

Start with one prebuilt single-site matrix on every wire in order.
Each layer applies prebuilt diagonal matrices on (0, 1), (1, 2) and
so on to the end, followed by another complete single-site layer.
Operators may vary by wire and layer. The executor checks live matrices
on each call, including exact zeros outside the diagonal. This requires
one host synchronization even if the value check rejects the circuit.
Gradients, inference mode and graph capture keep the ordinary route.

Each diagonal interaction doubles the virtual width at its cut. The
batched expansion uses a temporary width of up to 16 even at the chain
ends, trading extra storage for fewer operations. A final left QR sweep
moves the orthogonality center to the last site. The representation can
differ from a sequence of two-site splits. Each pair counts as an eager
region and generates no truncation record.

## Symmetric factors in capped local forwards

Set `FQ_MPS_BALANCED_SVD=1` to split each two-site matrix with a
symmetric distribution of its singular values. This option is off by
default. It applies to local pair updates under `torch.no_grad()` with a
finite bond cap, zero cutoff and fixed-rank QR disabled. Both individual
and spatially batched updates use the same rule.

For a retained SVD `U S Vh`, the left site receives `U sqrt(S)` and the
right site receives `sqrt(S) Vh`. The option also replaces full-rank QR
before the first truncation. Those earlier factors affect the matrix
seen by a later capped split. Full-rank splits do not add truncation
records. The resulting tensors need not be isometric, so the center
must be reestablished before using canonical identities.

Use this option when matching a reference with the same factor placement
and SWAP order. It can change the approximate state and discarded weights.
SVD can cost more than QR. The option does not change remote gate routing
or guarantee a smaller error against untruncated evolution.

## Local exact routing

Set `FQ_MPS_EXACT_ROUTE=1` to reuse a physical site order across remote
one- and two-site gates. With `FQ_MPS_AUTO=1`, `auto` enables the same path
for 8 to 12 complex64 sites on an A800. Set `FQ_MPS_EXACT_ROUTE=0` to disable
it explicitly.

The route requires a finite bond cap covering every possible cut, namely
`2 ** floor(n / 2)`, zero cutoff, one complex64 sample, disabled gradients,
rank-one starting bonds, and an uncaptured CUDA stream. It preserves the
configured SWAP operator and verifies the retained matrix on every call.
Full-rank balanced SVD splits are compatible because they change the tensor
gauge without changing the state or discarding weight.

Instructions before the first remote two-site gate remain on the ordinary
path. The routed suffix accepts registered unitary one- and two-site gates
with static parameters, native gates such as CX and CZ, and strided dense
matrices. It rejects channels, metadata-bearing instructions, dynamic
compiled parameter slots, and gates on more than two sites, then continues
on the ordinary path. The planner includes the final restoration in its cost
comparison and engages only when it removes enough routing swaps to cover
its overhead. Logical wire order is restored before the state returns.

`local_swap_count` counts every physical adjacent SWAP application, including
routed moves and final restoration. `saved_routing_swaps` reports the net
reduction relative to the same suffix on the ordinary path. Their sum equals
the ordinary suffix swap count, so route evidence cannot hide restoration.
Run `tests/unit/test_mps_exact_routing.py` for the dense-reference parity,
restoration, policy, and fail-closed guards.

## Projected Gram-eigh factorization

For eligible CUDA forwards, `gram_eigh` forms the Gram matrix, computes its
eigenbasis, and projects the original matrix onto the retained left subspace.
The resulting factorization satisfies `left @ right = left @ left^H @ A`.
It avoids the full SVD while preserving the requested bond rank and cutoff.

Set `FQ_MPS_SVD_DRIVER` to `gram_eigh`, `gram_eigh_fp64`, or `auto` to
select the route explicitly. With `FQ_MPS_AUTO=1` on an A800, the local
`run_mps` entry point and distributed forward executor default to `auto`.
`auto` selects fixed FP64 Gram-eigh only for eligible CUDA matrices with a
minor dimension from 64 through 1024 and a bounded Gram element count. Other
shapes remain on `gesvd`. An explicit driver always overrides this policy.
The route also supplies the balanced split under `FQ_MPS_BALANCED_SVD=1`.

The FP32 `gram_eigh` route retries the same Gram eigendecomposition in FP64
when `torch.linalg.eigh` raises a convergence error or returns non-finite
factors. FP64 still rejects non-finite factors. A failed Gram solve falls
back to `gesvd`, and
`mps_gram_eigh_stats` and `mps_svd_fallback_stats` record retries, selected
precision, and fallbacks. Gradients, inference mode, graph capture, and
ineligible shapes keep their existing paths.

### Double-precision SVD streams

For local CUDA forwards under `torch.no_grad()`, set
`FQ_MPS_DOUBLE_SVD_STREAMS=1` with `FQ_MPS_SVD_STREAMS=1` to solve
independent complex128 matrices concurrently. The same double-precision
`gesvd` solver handles each matrix. This requires a circuit batch size of
one and at least eight equal square matrices of order 64 or 128. The
double-precision option defaults to off even with `FQ_MPS_AUTO=1`.
Concurrent solves can increase peak memory. Gradient tracking, inference
mode and CUDA graph capture keep their existing behavior.

## Spatial one-site forward contractions

Set `FQ_MPS_SPATIAL_ONE_SITE=1` with spatial bucketing enabled to group
independent explicit 2×2 gates in a single-sample, no-grad local forward.
The executor stops at repeated wires, existing fused operations and other
instruction types. Runs of at least four gates group sites by identical
tensor shape. Each chunk contains at most 128 sites and at most 65536
complex input elements. Singletons retain the normal site path.

The existing MPS-003 dispatch evaluates the packed contraction volume and
uses its normal fallback below the Triton threshold. This can change
rounding before later SVDs. Use `spatial_one_site_bucket_count` to count
packed contractions and `spatial_one_site_bucketed_gate_count` to count
their constituent gates.

## Fixed cuQuantum forward audit

`benchmarks/mps_cuquantum_forward.py` compares FlagQuantum with cuQuantum
cuTensorNet `NetworkState` MPS on the frozen 18-case suite in
`benchmarks/manifests/mps_cuquantum_forward_v1.json`. The suite covers
`random`, `brickwork`, `qaoa`, `tfim`, `qft`, and `swap` circuits at 8, 10,
and 12 sites. Every case uses the full-rank bond cap
`2 ** floor(n / 2)` and zero cutoff.

A CPU complex128 dense evolution supplies the independent statevector.
The benchmark requires fidelity error at most `1e-5`, squared-norm error at
most `1e-4`, and cross fidelity within `1e-5` of every qualified cuQuantum
driver. It runs two warmup passes and 31 cyclically rotated samples, then
uses the median. The timed Forward API covers `run_mps` for FlagQuantum and
`NetworkState` construction, tensor-operator registration, and
`compute_output_state` for cuQuantum. Circuit construction, gate creation,
reference evolution, output materialization, gradients, measurements, and
sampling are outside the timed region.

Run the certified suite on one CUDA device from a clean checkout:

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/mps_cuquantum_forward.py \
  --source-revision "$(git rev-parse HEAD)" \
  --output /tmp/mps-cuquantum-forward.json \
  --device cuda:0 --profile tuned --route-mode auto
```

Pass an earlier report with `--baseline` to enforce the per-case 5 percent
regression gate. The comparison rejects different devices, versions,
environment identities, flags, timing protocols, and input digests.
`--reference-only` validates the deterministic inputs and dense references
without CUDA.

The report records applicability and qualification failures instead of
silently selecting a faster cuQuantum driver. Its scope is explicitly one
device and this fixed exact-state suite. It does not establish approximate
MPS accuracy, arbitrary-circuit or multi-GPU performance, or release-wide
scalability.
