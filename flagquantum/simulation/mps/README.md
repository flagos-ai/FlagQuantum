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
- Start in `low_rank.py` for fixed-rank factorization primitives.
- Start in `observables.py` for local observable and MPO environment scans.
- Start in `reverse.py` for reverse factorization, projection, and local VJP
  primitives.
- Start in `entrypoints.py` for the stable MPS wrappers and Circuit/IR input
  adaptation; execution policy and trajectory lifecycle remain in Runtime.
- Import the owning submodule directly; this package does not re-export an MPS
  facade.
- Run `python -m pytest tests/test_mps.py -q` after a typical local change.

## Exact controlled gates

With spatial bucketing, `FQ_MPS_CONTROLLED_EXPANSION=1` and
`FQ_TRITON_MPS_CONTROLLED=1`, the local forward loop can batch runs of four
or more adjacent CX/CZ gates after the whole circuit passes the exact bond
capacity check. Each site appends its virtual branch independently, in wire
order. Up to 32 matching sites share one map along the unchanged virtual
axis. Other gates and nonadjacent pairs end the run. This optimization does
not change the truncation policy or the sharded execution schedule.

Under the same conditions, a directed path of at least four adjacent RZZ
or verified diagonal prebuilt gates can combine the incoming target phase
and outgoing control projector at each interior site. The path may run in
either direction. Sites with equal bond dimensions share a batch of up to
32 and retain separate diagonals. The CUDA complex64 kernel writes all four
branch combinations directly. Other devices use the two PyTorch maps.
A direction change, remote edge, or unrelated operation ends the path.
Circuits that cannot prove the full bond budget use the usual split route.

## Batched truncation

Samples share tensor shapes, so each bond retains the largest rank required
by any sample after applying `cutoff` and `max_bond`. Taking the smallest rank
would discard another sample's singular values above the cutoff. Independent
bonds in a factorization bucket still choose their own ranks. Discarded-weight
diagnostics report the largest squared discarded singular-value norm across
samples. Run `tests/unit/test_mps_batch_truncation.py` to check statevector
conversion, pair splitting, bucketed splitting, and projected gradients.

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

## Product-state permutations

With `FQ_MPS_STRUCTURAL_RANK=1`, local forward execution can exchange
site tensors directly when every initial bond has width one and every
two-site instruction is an exact SWAP. Single-site operators preserve
the product structure. This also works for nonadjacent endpoints and
batched states. The exchange creates no routing swaps or split records.

The proof requires zero cutoff and disabled gradients. It checks native
SWAP and carried `prebuilt` or `swap` matrices for exact equality on
each execution, even when the instruction schedule is cached. This check
synchronizes CUDA and is disabled during graph capture. A second
product proof handles mixed circuits with remote gates and at most 1024
two-site operators, all carried as prebuilt matrices. For each site it
checks whether the physical one slice is exactly zero in every batch
entry. A single-site gate clears that fact and a SWAP exchanges the facts.
If one operand is known zero, the full columns reachable under that
constraint must equal the corresponding identity columns exactly. This
preserves global phase. The proof skips such inactive gates only when
every pair is either a verified SWAP or inactive. No partial plan is
applied on failure. Only boolean masks are copied back to the host.

For example, the fixed QFT benchmark starts in a computational basis
state. Its controlled phases are inactive while the higher wires still
hold zero. Changing the input can require the full routed execution.
Measure both input regimes before extrapolating its performance.

## Guarded wide forward splits

Balanced CUDA forwards can use a double-precision Hermitian eigensolve
for a complex64 pair matrix at a bond cap of 64. Supported matrix
sizes are 128 by 128, 128 by 64, 128 by 32, 64 by 32, and 64 by 16,
including either orientation of each rectangle. Sharded forwards also
support 64 by 64 matrices with a cap of 32 or 64. The former checks
the gap between directions 32 and 33 and accounts for all discarded
energy. The latter requires a well-resolved smallest singular value.
Local execution requires the A800 auto policy (`FQ_MPS_AUTO=1`).
Sharded execution uses the existing opt-in shard streams policy. Set
`FQ_MPS_WIDE_PROJECTION=0` to disable this path. It requires a zero
cutoff, the default gesvd configuration, one circuit sample and at most
32 independent bonds. It is disabled for gradients, inference mode and
CUDA graph capture.

For sharded CUDA forwards, `--batch-single-eigh` in the sharded
benchmark requires `--streams` and sets `FQ_MPS_BATCH_SINGLE_EIGH=1`.
This opt-in path broadcasts a single 64 or 128 order complex128 Gram
matrix to two identical entries before calling `torch.linalg.eigh`.
It uses only the first result for the normal projection checks and
fallback. It never groups dependent gates or changes the bond cap.
Existing spatial batches and unsharded projections keep their solver
path. This trades additional solver workspace for lower singleton
latency on A800. Measure the full circuit before enabling it elsewhere.

For sharded CUDA forwards, `FQ_MPS_GRAM_GRAPHS=1` captures conversion to
complex128, input energy, nonfinite masking and the Gram product for
groups of up to five matrices on the default stream. The caller copies
the current matrix into private storage on every replay. The cache holds
up to eight graphs per thread keyed by device, shape and strides. Once
full, new layouts run eagerly. Internal outputs are consumed before the
next call. Factor tensors returned to the caller have independent storage.
Eigensolving, numerical checks and fallback follow the same policy with
or without this option. The existing projection graph option controls
postprocessing independently. Both caches can raise peak allocation.

For a pair matrix A, diagonalize A Aᴴ in complex128. With U in ascending
eigenvalue order, the row norms of Uᴴ A recover the singular values
without taking square roots of small, possibly negative Gram eigenvalues.
Use up to 64 leading columns and corresponding rows in descending order,
placing a square root of each retained singular value on each side. The
discarded weight is the squared norm of the remaining rows.

For tall matrices, apply the same procedure to the adjoint, then
materialize the adjoints of the factors in reverse order. Rectangular
splits retain every singular direction, report zero discarded weight,
and must have a smallest singular value above the gap threshold.
The solver processes at most 14 Gram matrices per call to bound peak
workspace. Contractions and the single diagnostic readback still cover
the entire group. A failure in any chunk rejects the entire group.

Forming a Gram matrix squares the condition number. Reject a group if
the gap at the cutoff is at most 1e-5 times the input Frobenius norm,
the eigensolve fails to converge, or any checked residual, energy or
post-conversion truncation loss is inconsistent. A rejection sends the
entire group to the original solver. The checks are local numerical
guards. End-to-end accuracy still requires comparison with the reference
circuit and a matched truncation policy. Double-precision temporaries can
raise peak allocation, particularly for large spatial buckets.

For sharded streamed forward splits, `FQ_MPS_FULL_BALANCE=1` changes
only the untruncated 64 by 64 case with bond cap 64. All 64 directions
are retained. Instead of testing the smallest singular value against
zero, check both LᴴL and RRᴴ against the diagonal of singular values in
complex128. Each Frobenius residual must be at most 1e-10 times the
input Frobenius norm. An exactly zero coefficient row produces zero
factors. The remaining checks, including reconstruction after conversion
to complex64, still apply. Truncated and rectangular splits keep the
gap test. CUDA graph entries are separate for the two policies.

## Rectangular Triton Jacobi splits

For tiles of height 16 or 32 with a short dimension at most half the
tile height, use a separate column tile rounded up to a power of two
with a minimum of eight. This reduces the number of column pairs per
sweep. For wide matrices, read the transpose by changing the input
offsets and write the transposed factors directly to the opposite
destinations. This uses ordinary transposes on both sides, preserving
the complex phases without an extra adjoint copy. The singular-value
ordering, convergence, energy and truncation guards use the same
thresholds as the square implementation. Rejected groups retain the
existing fallback.

### Reduced solve for control-diagonal gates

With sharded streams active, `FQ_MPS_CONTROLLED_PROJECTION=1` enables an
experimental balanced split for a pair with outer dimensions 64 and
incoming bond 32 at cap 64. It is off by default. This requires a
complex64 CUDA forward with gradients disabled, zero cutoff, GESVD policy,
full projection eligibility and a default stream. The group may contain
one to five independent pairs. The first site is the control. The device
checks both off-diagonal 2 by 2 blocks of the actual operator on each
call, including boundary overrides. A repeated shape does not imply a
repeated operator.

Group the rows of the 128 by 128 pair A by control bit. Up to this row
permutation, A equals diag(X0, X1) Z, where Xj is the corresponding
64 by 32 slice of the left site and Z stacks both transformed right sites.
The rank is at most 64. Compute upper Cholesky factors Rj of Xjᴴ Xj and
form B = diag(R0, R1) Z. Since Aᴴ A = Bᴴ B, diagonalizing the 64 by 64
matrix B Bᴴ recovers the nonzero right singular directions. Recover the
left factor from A and the balanced right factor. All 64 singular
directions must be separated from zero. The other 64 vanish by the rank
bound, so the reported discarded weight is zero and the gap equals the
last retained singular value.

The calculation uses complex128 until final storage. It checks Cholesky
status, energy, eigenpair residual, ordering, both factor Grams and
reconstruction before and after rounding. If any member fails, retry the
original contraction and split for the entire group. Each thread caches
at most six graph pairs per width keyed by device, group size and number of gate
matrices. Full caches keep the existing path for unseen signatures.
Outputs have independent storage across calls.

Use `--controlled-projection` with `--streams` or replace case selection
with `--compare-controlled-projection` for the fixed four-round test.
Add `--compact-gates` (`FQ_MPS_COMPACT_GATES=1`) to extend this solve to
outer width and cap W of 16 or 32 with incoming bond W/2. Replace 64
by W, 32 by W/2 and 128 by 2W in the argument above. This requires
controlled projection and retains all numerical checks. To isolate this
extension use `--compare-compact-gates` with `--controlled-projection`.
The reported policy does not imply the circuit had eligible pairs.

### Replaying small untruncated splits on edge shards

Use `--edge-graphs` with `--streams` to replay the contraction, physical
gate and balanced Jacobi split as a single CUDA graph. The option sets
`FQ_MPS_EDGE_GRAPHS=1` and is off by default. The direct executor also
requires `FQ_TRITON_MPS_SHARDED` and `FQ_MPS_SHARD_STREAMS`. To compare
both paths on the fixed suite, use `--compare-edge-graphs` instead of
`--edge-graphs` with CUDA, streams, cuQuantum checks and at least five
repetitions. The comparison labels are `eager` and `captured`.

An eligible ordered pair has a single complex64 sample, zero cutoff,
no gradients, GESVD policy and enough bond capacity to retain the full
smaller dimension. Use matrices up to 32 by 32 or, with narrow Jacobi
enabled under its normal policy, 16 or 32 by 64 and their transposes.
Each thread retains at most 24 graphs keyed by CUDA device and the three
bond sizes. The graph reloads both sites and the gate on every reuse.
Only the default stream outside capture is eligible. The Jacobi report
is checked after every replay before copying out independent factors.
An invalid report, unsupported shape or full cache for a new key keeps
the original contraction and split available. This path never reuses a previous gate value or performs a truncated solve.


With `--edge-graphs`, the experimental `--edge-layers` switch
(`FQ_MPS_EDGE_LAYERS=1`) can group two to four disjoint local pairs
of different shapes sharing the native CX operator. Equal-shape batches,
reversed pairs, modified operators and truncated splits keep their existing
paths. Each thread retains up to twelve additional graphs keyed by device
and ordered bond sizes. The graph checks every pair and returns one
combined report. If any pair fails, no output from that graph enters
the forward cache and normal per-pair execution resumes. To isolate this
change, use `--compare-edge-layers` with `--edge-graphs` and the same
comparison prerequisites above. The four blocks are labeled `individual`,
`grouped`, `grouped`, `individual`. Policy metadata describes the
requested mode even if the circuit has no eligible groups.

### Packing materialized one-site gates

Enable `--packed-sites` with `--streams` to set `FQ_MPS_PACKED_SITES=1`.
This experimental forward option stacks one-site operators of the same
shard bucket directly from their existing 2-by-2 complex64 CUDA tensors.
It preserves the original contraction. The stack is rebuilt every call
so changed matrices remain visible. Channels, gradients, an explicit
first operator override or any incompatible member send the whole group
through normal gate preparation. Use `--compare-packed-sites` to compare
`individual` and `packed` preparation in four blocks. This switch is
independent of the two-site Jacobi graph option.

### Replaying small Jacobi buckets

Enable `--bucket-graphs` with `--streams` to capture a contraction, gate
application and Triton Jacobi split for two to ten independent ordered
pairs of equal shape. This sets `FQ_MPS_BUCKET_GRAPHS=1`. The option is
off by default. Use `--compare-bucket-graphs` for the eager and captured
four-block comparison with cuQuantum checks.

The sharded path requires a single complex64 sample, zero cutoff, a
positive cap up to 64, GESVD policy, no gradients and the default CUDA
stream outside capture. The outer bonds are at most 16, the middle
bond is at most 64 and at least one of the three is smaller than 16.
Each thread holds up to 24 graphs keyed by device, pair count, bond
sizes, retained rank and number of operators. Inputs refresh on every
replay. A truncated split reports its gap and discarded weight. A full
split reports zero discarded weight. All Jacobi diagnostics must pass
before any factors are copied out. An invalid batch or an uncached
signature beyond the limit uses the existing eager path.

### Narrow edge splits on sharded forwards

With shard streams enabled, `FQ_MPS_NARROW_JACOBI=1` tries a four-warp
Triton Jacobi split before the Gram projection for individual 64 by 16
and 64 by 32 matrices in either orientation. Only balanced, zero-cutoff,
no-gradient complex64 CUDA forwards at cap 64 using the GESVD policy
are eligible. The original chain must permit wide projections without
a partial projection limit. All directions are retained. The kernel
rotates 16 or 32 columns and checks convergence and energy in float64.
A rejected split retries the existing solver sequence. Spatial buckets,
truncated cuts and 128-row or 128-column inputs keep their original path.

The option defaults to off. Use `--narrow-jacobi` with `--streams` for
a direct sharded benchmark, or replace case selection with
`--compare-narrow-jacobi` for the fixed four-round comparison.
`narrow_jacobi` records the policy even on circuits without eligible cuts.

### Experimental refinement for wide projections

With planned sharding, structural rank and projection graphs enabled,
`FQ_MPS_REFINE_PROJECTION=1` permits an energy-normalized complex64
eigensolve for 128 by 128 matrices at cap 64. The default stream can replay
groups of up to five such matrices when refinement is enabled. The option is
off by default. Three complex128 basis corrections resolve the retained
directions and the first excluded direction. The remaining 63 directions
form a block whose maximum absolute row sum bounds its spectrum.

The block residual and orthogonality defect must each be at most 1e-12
(relative to input energy for the residual). The solver checks ordering,
a conservative gap, energy and rounded reconstruction. If any member
fails, the whole group retries the standard complex128 solve before the
usual SVD fallback. CUDA postprocessing caches distinguish the seed dtype
and the fused update policy. With `FQ_TRITON_MPS_SHARDED=1`, each
correction computes the Rayleigh gaps, safety mask and complex entries
in one Triton launch. The projected matrices and the acceptance checks
still use complex128 arithmetic.
These local checks do not bound accumulated circuit error.

With refinement and Gram graph replay enabled, the additional opt-in
`FQ_MPS_LINKED_PROJECTION=1` (`--linked-projection` in the sharding
benchmark) shares the input, energy and Gram storage across two CUDA
graphs. The eigensolve runs between them. The second graph tries two
corrections with the same acceptance checks and whole-group retry.
Each thread caches up to six graph pairs across devices, shapes and
solver policies. Further keys use the separate graphs. Use
`--compare-linked-projection` to measure both paths in ABBA order.

### Experimental prefix factorization for the inward sweep

`FQ_MPS_FAST_SWEEP=1` with chain graphs enabled changes the local
canonicalization of a planned, no-gradient CUDA forward pass. A square
site unfolding can use an identity isometry and pass its entire matrix
to the next site. This does not require an inverse, even at deficient
rank. The standard positive-diagonal QR helpers remain unchanged.

For runs of two to eight full-width sites (up to twelve with long sweep),
let A be the current site
unfolded with physical index on the row axis and G the previous transfer's
Gram matrix. The next metric is Aᴴ (G ⊗ I₂) A. With G initially equal
to the identity, all metrics can be formed before one batched Cholesky
factorization. The right sweep exchanges the two bond axes first.
The triangular factors remain complex128 until the solve finishes.
The code checks the isometries and each local reconstruction with both
incoming and outgoing transfers rounded to complex64. A failed
factorization, nonfinite metric, orthogonality defect at least 1e-9 or
relative squared reconstruction error above 1e-12 rejects the entire
run. The caller retains the original sites for QR fallback.

## Spatial one-site forward contractions

Set `FQ_MPS_SPATIAL_ONE_SITE=1` with spatial bucketing enabled to group
independent explicit 2×2 gates in a single-sample, no-grad local forward.
The executor stops at repeated wires, existing fused operations and other
instruction types. Runs of at least four gates group sites by identical
tensor shape. Each chunk contains at most 128 sites and at most 65536
complex input elements. Singletons retain the normal site path.

The existing MPS-003 dispatch evaluates the packed contraction volume and
uses its normal fallback below the Triton threshold. This can change
rounding before later SVDs. Use `--spatial-one-site --frozen-inputs
--check-capped` with `benchmarks.mps_forward_parity` to measure a separate
configuration. Compare regression reports only with matching flags.
`spatial_one_site_bucket_count` counts packed contractions and
`spatial_one_site_bucketed_gate_count` counts their constituent gates.

## Automatic diagonal cycle rank

With `FQ_MPS_AUTO=1` the local complex64 and complex128 GESVD paths on A800 check
whether the first remote diagonal interaction closes an adjacent path.
The input must be a single product state. Balanced no-grad execution,
a zero cutoff and a cap above four are required. The automatic path
excludes CUDA graph capture and inference mode. It checks prebuilt
diagonal matrices on every call, including cached programs. The check
may synchronize CUDA. The proven width of four applies only while
routing and applying the closure. See `cycle_rank_count` and the
`cycle_rank` truncation records for the actual splits.

Set `FQ_MPS_CYCLE_RANK=0` to disable this bound or `1` to request it
explicitly under the existing structural guards. Unset or `auto`
uses the device policy. The double-precision rank bound does not require
a Jacobi kernel. Sharded execution retains its separate opt-in.

### Grouped short-bond SWAP reports

In local no-grad balanced forwards, an A800 with `FQ_MPS_AUTO=1` and
a bond cap of eight can validate a sequence of 2 to 64 routing SWAPs
in one host read. This requires complex64, batch size one, zero cutoff,
the GESVD policy and the Triton Jacobi implementation. The two halves
of a remote gate are validated separately, in their original order.
Every split still uses its own rank bound and discarded tail. Intermediate
sites remain private until all reports are valid. On rejection, replay
the entire affected half using the ordinary per-bond checks.

Set `FQ_MPS_GROUP_SWAP_REPORTS=0` to disable grouping or `1` to opt in
for eligible CUDA runs with a cap from one to eight. Unset or `auto`
uses the A800 policy. The returned state's `grouped_swap_count` counts
committed SWAPs, excluding rejected attempts. The forward benchmark
records both this count and the total SWAP count. The option does not
change distributed communication, training, or CUDA graph replay.

### Ordered adjacent gate reports

With `FQ_MPS_AUTO=1`, the A800 balanced Jacobi path also groups 3 to
64 consecutive forward-oriented adjacent gates with explicit 4 by 4
matrices at bond cap eight. Overlapping gates consume the previous
split's factors in circuit order. A disjoint bucket, reversed wire
order, parameter binding or channel ends the group. Structural rank
selection and whole-program controlled expansion retain their usual
paths. Failed reports discard all staged factors and replay the original
gates individually. The state records committed gates in
`grouped_adjacent_count`, separately from routing SWAPs.

Set `FQ_MPS_GROUP_ADJACENT_REPORTS=0` to disable this optimization, or
`1` to request it on another CUDA device with the Triton Jacobi path
enabled. The same no-grad, complex64, batch-one, zero-cutoff and GESVD
guards apply. CUDA graph capture is excluded.

### Reusing wire positions in untruncated local forwards

On A800, `FQ_MPS_AUTO=1` may leave logical wires in their current
physical positions between gates for 8 through 12 qubits. At the first
remote gate, the executor applies the rest of the circuit in the original
gate order, tracking both operands of every gate. Before returning it
restores the logical site order. The returned MPS can have a different
gauge, so compare physical state overlaps and norms.

A cut with k sites to its left has Schmidt rank at most
2 ** min(k, n - k) for any wire permutation. The planner requires a cap
of at least 2 ** floor(n / 2), zero cutoff and unit initial bonds. The
ordinary full-rank pair split preserves the width bound by induction
from the two neighboring bond widths. This proof does not authorize a
layout change in a truncated simulation.

The planner compares left, middle and right meeting points with a
lookahead policy that scores the distances of up to five future pairs.
It includes final restoration in its cost. The best candidate must save
at least eight routing SWAPs and at least 20 percent of the original
count. Planning runs inside the forward timer. See `local_swap_count`
for executed swaps and `saved_routing_swaps` for the reduction.

This path requires no gradients, batch one, complex64 and static
one-site or two-site matrices or native CX/CZ gates. Dynamic bindings,
nonstandard SWAP matrices, balanced splits, graph capture and competing
whole-circuit shortcuts retain the ordinary path. Set
`FQ_MPS_EXACT_ROUTE=0` to disable it or `1` to test other devices and
sizes under the same exactness conditions. The switch does not select
a distributed layout or affect sharded execution.

## Double working precision for bounded local forwards

Set `FQ_MPS_PRECISE_FORWARD=1`, `FQ_MPS_STRUCTURAL_RANK=1` and
`FQ_MPS_BALANCED_SVD=1` together to request this experimental path. With
balanced SVD in auto mode it is available only when the cap may bind.
The executor accepts single-sample complex64 circuits starting in the zero
state, with gradients disabled, spatial bucketing enabled, max_bond from
1 to 16 and zero cutoff. Supported gates are forward adjacent CX, plain
float RX/RY/RZ and unbound 2×2 complex64 prebuilt matrices on the same
device. Other programs, inference mode and CUDA graph capture retain the
ordinary path. Leave FQ_MPS_PRECISE_FORWARD unset to disable it.

Independent sites are grouped by shape and gate type, with a new group
after a dependency. Gate values are formed at the requested precision.
Working tensors and contractions stay complex128 until the final conversion.
CUDA uses batched gesvdj with the normal checked SVD fallback. Equal-shaped
output sites are disjoint views of a shared allocation. This can retain
extra memory if one view outlives the rest. Temporary tensors can also
consume more memory than the standard path. A matching capped trajectory
can have poor overlap with the untruncated state when the cap is too small.

### Avoiding truncation when controlled expansion fits

With both `FQ_MPS_PRECISE_FORWARD=1` and `FQ_MPS_CONTROLLED_EXPANSION=1`,
the same supported zero-state programs can use exact CX expansion through
bond cap 64. Each forward adjacent CX doubles the width of its cut.
The executor checks every cut against the requested cap before starting.
This route keeps native Python rotation angles in float64, uses prebuilt
complex64 matrices as supplied, batches independent endpoint expansions
and runs a complex128 left QR sweep before returning complex64 sites.
It avoids rank truncation but still incurs floating-point roundoff.
The QR sweep and temporary sites may cost more than a capped solve.

Call `run_mps_adaptive` from `flagquantum.simulation.mps.entrypoints` under
`torch.no_grad()` with `exact_start=True`, zero error budget, zero cutoff
and an explicit `max_bond_cap` larger than `initial_max_bond` to permit
the existing planner to choose a proven bound before the first pass.
When the expansion does not fit, the ordinary capped and adaptive policies
remain in force. Check `final_plan.budget_satisfied` on the returned result.

### Width-two exact expansion

For exact expansion, each adjacent CX appends the same branch index
at its two endpoints. Consecutive CX gates can therefore batch factors
at different sites by their position on each wire. A local rotation ends
the run. Each wire retains its own factor order, including repeated cuts.
This scheduling does not apply to truncated splits.

Set `FQ_MPS_PRECISE_FORWARD=auto` with `FQ_MPS_AUTO=1` and
`FQ_MPS_CONTROLLED_EXPANSION=1` to select the double working path only
for eligible A800 forwards of at least 64 sites with a cap from 2 to 64
and exactly one forward CX on every cut. Other programs keep ordinary
routing. This mode requires spatial batching and the width-two scan to
be enabled. Use `FQ_MPS_PRECISE_FORWARD=1` to explicitly request double
working precision on other eligible inputs, including capped solves.

The precise controlled-expansion path on CUDA uses a parallel prefix scan
before writing the returned complex64 sites when the chain has at least
64 sites and every internal bond has width two. It composes the local
4-by-4 Gram transfer maps in complex128, checks the resulting isometries
and their reconstruction of the weighted sites, and only then replaces
the chain. Exact zero pivots use orthogonal completion. A failed check
leaves the original sites intact for serial QR. Set
`FQ_MPS_WIDTH_TWO_PREFIX=0` to force serial QR. This optimization does
not change the requested bond cap, the structural proof or gate order.

## Larger exact CX expansions

With spatial batching, `FQ_MPS_PRECISE_FORWARD=1` and
`FQ_MPS_CONTROLLED_EXPANSION=1`, set `FQ_MPS_WIDE_EXACT=1` to allow
an exact CX expansion above width 64. This applies to single-sample
complex64 product-state forwards without gradients or cutoff, outside
inference mode and graph capture. Gates must be supported local rotations
or prebuilt single-site matrices and adjacent left-to-right CX gates.
The caller must allow a sufficient bond cap. For adaptive runs with
`exact_start=True` and zero error budget, the first pass may allocate
the proven width within that cap. Check the final budget on fallback.

Each CX doubles the expanded width at its cut. The route admits widths
through 256 when the site count times the squared maximum width is at most
2**22. This bounds the complex128 data of one chain to 128 MiB. Layer
temporaries, retained views and QR workspace can raise peak memory.
The bound avoids rank truncation and does not bound floating-point drift.

For balanced CPU complex64 forwards using the default gesvd driver,
`FQ_MPS_PRECISE_FORWARD=1` also enables the proven rank-four diagonal
cycle closure in auto mode. Set `FQ_MPS_CYCLE_RANK=0` to opt out.

### Product layers in local forward execution

With spatial bucketing, structural rank, spatial one-site execution and
local packing enabled, A800 auto mode can batch independent product factors
through exact swaps and proven inactive two-site gates. Set
`FQ_MPS_PRODUCT_LAYERS=0` to disable this selection. The circuit must have
10–64 sites, at most 256 prebuilt operations and equal nonzero local depths
after fusion. The input must be a single complex64 product state with zero
cutoff. Proofs reread the incoming factors and pair operators on each
attempt. An unproven gate or unequal path depth leaves the input untouched
for the normal execution loop. Output sites are disjoint views of the
last batch. No dense state is built.

## Packed diagonal expansion

With the A800 forward policy, spatial one-site batching, controlled
expansion and Triton controlled kernels enabled, a product-state chain
of 10–32 sites can expand alternating layers as one batch. The program
starts with a full layer of prebuilt one-site operators. Each of two to
four rounds contains a directed diagonal sweep over all adjacent edges
in ascending order followed by another full one-site layer. Zero cutoff
and a cap covering all branches are required. Set
`FQ_MPS_DIAGONAL_LAYERS=0` to disable the path. The ordinary final QR
sweep is the default. With Triton QR enabled, setting
`FQ_MPS_DIAGONAL_QR=1` also tries small reduced QR kernels in this sweep
to trade latency for lower peak workspace.

### Double-precision Jacobi buckets

Set `FQ_MPS_DOUBLE_BUCKET=1` together with `FQ_TRITON_MPS_JACOBI=1`
and `FQ_TRITON_MPS_JACOBI_DOUBLE=roundoff` to batch independent
complex128 splits in a local balanced CUDA forward. Each block solves
one matrix of at most 32 by 32. This requires a single circuit, no
gradients, a zero cutoff, the GESVD policy and a bond cap through 64.
The kernel zeros singular values at or below 1e-14 times the Frobenius
norm before taking square roots. Their squared weight is included in
the diagnostic even at full rank. Any invalid report rejects the whole
bucket and returns to the usual batched SVD. CUDA graph capture and
sharded execution are excluded. The first launch may incur compilation.

### Rank bounds for explicit controlled matrices

Set `FQ_MPS_PREBUILT_RANK=1` for a local, single-sample complex128
balanced forward with zero cutoff and cap 32 or 64. Every two-site
operation must carry an adjacent prebuilt 4 by 4 matrix with two exactly
zero off-diagonal blocks. The two diagonal blocks give a decomposition
into two product operators, so the next bond needs at most twice the
current bond dimension. This bound never raises the caller's cap.

The check runs again on every call, including cached programs. It can
synchronize CUDA. A nonzero off-block entry, nonfinite value, unsupported
gate or capture keeps the ordinary path. This option does not change
the distributed policy. Existing numerical cutoffs still apply.

### Replaying short sequences of balanced splits

Set `FQ_MPS_PAIR_GRAPH=1` to capture grouped SWAPs or grouped adjacent
gates on the default CUDA stream. The option requires the existing
grouped Jacobi path, complex64, batch size one and bond cap eight.
It applies to runs of 3 through 16 pairs with all site dimensions at
most eight. Use this option for repeated forwards, since warmup and
graph capture add setup time.

A thread caches at most 64 graphs across devices. The key includes
the route, operand shapes, device, cycle flag and untouched wires.
Each replay copies the current sites and any new gates into the captured
input buffers. The executor copies the output sites, checks every
diagnostic and commits the run only if every split passes. A rejected
run returns to the ordinary per-gate path. An unsupported shape, a full
cache or a nondefault stream retains eager grouped execution.

### Double-precision forward SVD streams

Set `FQ_MPS_DOUBLE_SVD_STREAMS=1` together with `FQ_MPS_SVD_STREAMS=1`
to run independent complex128 CUDA `gesvd` calls concurrently. This local
path requires `torch.no_grad()` outside inference mode, batch size one, and
at least eight independent square matrices of order 64 or 128. It keeps
the same solver and precision. Concurrent solves may increase peak GPU
memory. Sharded execution and gradient tracking remain unchanged.

### Optional local projection at bond cap 32

With the A800 automatic policy and balanced splits enabled, set
`FQ_MPS_LOCAL_PROJECTION_32=1` to try the checked Gram projection for
groups of 2 to 32 independent 64 by 64 complex64 matrices. This path
requires a batch size of one, zero cutoff, a circuit cap of 32 and a no-grad
forward outside inference mode and graph capture. Temporary structural
bounds of 32 in wider circuits keep the normal split path. It uses the existing
double-precision Gram solver. If the projection checks fail, the entire
group continues through the existing split policy. Different factor
bases may change later truncation results, so this option defaults to off.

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

### Double-precision product layers

For local complex128 forwards on A800, opt in with
`FQ_MPS_DOUBLE_PRODUCT_LAYERS=1` alongside `FQ_MPS_AUTO=1`,
`FQ_MPS_STRUCTURAL_RANK=1` and `FQ_MPS_SPATIAL_ONE_SITE=1`.
Keep spatial buckets, local packing and product layers enabled. The
executor checks each carried matrix and the initial product factors on
every invocation. It groups independent one-site gates across proven
swaps and gates that act as identity on the input support. Execution
requires batch one, zero cutoff and disabled gradient tracking. The
state stays in complex128, and a later change to a gate or the input
can make the program ineligible. This route does not affect sharding.
