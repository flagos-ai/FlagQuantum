# MPS Runtime

This directory owns rank-local state lifecycle, ownership and distribution,
transport sequencing, memory/workspace policy, checkpoint and restart,
production gates, profiling, and Runtime-facing result records.

It does not own tensor algebra or numerical kernels. Rank-local gate math lives
in `simulation/mps/rank_local.py`, compiled site kernels live in
`simulation/mps/site_kernels.py`, compiled layer contraction and factorization
live in `simulation/mps/compiled_layers.py`, and QR/SVD math lives in
`simulation/mps/factorization.py`. Reverse pair factorization,
truncated-subspace projection, rank-local adjoint projection, and VJP
evaluation live in `simulation/mps/reverse.py`. Import these numerical owners
directly; local observable contractions live in
`simulation/mps/observables.py`. Do not recreate Runtime aliases or a second
implementation.
Canonicalization sweep order, ownership, transfers, and metrics remain in
`canonicalization.py`; its QR, transfer absorption, residual, and norm formulas
live in `simulation/mps/canonicalization.py` and
`simulation/mps/canonical_chain.py`.

## Ten-minute change path

- Change the development distributed MPS lifecycle in `execution.py`.
- Change contiguous shard planning or instruction placement in `planning.py`.
- Change the development result facade or sharded-state behavior in
  `distributed_state.py`.
- Change production rank-owned state in `state.py`, ownership migration in
  `distribution.py`, or transport sequencing in `metadata_transport.py` and
  `reverse_transport.py`.
- Change canonicalization sweep ownership or transport in `canonicalization.py`;
  change its tensor math in `simulation/mps/canonicalization.py`.
- Change forward ownership, communication, lifecycle, or evidence in
  `forward.py`; change reverse lifecycle in `reverse.py`, the per-instruction
  tape entries and final sweep it delegates to `reverse_tape.py`, or
  `reverse_replay.py`. Their local instruction buckets call
  `simulation/mps/compiled_layers.py` rather than owning tensor contraction.
- Change reverse pair factorization, truncated-subspace projection, rank-local
  adjoint projection, or VJP evaluation in
  `simulation/mps/reverse.py`.
- Change local observable environment or MPO contraction math in
  `simulation/mps/observables.py`; change cross-rank scans and pipelines in
  `reverse_observables.py` or `reverse_z_observables.py`.
- Change memory admission or microbatch policy in `factorization.py`.
  That file also owns the bounded workspace pool and Runtime error translation;
  it must not wrap rank-local gate application or duplicate QR/SVD numerics.
- Change numerical tensor behavior in the corresponding Simulation module,
  not here.
- Change reusable local compiled training steps or owner-sharded parameter
  synchronization in `compiled_training.py`; multi-step distributed training
  lifecycle remains in `training_engine.py`.

Run the focused MPS unit tests first, then the CPU vertical slice and
architecture checks. An ordinary numerical change should not require edits in
this directory.

### Rank-owned pure forward validation

The eager forward executor accepts an optional validated contiguous
`site_ownership` plan. Use the same plan and environment on every rank.
With an infinite rebalance threshold the ownership stays fixed. Under
`torch.no_grad()` and the default unsupported gradient policy, capped
zero-cutoff eager splits default to `FQ_MPS_BALANCED_SVD=auto` on local
and cross-rank bonds. All ranks check the same circuit before execution.
Use `0` to restore the previous asymmetric convention, or `1` to force
balanced splits. Compiled and gradient paths keep their existing policy.

Run from the repository root with an initialized torchrun environment.

```sh
torchrun --standalone --nproc-per-node=2 -m benchmarks.mps_sharded_forward \
  --device cpu --cases brickwork-32-14-32-302 random-10-8-8-777 \
  --weighted --waves --output ranks.json
```

The harness uses Gloo for CPU and NCCL for CUDA. It routes nonlocal pairs
before timing and uses the unmodified original gates for local validation.
The weighted plan estimates final bond sizes and calls the existing
factorization cost planner. The optional wave schedule groups disjoint
two-site operations by even cuts, odd cuts and local work. Dependencies
keep their order. The default uses uniform sites and original routed order.

Each sample times the full rank-owned executor including initialization,
canonicalization, metadata and internal communication. It excludes process
startup, circuit preparation, static scheduling and the validation gather.
The slowest rank determines each sample. Use the one-rank run of the same
executor as a strong-scaling baseline. Check the optimized local engine
separately before making end-to-end performance claims.

For an exact forward route add `--exact-controls` to the sharded benchmark.
The input adapter checks every routed pair against the CX matrix and doubles
the width of each affected cut starting at one. If all cuts fit both the
configured cap and width 64, the benchmark builds native CX instructions
and passes `controlled_expansion=True` to the executor. With `--triton`
this also requests the existing Triton site expansion implementation.
An unsupported pair or excessive width keeps the standard circuit route.
Expansion is all-or-nothing because a partial gauge change before a
truncation could change the output state.

The report records the policy and actual expansion count separately.
Expanded boundary gates still count toward ownership. Their endpoints
append the same branch independently, so only the final canonicalization
crosses the cut. The strong-scaling audit recomputes eligibility, reduced
QR transfer shapes and directional byte counts. Recalibrate placement
and world-size plans if the policy changes.

### Exact expansion buckets and precision scaling

Add `--expansion-buckets` to `--exact-controls --buckets --triton
--planned-exchange` for a single-sample complex64 forward. Direct calls
set `FQ_MPS_EXPANSION_BUCKETS=1` with the corresponding prerequisites.
For CPU execution with a single sample and fixed ownership,
`FQ_MPS_EXPANSION_BUCKETS=1` also enables native CX/CZ packing when
controlled expansion is active. No Triton flags are required on CPU.
After the complete circuit passes the width check, equal-shape endpoints
of up to 32 disjoint CX or CZ gates share an expansion along the unchanged
bond. Each rank packs only its own sites. Gate order, orientation, ownership
and per-gate accounting stay unchanged. RZZ and unmatched endpoints use
individual expansion. Independent single-site gates use the existing
local buckets. The option defaults to off and cannot change the cap.

Use the following ordered cases together with `--balanced-reference`,
`--check-cuquantum` and `--exact-controls` for the precision diagnostic.

```bash
--cases brickwork-512-10-16-302 brickwork-512-10-32-302 \
        brickwork-512-12-32-777 brickwork-512-12-64-777
```

Collect all four at each of 1, 8 and 16 ranks. Use the same flags and
sample count across all three runs, with eight ranks per multi-GPU node.
Run `python -m benchmarks.mps_strong_scaling --precision-series one.json
eight.json sixteen.json` to audit them. Each pair uses the same rotations
and changes only the bond cap. The upper cap must reproduce the independent
untruncated reference. Both caps also require agreement with the complex128
balanced reference and cuTensorNet GESVD, including squared norms.
A failed comparison invalidates the series. Keep failed JSON rows for
diagnosis. The original three-case scaling gate remains separate.

For a conventional split each boundary participant reports both payloads. The benchmark divides
their sum by two and checks send counters including the final left-to-right
canonicalization sweep. Payload totals exclude descriptors and collectives.
Memory reports resident output site bytes, not peak allocator usage.
Validation reconstructs the MPS once outside timing, checks normalized
overlap and squared norm against local execution, and reports independent
untruncated fidelity. Agreement with local execution alone does not imply
cuTensorNet parity. CPU results only validate development semantics.

The optional `--overlap` benchmark flag sets `overlap_boundary_work=True`.
It requires fixed ownership and the eager, no-gradient forward path.
While the right owner receives the updated boundary descriptor, it can
prepare one later pair from the same disjoint layer. The pair must be
fully local and independent of every intervening operation. The executor
consumes the cached output and truncation metadata in instruction order.
CUDA posts the receive on a communication stream before starting local
work. Gloo performs the same preparation serially for correctness testing.
The timer `overlap_work_seconds` measures time spent preparing the pair,
not time saved. A local preparation failure is propagated after draining
the peer's payload.

### Inward canonicalization and placement

For eager forward measurements, `--weighted --cost-floor 0.25` charges
every site at least a quarter of the largest site cost before placing
contiguous cuts. This models the launch cost of small factorizations.
The default floor is zero. The option requires weighted placement.

`--inward` selects an opt-in no-gradient sweep. Each end sends QR
transfers toward the center at wire `n_qubits // 2`. Ranks on the right
skip the left sweep and can start immediately. The center receives the
left transfer first. Every cut carries one transfer. An explicit
`canonical_center` in the internal executor overrides the midpoint.
Without this option the executor retains its original full left sweep.
The gauge can differ, so the benchmark checks state overlap, squared
norm, canonical residual and the norm represented by the center.

With planned exchanges and shard streams, the inward forward sweep can
group two through eight consecutive local complex64 sites of shape
`(1, 64, 2, 64)` on CUDA. A group starts after any incoming transfer.
It ends before the center, a shape change or a rank boundary. The last
triangular transfer uses the existing absorption or send step. No group
crosses the center or changes the communication order.

The grouped path propagates Cholesky factors of complex128 Gram matrices,
rounding each transfer to complex64 before absorption. It solves for
the isometries in one batch. A failed factorization, nonfinite input,
orthogonality defect of at least 1e-9 or relative squared reconstruction
error above 1e-12 after rounding rejects the group. The original QR then
runs on untouched sites. The temporary byte counter includes all grouped
output sites and the final transfer. Use the measured allocator peak for
internal solver and validation buffers. Disable grouping with
`FQ_MPS_CHAIN_QR=0`. Autograd, inference mode and graph capture bypass it.

For repeated CUDA forward passes, `--chain-graphs` enables
`FQ_MPS_CHAIN_GRAPHS=1` with `--streams --inward --planned-exchange`.
Only eligible groups on the default stream replay. Each host thread caches
up to eight graphs keyed by device, bond width, group length, direction and
choice of factorization strategy.
Other groups use the existing checked solve. The first call warms up and
captures the solve on a side stream. Each replay refreshes the input
storage and checks the current result before copying both outputs.
The site and transfer tensors returned to the caller never alias graph
storage. Failed numerical checks keep the existing QR fallback.

The experimental `--fast-sweep` option requires `--chain-graphs`.
It sets `FQ_MPS_FAST_SWEEP=1` for a planned inward forward pass.
For a square unfolding of order at most 64 with one complex64 sample,
the owner keeps the identity isometry and sends or absorbs the unfolding
itself. This transfer can be dense. The gauge changes but the bond size,
transfer shape, peer and message order are unchanged. For eligible
equal-width groups the graph uses batched prefix Cholesky QR. Groups
outside the replay cache keep the existing checked solve. Both changes
are disabled by default. Use `--compare-fast-sweep` with the fixed suite,
CUDA, `--check-cuquantum` and at least five repeats to alternate the
two policies. The `fast_sweep` field records the request, including
circuits that never reach an eligible site.

Use `--narrow-sweep` with `--fast-sweep` to include equal-width groups
of shape `(1, 16, 2, 16)` or `(1, 32, 2, 32)` alongside width 64.
Set `FQ_MPS_NARROW_SWEEP=1` for direct executor calls with fast sweep
enabled. The default is off. Groups retain the numerical checks and
QR fallback. All widths share the eight-entry cache limit. The
`narrow_sweep` field records the request, while `chain_replays` counts
replays across all eligible widths. Use `--compare-narrow-sweep` with
fast sweep on the fixed suite to compare `wide` and `narrow` in ABBA order.

Use `--long-sweep` with `--fast-sweep` to raise the grouping limit from
eight to twelve sites for planned inward CUDA execution. Planning and
replay share the same limit. The extra sites can remove a singleton QR
at a group boundary. Set `FQ_MPS_LONG_SWEEP=1` alongside fast sweep and
chain graphs when calling the executor directly. The default is off.
Use `--compare-long-sweep` with `--fast-sweep` to measure this change
alone. Only one comparison switch may be active at a time.

For repeated width-16 sites, add `--extended-prefix` to
`--long-sweep --narrow-sweep --fast-sweep` and their prerequisites.
Direct calls use `FQ_MPS_EXTENDED_PREFIX=1` alongside the corresponding
environment switches. This opt-in raises the limit to 24 for groups of
shape `(1, 16, 2, 16)` only. Widths 32 and 64 keep the twelve-site limit.
A group stops at any change of shape or ownership. Both the scheduler
and the CUDA graph entry point check the width-dependent limit.

Add `--wide-prefix` to this configuration to increase that limit from 24
to 64. Direct calls also require `FQ_MPS_WIDE_PREFIX=1`. The option is
off by default. Scaling reports track `wide_prefix` separately so that
24-site and 64-site runs cannot be paired.

The same finite-value, Cholesky, orthogonality and reconstruction checks
apply. Longer products can fail these checks, so validate each input
regime and measure retry costs. `extended_prefix` records the request,
while `chain_replays` counts actual graph submissions on each rank for
the final forward. Compare runs with identical modes at all rank counts.
The default remains off.

Use `--polar-sweep` with `--planned-exchange --exact-controls --fast-sweep`
to refine grouped prefix factors after exact control expansion. The runtime
switch `FQ_MPS_POLAR_SWEEP=1` is off by default. This also permits grouped
inward sweeps for local-only single-rank runs with chain graphs enabled.
Two complex128 Newton–Schulz steps refine the isometry while leaving the
transfer unchanged. Rank, orthogonality and rounded reconstruction checks
still gate acceptance, with QR fallback on rejection. Refined and ordinary
graphs have separate cache entries. Local checks do not guarantee agreement
with a different solver's final state norm on long chains.

Add `--long-polar` (`FQ_MPS_LONG_POLAR=1`) to `--polar-sweep`,
`--narrow-sweep` and `--long-sweep` to try up to 64 adjacent width-32
sites per graph. A failed long group leaves the current transfer intact
and retries the same interval in groups of up to 12 before falling back
to site QR. The retry consumes each updated boundary tensor in sweep order.
Width 64 keeps the shorter limit. The option is off by default. Count
replays separately from elapsed time since a rejected group can replay
more than once at different sizes.

Use `--deferred-sweep` with `--fast-sweep` to defer replay validation in
a planned inward multi-rank sweep. Direct callers set
`FQ_MPS_DEFERRED_SWEEP=1` consistently on all ranks. The policy defaults
to off. For the fixed suite, `--compare-deferred-sweep` alternates
`immediate` and `deferred` with the same fast sweep settings. Single-rank
execution retains immediate checks. For exact controlled expansion,
deferred mode alone keeps immediate checks because redundant bond
directions can make the prefix Gram matrix singular.

Use `--polar-pipeline` with `--long-polar --deferred-sweep` to opt into
collective validation for exact polar sweeps. Direct callers additionally
set `FQ_MPS_POLAR_PIPELINE=1` on all ranks. The trial avoids a host read
of the decision at each rank boundary. A retry still uses polar refinement,
with the usual short-group and QR fallbacks.

Direct callers can set `FQ_MPS_BOUNDARY_TRIAL=1` on every rank for a
diagnostic with the deferred polar pipeline. Only the ranks one quarter
of the world size from each end are candidates (rounded down with a
minimum distance of one). An interior shard with at
least 13 sites and a uniform outgoing window of 12 complex64 width-32
sites may send a predicted triangular factor before receiving its input.
The ordinary sweep still runs. A relative matrix check and triangular
change-of-basis check gate acceptance. The metrics gather carries positive
scale corrections to the center. Any rejection retries the entire sweep
from the saved shards. This can double traffic. Local checks do not bound
global fidelity. Validate against an independent reference for every case.
Strong scaling certification excludes this experimental mode.

For an experimental split of the polar pipeline, set
`FQ_MPS_EARLY_TRANSFER=1` on all ranks. At a width-32 outgoing boundary,
the first CUDA graph computes the prefix factors and submits the rounded
transfer before the second graph solves the local isometries. Only the
trial sweep uses this split. An invalid Cholesky factor or conversion
overflow sends a zero placeholder. A late reconstruction failure rejects
all dependent work through the same collective retry. The split requires
two to 64 sites and a default CUDA stream. A full split-graph cache falls
back to the regular sweep. The last iteration records early transfers per
rank. In the two-node TLE diagnostic use `POLAR_EXCHANGE_EARLY=1` with
`POLAR_EXCHANGE=1` and `POLAR_EXCHANGE_PIPELINE=1`.

For an independent comparison, start with a version 3 exact placement plan
calibrated with deferred sweeps enabled and the polar pipeline disabled.
Use the same cases, hardware, modes and balanced reference. Supply
`--placement-plan plan.json --compare-polar-pipeline` to the benchmark.
The order is immediate, collective, collective, immediate. All four
blocks use the selected end widths. Verify both latency ratios in the
same gate generation environment with the following command.

```bash
python -m benchmarks.mps_shard_placement trial.json --verify-exact-plan plan.json \
  --verify-polar-pipeline --output decision.json
```

Each rank keeps the original local tensor references through the metric
gather. Sweep steps replace tensors without modifying their storage.
Every replay retains a private validity bit. Invalid results are masked
to zero on device before transfer. All provisional outputs are discarded
if any rank reports failure. The existing packed report uses the sign of
the positive message count to detect inconsistent modes and a negative
residual to request a retry. No extra collective is needed on success.

A retry restores every shard, repeats the sweep with immediate checks
and replaces the gathered report. The returned metrics count communication
from both attempts. Temporary storage includes the original shard during
the trial. A retry contributes to the time after the first sweep mark and
fails the benchmark's single-pass communication gate. Compare end-to-end
latency because device waits can move from the sweep to the report.

The benchmark reports the requested mode as `chain_graphs` and counts
graph submissions (including rejected groups) in each rank's
`chain_replays` for the last forward pass. A count of zero is possible
on short shards or small bonds. Compare warm timings separately from
initial graph capture and check allocator peaks when enabling this option.

For a fixed forward strong-scaling series, repeat the following with
1, 2, 4 and 8 ranks and separate outputs. Use the slowest rank per
iteration and the median of five measured iterations. Compare against
both the same executor on one rank and the optimized local path.

```bash
torchrun --standalone --nproc-per-node=8 -m benchmarks.mps_sharded_forward \
  --device cuda --weighted --cost-floor 0.25 --waves --overlap --inward \
  --cases ghz-64-1-2-302 brickwork-32-14-32-302 brickwork-64-16-64-302 \
  --repeats 5 --output ranks8.json
```

Per-rank CUDA peak allocation covers PyTorch allocations during measured
forward iterations, including live inputs. It excludes validation gathers,
warmup and allocations outside the PyTorch allocator. CPU peaks are null.
Point-to-point payloads include final canonicalization and count each
sender once, split by launcher node rank. Descriptors, collectives and
wire-level protocol overhead are excluded. These are forward diagnostics
only. They do not establish capacity, training or release qualification.

Run the offline strong-scaling check on raw JSON files in rank order.
An optional fifth file supplies the 16-rank run.

```bash
python -m benchmarks.mps_strong_scaling ranks1.json ranks2.json ranks4.json ranks8.json
```

The checker requires the same three circuits and scheduling options across
the series. It reconstructs bond sizes, traffic by destination and transfer
counts for single-sample complex64 execution, then checks timing medians,
memory, placement and accuracy. Invalid inputs fail validation. A valid
series can still miss the efficiency targets. See `target_met` on each
8-rank and 16-rank row. This tool reports diagnostics without promoting
release or scalability claims.

### Stream-ordered planned exchange

On CUDA, add `--stream-ordered` to `--planned-exchange` for a forward-only
experiment with NCCL and PyTorch `Work.block_current_stream`. Each planned
send or receive posts one payload. Independent work can be submitted after
posting and before the consumer stream joins the request. The executor
retains at most 64 single-payload requests per batch and waits on their
completion with a timeout before leaving the measurement scope. The launcher
also applies the MPS P2P timeout to the NCCL process group. Every rank must
use the same settings. Dynamic shapes and CPU traffic keep their existing
protocol. The default path remains synchronous.

The benchmark synchronizes the device before stopping the clock. The
`host_wait_seconds` counter covers explicit request waits and excludes GPU
stream stalls, implicit synchronization by a solver, and other collectives.
Use end-to-end forward samples to compare modes. The scaling checks verify
`stream_ordered_count` against independently reconstructed send and receive
counts. Keep a separate calibration for each mode.

Before the first stream-ordered circuit, all ranks collectively call
`warmup_mps_neighbor_communicators(device)`. This initializes both directions
of every adjacent route before different shards can submit different orders
of operations. Record the setup time in `rank_ownership[].neighbor_setup_seconds`.
A cached call reports zero. This one-time setup precedes the ordinary warmup
and is excluded from steady-state samples and message counts.

For transport diagnostics, Python callers may pass a scoped
`_LocalExchange` to `stream_ordered_mps_p2p`. Each rank must validate
its local peers by global rank and agree with its neighbors before entry.
Only single planned transfers to those peers use the provider. Other
peers keep the batched path. Disable direct and deferred sends and
overlap callbacks. The provider must preserve current-stream ordering
and check device errors before scope exit. Per-rank `local_exchange_count`
and `local_exchange_bytes` include both sends and receives. Sum only
sender records in `sends_by_peer` to count each link transfer once.
The NCCL scaling validator rejects local provider traffic.

Use `--direct-p2p` alongside `--stream-ordered` to submit each planned
NCCL transfer via `isend` or `irecv` without constructing a one-item
batch. In Python, every rank must use `stream_ordered_mps_p2p(direct=True)`.
The default remains batched. Stream dependencies, overlap callbacks and
the bounded request drain are unchanged. With eager NCCL initialization
PyTorch warns that single requests serialize on the group communicator.
The option reduces host submission work and does not create parallel
communicators. The benchmark retains eager initialization for both modes.
CPU transfers, metadata, and dynamic descriptors use their existing paths.

For a four-block CUDA comparison use `--compare-direct-p2p` in place of
`--direct-p2p`, enable cuQuantum checks and run at least five repetitions.
The block labels are `batched`, `direct`, `direct`, `batched`. Pass the
same comparison switch and labels to `benchmarks.mps_shard_regression`.
The checker requires the per-rank `direct_message_count` to match every
planned send and receive for direct runs and to be zero otherwise.

Use `--defer-sends` with `--stream-ordered` on all ranks to delay the
stream dependency for immutable gate sends until the next 64-request
drain or context exit. The pending list retains each contiguous send
buffer. Receives and canonicalization still join immediately. This
experiment is off by default and works with either submission mode.
For a four-block comparison use `--compare-defer-sends` with cuQuantum
checks and at least five repetitions. Pass the same comparison switch to
`benchmarks.mps_shard_regression` with baseline `immediate` and candidate
`deferred`. The checker validates deferred sends per rank against the
number of boundary exchanges.

### Interpreting rank wall times

The sharded forward benchmark records `host_phases_ms` alongside
`samples_ms` for each rank, with one entry per measured iteration.
Each entry partitions that rank's elapsed wall time into six intervals.

- `setup` covers entry, validation, allocation and exchange planning.
- `gates` covers the instruction loop and cache lifetime checks.
- `sweep` covers QR sweeps including transfers across ownership cuts.
- `canonical_metrics` covers residuals, norms and associated collectives.
- `metadata` covers final accounting, record exchange and result construction.
- `completion` covers exiting the transport context and device synchronization.

These boundaries read only the host clock. GPU work can cross a boundary
and be charged to the next blocking operation. Compare complete samples
and preserve their iteration and rank when attributing a latency. Medians
of separate phases need not sum to the median forward time. Older reports
without phase data are supported. If any rank reports phases, all ranks
must provide finite nonnegative intervals that reconstruct every rank time.

### Fused SVD diagnostics for sharded forward

Pass `--triton --shard-svd-stats` to enable
`FQ_MPS_SHARD_SVD_STATS=1`. For eligible single-sample, zero-cutoff
complex64 shard splits with no gradients, the existing cataloged Triton
statistics kernel checks the real and imaginary components of both factors
and the singular values, and reduces the gap and discarded squared weight.
The solver and error-budget checks stay in place. Factor dimensions up to
128 are supported. Larger factors and unsupported splits keep the existing
checks. The local statistics flag still has its original limit of 64.

The final measured iteration reports accepted spectra per rank under
`fused_svd_checks`. The `wide_spectra` subset counts matrices with at least
one dimension greater than 64. Zero is expected for circuits that never
reach an eligible solver. Keep these runs separate from calibration
without this option. The counters assume one forward per launcher process.

### Experimental staggered placement

With `--weighted --stagger-cuts`, the sharded forward benchmark looks for
consecutive adjacent pairs whose left endpoints differ by two. When present,
the planner tries both starting parities for alternating cuts. Odd interior
shard widths keep the two boundaries of a rank in opposite layers of a
checkerboard circuit. The planner minimizes peak estimated work across
the two candidates, breaking ties by summed squared load. It keeps the
original placement if the peak estimate would rise by more than 25%.
This heuristic changes only site ownership. It does not ensure that
general circuits have disjoint boundary work or lower latency. Calibrate
and replay with matching placement flags.

For a width-32 brickwork circuit eligible for exact controlled expansion,
`--sweep-exact-edges` compares the weighted baseline with 8, 16 and 24
sites at each end, then repeats in reverse order. Shorter end shards can
start the inward transfer earlier but increase work on the interior ranks.
This opt-in benchmark requires at least four ranks, sufficient sites for
each layout, the long polar sweep, expansion buckets, staggered cuts,
a cost floor of 0.35, and both balanced and cuQuantum checks. Each
candidate must save at least 5% in both orders. Selection minimizes the
worse of its two relative latencies. If no candidate qualifies, the
planner keeps the baseline layout.

Compile the calibration report in the same environment that generated
the gates and distribute the identical plan file to every rank. The
fingerprint covers the raw gate bytes. A different CPU math library can
change complex64 rounding even with identical seeds. Rebuild the plan
on the calibration host if the fingerprint differs. If replay ranks
disagree, resolve the generator mismatch before rerunning. The version 3 plan records the circuit fingerprint,
rank identities, modes, sample arrays, candidate widths and chosen width.
Use fresh workers with the same settings. Replace `--sweep-exact-edges`
with `--placement-plan plan.json --compare-placement` for a separate
baseline, chosen, chosen, baseline replay of the same cases. Check the
`confirmed` field for each circuit before adopting the plan. A failed
confirmation is a valid result. Malformed or mismatched evidence raises.

```bash
python -m benchmarks.mps_shard_placement calibration.json --output plan.json
python -m benchmarks.mps_shard_placement replay.json \
  --verify-exact-plan plan.json --output confirmation.json
```

With `--weighted --stagger-cuts --saturated-cuts`, the planner can choose
the last narrow bond before a width-64 interior without a timing sweep.
This opt-in placement applies when the estimated bonds double from one
at each end until they reach 64 and stay at 64 in between. Both end
ranks own five sites. The interior must admit odd shard widths with a
mean between three and ten sites, inclusive, on at least two interior
ranks. These bounds limit the number of cuts relative to local work
and the amount of work shifted away from the ends. Other profiles
keep the existing weighted placement. The estimates are shape bounds,
not measured Schmidt ranks. No gate, solver tolerance or truncation
cap is changed. The order of disjoint gates and spatial batches may
change when cuts move, so validate accuracy again on each layout.

The runtime entry point is `gate_aligned_cost_aware_mps_ownership` with
`alignment=1, stagger_cuts=True, saturated_cuts=True`. The benchmark
also requires a checkerboard pattern before requesting that placement.
Keep the policy fixed when replaying plans or comparing rank counts.
Explicit end widths and `--sweep-edges` are separate placement choices.

### Outward boundary solves

Add `--outward-splits` to a weighted, staggered, saturated benchmark
with `--planned-exchange`. For an eligible checkerboard with five sites
at each end, the planner tries six sites at both ends while retaining
odd interior shards of at least three sites. Before timing, the benchmark
compares the resulting ownership with the regular saturated plan. If
ownership is unchanged the solver stays on the left. Exact controlled
expansion also keeps the left solver.

The fixed-ownership forward executor accepts `solve_last_on_right=True`
for planned, zero-cutoff execution without gradients. Only the last cut
changes direction. Its left rank sends its site and receives the updated
left site back. The right rank keeps physical site order and applies the
original gate orientation. Forward reports restore the split record to
its original position on the left rank before aggregating error budgets.
This placement can increase payload bytes. Compare latency and fidelity
on the target topology before enabling it.

### Rank-major forward metadata

For planned CUDA exchanges with NCCL, each equal-width collective writes
directly into a contiguous table in rank order. The canonicalization table
keeps integer counters and the exact float64 bit patterns for residuals
and norms. The default forward report exchanges lengths first, followed by
padded JSON bytes, so each rank decodes only the declared lengths.
Other backends retain list-based collectives. These buffers contain
diagnostics and truncation records only. They never gather the MPS sites.

Set `FQ_MPS_FUSED_REPORT=1` on every rank, or use `--fused-report`
with `--planned-exchange` in the benchmark, to combine the metric
table, lengths and JSON prefixes in one gather. This requires the
fixed-ownership, zero-cutoff forward path with gradients disabled.
All ranks derive the same prefix capacity from the global instruction
count and world size, bounded to 1–32 KiB per rank. If any report is
longer, all ranks gather padded suffixes once, then decode the complete
records in rank order. The one-rank fast path skips both gathers.
The canonicalization counters still describe only the logical metric
fields and sweep traffic. Padding and report bytes are separate from
point-to-point traffic. Compare the combined elapsed time of
`canonical_metrics` and `metadata` because the joint gather now occurs
in the former phase.

The sharded benchmark also checks for rank-zero report errors on every
worker before starting the next case. File I/O, progress printing and
this status exchange occur outside the timed forward interval.

### Paired shard regression checks

Use `--streams` for the opt-in no-grad shard solver. Independent groups
of two to four square complex64 matrices of width 64 or 128 use one
caller-thread solve and one worker per remaining matrix. Each solve uses
a side stream ordered after its producer. The caller drains submitted work
even on failure before the existing isolated solver retries. Larger groups
retain the worker pool. The strict gesvd driver, validation, and truncation
policy are unchanged.

For a fixed configuration and rank count, run each of the three strong
scaling workloads in baseline, candidate, candidate, baseline order. Each
workload entry in the JSON array has a boolean `passed` and a `paired`
array of four full sharded forward reports, each annotated with its
`implementation` name. Use at least five timed samples per block and the
direct cuQuantum MPS accuracy check. For example, run

```sh
python -m benchmarks.mps_shard_regression paired.json --world 8 --baseline old --candidate dedicated
```

The checker verifies each block and rank mapping, pools the two blocks
per implementation, and reports the ratio of median slowest-rank times.
It exits unsuccessfully if any fixed workload exceeds 105% of its baseline.
This is a local diagnostic. The harness must still preserve the run order
and record which revisions were actually loaded.

To isolate the singleton eigensolver, use the same revision for both
implementations. Each block warms up once, resets peak memory counters
on each iteration and validates the last state against cuQuantum MPS.
Only the singleton solver flag varies between blocks. Regular spatial
batches keep their usual solver.

```sh
torchrun --standalone --nproc-per-node=8 -m benchmarks.mps_sharded_forward \
  --device cuda --compare-single-eigh --repeats 5 --weighted --waves \
  --overlap --inward --cost-floor 0.35 --planned-exchange --stream-ordered \
  --structural-rank --exact-controls --triton --buckets --streams \
  --boundary-buckets --shard-svd-stats --stagger-cuts --saturated-cuts \
  --outward-splits --projection-graphs --chain-graphs --check-cuquantum \
  --output solver.json
python -m benchmarks.mps_shard_regression solver.json --world 8 \
  --compare-single-eigh --baseline scalar --candidate batched
```

To compare separate and fused final reports, replace
`--compare-single-eigh` in the launcher with
`--batch-single-eigh --compare-fused-report`. For the checker replace
`--compare-single-eigh --baseline scalar --candidate batched` with
`--compare-fused-report --baseline separate --candidate fused`.
Keep the same planned exchange settings for all four blocks.

Use `--full-balance` with `--streams` to check both factors of full
64 by 64 projections with bond cap 64. For an ABBA comparison, replace
`--compare-single-eigh` in the launcher above with
`--batch-single-eigh --fused-report --compare-full-balance`. Use
`--compare-full-balance --baseline gap --candidate balance` as the
checker options after the world size. Include unchanged workloads as
controls and compare peak allocations as well as time.

Use `--gram-graphs` with `--streams` to replay the preparation of
small Gram batches. To isolate this change in the ABBA example, replace
`--compare-single-eigh` with
`--batch-single-eigh --fused-report --full-balance --compare-gram-graphs`.
Use `--compare-gram-graphs --baseline eager --candidate captured` after
the world size in the checker. Compare steady-state latency and peak
allocation together. Warmup includes the first capture for each layout.

### Calibrating a forward placement

Use a separate calibration and replay for each rank group. For example,
with the same distributed launcher, device order and environment throughout,
run these commands from the checkout on a single eight-GPU host.

```sh
run_sharded_forward() {
    torchrun --standalone --nproc-per-node=8 -m benchmarks.mps_sharded_forward \
        --device cuda --structural-rank --planned-exchange --weighted --waves \
        --overlap --inward --cost-floor 0.35 --triton --buckets --streams \
        --check-cuquantum --repeats 5 --stream-ordered --shard-svd-stats \
        --boundary-buckets --stagger-cuts "$@"
}
run_sharded_forward --cases brickwork-32-14-32-302 brickwork-64-16-64-302 \
    --sweep-placement --output sweep.json
python -m benchmarks.mps_shard_placement sweep.json --output placement.json
run_sharded_forward --cases ghz-64-1-2-302 brickwork-32-14-32-302 brickwork-64-16-64-302 \
    --placement-plan placement.json --compare-placement --output comparison.json
```

The sweep tests floors 0.35, 0.5, 0.7 and 0.8 in both orders. Every
block must pass forward validation. A changed ownership map must reduce
median latency by at least 5% in each direction. The smallest worst
ratio wins, with ties resolved toward the lower floor. Compile on the
same platform that generated the gates. Even a one-bit change in a gate
invalidates replay. Distribute identical plan bytes to every node.

For checkerboard circuits, replace `--sweep-placement` with
`--sweep-edges` and enable `--stagger-cuts` for calibration and replay.
This optional version 2 sweep adds three placements after the four
weighted candidates, then runs all seven in reverse. Each added candidate
reserves 3, 5 or 7 sites on **each** end. It distributes the remaining
sites among interior ranks in odd widths so adjacent cuts fall in
opposite layers. The recorded floor stays at 0.35 for these candidates
and does not control their widths. Ties favor the earlier candidate.

Use at least four ranks. All three widths must fit, with at least one
site per interior rank and an even number of extra interior sites.
Exclude incompatible circuits from calibration. They can still run
with the default placement during replay. Use `replay_placements` to
read either plan version. The legacy `replay_floors` rejects version 2
to avoid silently dropping the end widths.

Omit `--compare-placement` for a single planned run. Uncalibrated cases
use 0.35 and record `placement_calibrated=false`. Comparison stores four
reports per case in `paired` in baseline, planned, planned, baseline order.
Pool the two sets of slowest-rank samples for each arm before comparing
medians. The top-level time is only the first planned block. Calibration
and compilation are offline costs. These results measure repeated forward
execution and do not qualify as a fixed-placement scaling series.

### Mixed-shape forward work

With shard buckets and shard streams enabled, a full-width 128 by 128
CX bucket can overlap one independent rectangular pair on the same rank.
The other split must be 128 by 32 or 128 by 64 in either orientation.
Both pairs must belong to the same disjoint layer. Reversed, nonlocal,
already prepared, ambiguous and dependent pairs are excluded. Only the
square bucket can include a received boundary tensor.

The rectangular solve uses its own structural rank bound, the same
balanced forward operation and a dedicated worker. The caller reuses
one edge stream per thread and device to bound retained BLAS workspace.
That stream waits for the producer. The caller drains the worker on
success or failure, records both output tensors on the consuming stream
and only then publishes the cache entry. The extra concurrent workspace can increase
peak allocated memory. The optimization runs only in the existing
opt-in CUDA complex64, batch-one, no-gradient path outside graph capture.

### Replaying projection checks on CUDA

For repeated sharded forward runs, add `--projection-graphs` to the
benchmark with `--streams --buckets --triton`. Set
`FQ_MPS_PROJECTION_GRAPHS=1` to request the same option on the existing
shard stream path. The setting is off by default. Calibrate and replay
placement plans with the same setting. Reports record the request even
when a circuit does not have any eligible splits.

The eigensolver runs eagerly. Only the subsequent balanced factor
construction, residuals, spectral gap, discarded weight and reconstruction
checks are captured. Replay copies the current matrix, energy, Gram
matrix and eigensystem into private storage, clones both factors and
checks the new diagnostics on every call. A rejected split still
uses the strict solver. The first eligible call includes capture cost.

The cache holds up to eight graphs per thread, keyed by device, matrix
shape, retained subspace and orientation. Its storage stays allocated
for the lifetime of the thread. Extra shapes, groups of more than four
matrices and non-default streams use eager checks. No projection graph
runs during external capture, inference mode, gradient recording or
local non-sharded execution. The option trades additional GPU memory
for fewer launches from Python. Measure peak memory in a fresh process
when comparing with an uncached configuration.

### Small contractions on fixed shards

When selecting independent work, each rank scans the global instruction order.
A repeated wire ends the layer even if neither gate touches the current rank.
Local bucket selection and edge overlap can reuse the disjoint prefix found
during that step. The prefix is never cached across forward calls.

A spatial bucket of native CX gates can broadcast one shared operator across
the sites. Parameters, metadata, custom matrices or an explicit first matrix
different from the canonical operator keep the per-gate path. This changes
operator preparation only. Each pair still has its own input tensors and split.

With shard buckets enabled, the forward executor broadcasts each
one-site gate across the left bond. A group of disjoint sites has one
gate per site, with a separate axis for the bond. For ascending adjacent
pairs the cataloged Triton contraction still takes precedence when all
bond dimensions are at least 16 and the implementation matches.
Otherwise the small balanced shard path contracts the middle bond with
a batched matrix multiply, then applies the gate to the two physical
indices in wire order. This also handles rectangular ends of the chain.
The split, cap, numerical checks and boundary exchange are unchanged.
Reversed pairs retain their existing physical-axis permutations.

For sharded chains longer than 256 sites with a configured maximum bond
of 64, the executor disables wide Gram projection even when graph replay
is requested. The direct split costs more but avoids the accumulated
squared-norm discrepancy observed at 512 and 1024 sites. The cutoff is
the last passing size in a doubling sweep, not an error bound for other
circuits. The sharded benchmark records this policy in
`wide_projection_allowed`. Eligibility alone does not imply execution.

### Long-chain accuracy diagnostics

For brickwork cases, add `--balanced-reference` to
`benchmarks.mps_sharded_forward` to compute a second, capped reference
after the timing loop. The CPU calculation applies the original rotations
and adjacent CX gates using NumPy complex128, splits each pair with SVD,
and contracts overlaps on CPU without materializing a statevector.
The sharded state and, when requested, cuQuantum GESVD must each agree
with the capped reference within 1e-4 in squared norm and 1e-5 in
normalized fidelity. The report records `balanced_reference_norm2`,
`balanced_reference_fidelity` and, for GESVD, `metrics.gesvd.balanced`
under `cuquantum_mps`. This isolates solver disagreement along a balanced
truncation trajectory. The separate untruncated reference still measures
physical fidelity. The direct comparison and local checks still apply.

To diagnose a capped comparison offline, run
`python -m benchmarks.mps_balanced_audit report.json` on raw sharded rows
from `--balanced-reference`. It reports separate squared-norm differences
and normalized fidelities against the local and capped references. With
`--check-cuquantum` it also separates the sharded versus GESVD comparison
from GESVD versus the capped reference. An original failure always yields
a nonzero exit status, even when the individual comparisons pass.

For experimental forward runs with shard streams, `--partial-projection`
sets `FQ_MPS_SHARD_PARTIAL_PROJECTION=1`. At cap 64 and 257 through 1024
sites it allows the existing checked projector on the first floor(N/6)
members of an N-pair spatial bucket of 128 by 128 matrices. The other
members, single pairs and structurally reduced caps keep the previous
long-chain policy. This limits the number of pairs that can take the
faster solver. It does not establish an error bound. The option is off
by default. The benchmark reports `partial_projection` for policy
selection, even if no eligible projection succeeds.

To test an equal split, add `--half-projection` to `--partial-projection`
with Triton, shard buckets and streams enabled. All ranks must agree on
`FQ_MPS_HALF_PROJECTION=1`. For 257 through 512 sites at cap 64, the
eligible prefix becomes floor(N/2). An odd extra pair stays on direct
SVD. Buckets with fewer than six pairs remain ineligible. At 513 through
1024 sites the prefix remains floor(N/6). The benchmark reports the
requested flag as `half_projection` and the size-dependent policy as
`half_projection_active`. Neither field counts successful projections.
Keep this experiment out of automatic routing until the local, cuQuantum
and independent capped-reference checks all pass on the target workloads.

Example on eight allocated GPUs from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=8 \
  -m benchmarks.mps_sharded_forward --device cuda --weak --repeats 5 \
  --structural-rank --planned-exchange --weighted --waves --overlap --inward \
  --cost-floor 0.35 --triton --buckets --streams --check-cuquantum \
  --stream-ordered --shard-svd-stats --boundary-buckets --stagger-cuts \
  --projection-graphs --partial-projection --balanced-reference --output mixed8.json
```

### Comparing refinement during fixed forward execution

Use `--compare-refine-projection` in place of case selection for the
fixed four-round comparison. Include `--device cuda --structural-rank
--planned-exchange --triton --buckets --streams --projection-graphs
--check-cuquantum --repeats 5`. Use `--refine-projection` for a direct run.
The `refine_projection` field records the requested policy. The setting
can have no effect if the circuit never reaches eligible shapes.

The fixed shape planner tracks cuts whose two outer widths have both
reached 64 at cap 64. On the first repetition of such a cut, subsequent
local work may use refinement, starting at that global instruction.
Already prepared work keeps its original solver. The threshold avoids
early splits with clustered small singular values. It does not affect
message shapes, ownership, or the order of communication.

### Experimental TLE peer exchange

Run `benchmarks.mps_tle_exchange` only in fresh workers with the FlagTree
0.7.0 Triton distribution, its FlagCX allocator and CUDA peer access.
This experiment uses private FlagTree communicator state and assumes
contiguous groups of 2, 4 or 8 ranks per host on one or two hosts.
A diagnostic provider can pass a dedicated CUDA `receive_stream` to
`_LocalExchange` to overlap planned receives with independent pair work.
The receive waits for the producer, then the producer joins the receive
even when submission or the independent work raises. Local sends and
receives without independent work stay on the current stream.
It has no effect on the default runtime. Use a new result path per run.

For the two-host transport experiment, set `RECEIVE_STREAM=1`,
`RECEIVE_STREAM_FROZEN=1` and `MPS_FLAGCX_BRIDGE=1` together in fresh
workers with cuQuantum on rank zero. Bound the job with an external
timeout because the NCCL watchdog does not cover native FlagCX calls.
Each worker participates in one sharded 1024-site forward per iteration.
Only the two owners of the inter-host cut join the extra communicator.
Collectives always use NCCL.

| Mode | Planned intra-host transfers | Planned inter-host transfers |
| --- | --- | --- |
| overlap | NCCL | NCCL |
| hybrid | TLE | NCCL |
| flagcx | TLE | FlagCX |
| remote_only | NCCL | FlagCX |

Seed 302 follows the table order and 303 reverses it. Pass the eight
rank-zero records to `benchmarks.mps_tle_audit.check_flagcx_bridge`.
Each speedup divides baseline time by candidate time, using the slowest
rank each iteration and the geometric mean of the two seed ratios.
The interaction ratio divides the FlagCX speedup with TLE by its speedup
with local NCCL. A ratio above one indicates a larger relative benefit
with TLE. The audit also accepts older six-block trials and omits
statistics requiring the missing remote_only control.

Set `POLAR_EXCHANGE=1` and install cuQuantum on rank zero to compare
NCCL, TLE remote reads (pull) and TLE remote writes (push) on a 512-site
width-32 exact expansion. This takes precedence over other trial switches.
Each neighbor has its own 64 KiB inbox with the flags between inboxes.
The push kernel writes the remote payload before publishing its epoch.
The receiver acknowledges after copying the local payload. Each direction
uses system-scope release and acquire ordering, with one block per launch.
Two slots allow both neighbors of the center to publish independently.
The experiment checks 32 transfers per protocol per local link before
running seeds 302 and 303 in opposite transport order. Each block has one
warmup and 27 timed forwards. Only the inward canonicalization transfers
cross rank boundaries here, with no independent gates on the receive stream.
Use `benchmarks.mps_tle_audit.check_polar_exchange(rows)` to validate the
six rows and return endpoint counts for the last pass in each block.
Use identical settings on all ranks and a fresh output file.

To compare acknowledgement timing, set `POLAR_EXCHANGE=1`,
`POLAR_EXCHANGE_PIPELINE=1`, `POLAR_EXCHANGE_EARLY=1` and
`POLAR_EXCHANGE_ASYNC=1` in fresh workers (one or two 8-GPU nodes).
This diagnostic uses expansion graphs and packed report reuse on all
three paths. It compares NCCL, synchronous push and deferred push, reversing
the order for the second seed. The deferred sender waits for the last
publication to the same peer before reusing its inbox. It tracks the
last send independently of the bidirectional link epoch. A timeout
aborts the copy. After 96 link checks per edge and after each measurement
block, a barrier and a collective check verify final acknowledgements
outside the timed forwards. Receivers still wait for each payload and
publish acknowledgements in the timed forward.

Repeat in another fresh process group with `POLAR_EXCHANGE_FORECAST=1`
to use the two guarded boundary predictions. Call
`benchmarks.mps_tle_audit.check_async_exchange(rows, forecast=True)`
(or `False` for the control). The audit requires actual prediction counts
including warmup and rejects any trial retry for this matched traffic
comparison. Keep rejected data for diagnosis. This mode cannot certify
scaling. Never compare these times directly with older non-graph runs.

Set `RECEIVE_STREAM=1` for a separate 1024-site experiment with cuQuantum
installed on rank zero. This selects the two-seed trial regardless of
the legacy smoke, order and length switches. Each seed runs NCCL with
and without overlap and fused node-local exchange with overlap. The
second seed reverses the order. Use `check_receive_stream` from
`benchmarks.mps_tle_audit` to verify the link counts and inspect the
number of local receives with independent work in the last forward.
A submission count does not measure concurrent device execution.

Set `RECEIVE_STREAM_FROZEN=1` together with `RECEIVE_STREAM=1` on
every worker to replay the 1024-site width-16 input for seed 302
from the v1 archive and seed 303 from `mps_receive_303.zlib`.
Keep polar exchange disabled. The audit checks every rank against
the appropriate frozen gate bytes, the GESVD comparison, independent
capped accuracy, schedule counters and packed report traffic. It
rejects mixing frozen and generated rows within a paired trial.

```bash
export FLAGCX_USE_HETERO_COMM=1 FLAGCX_MEM_ENABLE=1 FLAGCX_VMM_ENABLE=0
SMOKE=1 RESULT_FILE=tle.json torchrun --standalone --nproc-per-node=8 \
  -m benchmarks.mps_tle_exchange
python - <<'PY'
import json
from pathlib import Path
from benchmarks.mps_tle_audit import compare

print(compare(json.loads(Path("tle.json").read_text())))
PY
```

The smoke test reports message counts and bytes for local and remote
links, then median forward milliseconds for NCCL, staged TLE and fused
TLE. Remove `SMOKE` to collect three brickwork circuits. Call `compare`
on each consecutive group of seven rows. Repeat in fresh workers with
`REVERSE=1` and then `ROTATE=1` to rotate all three paths through the
inner and outer positions of the symmetric comparison. Use the same
settings on every rank. All paths use NCCL across hosts and for collectives.

The staged sender first copies its contiguous complex64 payload to a
registered window, then participates in two rendezvous. The fused sender
copies the payload and signals readiness in one kernel. The receiver
waits for that epoch, reads the remote window and acknowledges completion.
Each link uses a distinct pair of flags per rank. All submissions are
serialized on the current stream, so only one payload window per rank is
needed. The sender must observe the acknowledgement before reusing it.
A failed mapping check, payload mismatch or bounded polling timeout
invalidates the run. The 64 KiB payload limit applies to each transfer.
Only the exchange is fused. Gate computation and factorization remain
separate. This diagnostic does not qualify as scaling or release evidence.

### Optional grouped residual checks

Use `--grouped-residual` with the CUDA sharded forward benchmark to
request `FQ_MPS_GROUPED_RESIDUAL=1`. This groups up to 32 local sites of
the same shape and canonical orientation in one batched Gram product.
It checks every non-center site and still returns the maximum residual.
The path requires disabled gradients, at least four local sites, a single
complex64 state on one CUDA device per rank, physical dimension two and
bond dimensions at most 64. Other shards retain the scalar checks.
The recorded `grouped_residual` field describes the requested policy.
All ranks and all sizes in a scaling series must request the same policy.

### Repeated forward report decoding

For repeated forward calls, add `--reuse-forward-reports` to
`--planned-exchange --fused-report`. The measurement block starts cold,
including its ordinary warmup. Senders still transmit every report, and
receivers still gather fresh metric bits and reconstruct the entire
payload including any overflow. Each receiver compares all payload bytes
with the most recent eligible report from that source. A match saves JSON
or FQR1 decoding. No circuit result, tensor, error budget decision or collective
is reused. A changed payload gets decoded normally.

Each rank retains at most 32 source slots. A slot holds at most 64 KiB of
encoded data plus its private decoded template. Only lists of integer
widths, an integer footprint and flat records qualify. Returned widths,
record lists and individual dictionaries are fresh, including relocated
boundary placeholders. The scope releases its slots on normal or exceptional
exit. `rank_ownership` records `report_decoder_calls` and
`report_decoder_hits`, including the warmup. A run without the optimization
reports zero for both. The single-rank fast path has no peer reports.

For a CPU smoke test with two workers, run

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.mps_sharded_forward \
  --device cpu --cases ghz-64-1-2-302 brickwork-32-14-16-302 \
  --planned-exchange --fused-report --reuse-forward-reports \
  --repeats 4 --output reports.json
```

Check `passed` on each row and expect ten decode calls per worker.
Eight hits are possible when the payloads repeat exactly. A positive hit
count alone does not establish faster execution or lower tail latency.

### Packed scalar reports for changing parameters

Use `--planned-exchange --fused-report --packed-forward-reports` to
measure serialization with fresh values on every forward. Add
`--reuse-forward-reports` to compare complete packets before decoding.
FQR1 and JSON fallback rows can alternate in the same slot. A change of
format always misses the cache. Use the same code version
on every worker. The default encoding remains JSON.

The private FQR1 packet uses little-endian integers and binary64 diagnostic
values. Each source can fall back independently to JSON for an unknown
method, additional field, placeholder or unsupported value. Receivers
reconstruct new lists and dictionaries for every packet. Metric bits, the
shared prefix capacity and the overflow collective use the usual fused
report protocol. No numerical approximation or solver change is involved.

For a distributed run each worker's `packed_rows` plus
`json_fallback_rows` equals the repeat count plus one warmup. Its
`packed_decodes` counts all received FQR1 rows, including cache hits, and
equals the sum of `packed_rows` across workers. The decoder hit count
includes both FQR1 and JSON fallback hits.
`report_payload_bytes` counts local serialized data before padding.
`report_collective_input_bytes` includes metrics, lengths, padding and
overflow submitted by that worker. Both counters include warmup and cover
only the fused report. Measure hardware traffic separately. Smaller
serialized reports can occupy exactly the same collective buffers.

### Reusing a fixed forward schedule

For repeated single-circuit measurements pass `--planned-exchange
--reuse-forward-schedule` to `benchmarks.mps_sharded_forward`. The private
`_reuse_forward_schedule()` scope keeps one rank-local shape plan, including
the local instruction indices and remote boundary count. It is independent
of report packing. Scope exit drops the plan even if execution fails.

The first execution in a block builds the plan during the ordinary warmup.
Every subsequent call validates the IR and checks wire order, ownership,
rank, batch, bond cap, sweep center and direction, rightmost solver,
expansion, structural rank, refinement and split policy. Only single-site
operations and native adjacent CX or CZ gates with empty pair parameters
and metadata are eligible. The two controlled gates share a shape rule.
Changing gates still changes the executed matrices. Unsupported topology,
dynamic ownership, compilation, gradient recording, nonzero cutoff,
more than 65,536 instructions or more than 16,384 sites use normal planning.

By default the scope retains no IR, matrix, numerical state, truncation decision or
communication result. Each iteration allocates a fresh product state,
performs all updates and exchanges, and computes current metrics. For a
fixed supported block expect one `schedule_builds` and one `schedule_hits`
per timed sample on each rank. Two zero counters indicate fallback. The
strong scaling auditor rejects different modes across sizes and inconsistent
counts across workers. Use identical settings for the single-rank baseline.

For repeated product-state forwards with exact CX/CZ expansion, opt in
with `--expansion-graphs --expansion-buckets --reuse-forward-schedule`
and the corresponding prerequisites. Direct callers use
`FQ_MPS_EXPANSION_GRAPHS=1` inside the schedule scope. Each owner groups
sites by ordered one-site and controlled endpoint operations. Both branch
axes and control direction are part of the program. A graph captures the
whole local gate stage without any communication. A changed controlled
opcode falls back even when the shape plan still matches.

This mode keeps one CUDA graph with private input and output buffers per
schedule. Every call supplies fresh product sites and fresh stacked 2-by-2
matrices, replays all gates and copies outputs before reuse. The graph is
released when the schedule changes or the scope ends. Only materialized
complex64 single-site matrices on the default CUDA stream are supported.
The graph requires at least one such gate. More than 1,024 sites, 16,384
local instructions, 12 distinct programs or 512 total steps across distinct
programs retain ordinary execution. Check each rank's `expansion_replays`
counter including warmup. Zero indicates fallback. Compare identical modes
at every size, including one rank, and report the capture cost separately
when measuring cold latency.
