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
live in `simulation/mps/canonicalization.py`.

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

## Capped A800 forward execution

On NVIDIA A800 under `torch.no_grad()`, the distributed executor selects
the existing automatic SVD driver for one complex64 sample with a bond
cap of 64, zero cutoff, no global error budget and the default truncation
gradient policy. Eligible truncated splits use FP64 Gram eigendecomposition.
The projection can change rounding and the selected basis at a degenerate
cut. The solver selection applies only to truncated splits. Inference
mode and CUDA graph capture retain their previous solver selection.

An explicit workspace policy or `FQ_MPS_SVD_DRIVER` takes precedence.
Set `FQ_MPS_AUTO=0` to retain the previous default solver, or choose
`FQ_MPS_SVD_DRIVER=gesvd` explicitly. No training switches are enabled.

## Canonical truncation for ordered inference

Use the same options on every rank in an initialized process group.

```python
with torch.no_grad():
    result = execute_torch_distributed_mps_forward(
        circuit, device=device, max_bond=16, canonical_truncation=True
    )
```

This opt-in changes the approximation. It accepts the built-in RX, RY, RZ,
RXX, RYY and RZZ gates with real angles, adjacent pairs, zero cutoff,
a positive bond cap, the standard point-to-point transport and the default
ordered execution settings. Gradient recording, projected training and
compiled site buckets are unsupported. Existing training and replay use the
original policy. The cap remains a user choice, with no fidelity guarantee.

The planner tracks the interval between the left and right isometries.
Before a potentially truncating split, it moves only the necessary transfer
matrices to the active pair. The final sweep reuses the aligned regions.
The result reports the global count of extra site alignments in `alignment_steps`
and local traffic in `alignment_messages` and `alignment_bytes`. These
messages and bytes are included in the communication totals. Extra QR
and transfers may increase latency, particularly at small bond dimensions.

Before the first possible truncation the canonical path can apply a
two-term Pauli rotation independently on both owners when doubling the
old bond gives the predicted thin QR width. For the alternating layers
described below, the doubled bond may also be smaller. Its record uses
`pauli_product`. Both sites remain in the interval that needs alignment.
An explicit workspace budget disables this shortcut. After alignment a
local split may overlap receipt of the next boundary site if the center
is already at that boundary and no transfer or migration can intervene.

### Automatic choices inside canonical inference

For a single sample with at least two complete adjacent sweeps and a
potentially truncating cap, the default rebalance threshold starts from
equal site counts through cap 32. For larger caps, if the planner predicts a
migration, the executor starts from the proposed destination partition.
Before allocating the zero state, it can shift interior boundaries among
cuts with identical bond growth to reduce the largest final shard.
At caps 128 and 256 it also compares a symmetric layout when four ranks
share four full-width sites or eight ranks share six. Each outer rank
owns one tapered end, and the remaining ranks divide the full-width
sites equally. This can increase traffic on eight ranks. A new layout
must strictly reduce the predicted largest shard.
This estimates persistent site storage only. Temporary solver buffers and
elapsed time depend on the gate sequence. Both shortcuts avoid migration
and report `stationary_canonical_sweeps`. Each sweep may run in
either direction. One-site rotations between cuts are allowed.
No cap is raised or chosen for the caller.

For a single canonical sample with zero cutoff, the executor can select
`independent_canonical_sweeps` for an independent prefix followed by a
connected sweep. An untouched bond has dimension one. Before two blocks
first interact, each can keep its own canonical center. A block can span
ranks, and a rank can contain several blocks. The planner requires at
least two potentially truncating blocks and two reporting ranks. Gates
and projections within a block keep their input order.

At the first joining gate after the prefix the unresolved interval
expands to the entire chain. The next projection aligns both environments,
including the norms of blocks away from that gate. Only prefix records
need rescaling. The executor replays their discarded weights and singular
value gaps in gate order using the other blocks' norms. These diagnostics
are subject to roundoff. A global error budget disables independent
sweeps. A nondefault finite rebalance threshold or explicit workspace
budget retains the original planner for both shortcuts.

When ownership stays fixed, the executor may batch up to 256 local scalar
two-site rotations on the rank responsible for the split. The result reports
`bounded_pair_rotations` when this occurs. Parameters are read on each call.
ZZ phases act directly on the contracted pair. Internal alignment needs only
isometries, so it can omit diagonal phase normalization in QR. The requested
final-center sweep retains its usual QR convention. Compare physical
observables or overlaps when evaluating this path. Individual tensor entries
depend on the gauge, and ties at a truncation boundary can affect the selected
subspace.

In complete single-sample rotation sweeps with canonical truncation,
a descending step can leave the singular weights on the left site and
a right isometry on the right site. The next pair then contains the
center, avoiding a QR and, at shard boundaries, a transfer. Both owners
infer the direction from the ordered bond indices. Gate and truncation
order are unchanged. This applies with the default rebalance threshold,
no explicit workspace policy and no global error budget. Ascending
steps retain the usual right-weighted split.

For complete single-sample canonical sweeps at caps of at least 64, the
executor can split exact pairs with an identity on the smaller axis.
A left identity carries the weights to the right. A right identity keeps
them on the left when the pair starts at or beyond the right edge of the
unresolved interval. This preserves the right-isometric suffix and avoids
realigning it before the next projection. Records identify these splits as
`identity_left_gauge` or `identity_right_gauge`. Nondefault rebalance
thresholds and explicit workspace budgets disable these shortcuts.

At an eligible boundary, the owner of the identity sends its input site
once and constructs the identity locally. The peer contracts the gate
and keeps the weighted site. The left owner still reports the split.
For a left identity this reverses the usual transfer direction, so the
executor suppresses prefetch of the right site.

At a truncating boundary, the right owner can advance exact gates while
waiting for the projected site in an ascending sweep. In a descending
sweep the left owner can advance them before receiving the right input.
The scan can cross a pending projection when the current bond is already
at the cap and twice the smaller outer dimension exceeds the cap. This
includes intermediate caps such as 96. The projection and its first exact
neighbor stay in order. Later same-axis rotations commute with that
neighbor and preserve the isometry of the exterior. An axis change
within the exact tail, another owner or an incompatible shape stops the
scan. No extra messages are needed.

### Single-sample center projections

For ascending full canonical sweeps on two equal contiguous shards, the
center may be the only cut that can exceed the cap. The executor uses
identity gauges on square flanks, transferring their weights toward the
center without a QR rotation. This requires the default rebalance threshold,
no explicit workspace policy and no global error budget.

| Qubits | Cap | Gloo | NCCL |
|---:|---:|---|---|
| 16 | 128 | Square gauges and eligible sectors | Square gauges only |
| 18 | 256 | Square gauges and eligible sectors | Square gauges and eligible sectors |
| 20 | 512 | Square gauges and eligible sectors | Square gauges and eligible sectors |
| 22 | 1024 | Parity-preserving sweeps only | Square gauges and eligible sectors |

Entries with sector support also cover complete descending sweeps and
sweeps that switch direction between layers. The executor reserves the
balanced partition before planning migrations, keeping the only
potentially truncating cut at the rank boundary. The additional routing
requires parity preservation. Dense reverse sweeps keep their usual
partition planner.

A circuit made entirely of built-in RZ, RXX, RYY and RZZ rotations
preserves computational parity from the zero state. For a candidate
projection the left owner groups the pair matrix by Hamming parity and
checks **both** off-diagonal blocks for exact zeros. A nonzero entry
selects the ordinary full-matrix split on both ranks. No tolerance is
used to discard matrix entries.

The left owner factors the even block and sends the odd block to the
right owner. When the center moves left, both owners factor the transpose
of their block. Transposing the factors back puts the singular weights
on the left and orthonormal rows on the right. A declined split uses the
same orientation. Both exchange spectra and complementary factors. A stable
descending sort selects the globally largest singular values across both
blocks, with even values first on exact ties. The discarded weight and
gap refer to this same global cutoff. Degenerate cutoffs may select a
different optimal subspace from a full solve. This path uses six messages
per shared projection, including two small control transfers. It can
increase traffic even when peak solver memory and latency fall.

Inspect `parity_boundary_splits` in the forward summary. An explicit
`FactorizationWorkspacePolicy` retains the earlier unpartitioned solver.
On the measured A100, the cap-1024 sector path can use FP64 Gram for
each 1024 × 1024 block. If a sector check fails, the full matrix
still follows the general automatic size limit.

For ascending dense 22-qubit sweeps at cap 1024 on two NCCL ranks, the
A100-SXM4-40GB policy requests FP64 Gram projection directly for the
2048 × 2048 center. The left owner solves the entire matrix while the
right owner can advance independent tail gates. The two site transfers
and the global cutoff are unchanged. This uses more memory than direct
SVD. The promoted pair is released before the eigensolve and rebuilt
for the right projection. An explicit workspace policy bypasses this
specialization. Other shapes retain the general automatic size limit.

#### Reverse and alternating parity sweeps

Two A100-SXM4-40GB GPUs, complex64, 24 layers, batch one, seed 407.
The [probe](https://github.com/flagos-ai/FlagQuantum/blob/231f7ae4f35229fbf0e7d0c11b60cfa916cf0952/tests/distributed/mps_auto_gpu.py)
uses RZ and RXX/RYY with selected RZZ gates. Timings are medians of four
synchronized maximum-rank samples after two warmups, reversing mode order
on alternate runs. The [first job](https://github.com/flagos-ai/FlagQuantum/actions/runs/52688853885)
finished five cases before the 180-second timeout. The
[last case](https://github.com/flagos-ai/FlagQuantum/actions/runs/52689744996)
ran separately. Prior uses the earlier reverse policy. Balanced keeps
the new placement and gauges but solves the full matrix. Peak allocation
is the maximum over both ranks.

Sites/cap | Order | Prior ms | Balanced ms | Parallel ms | Prior/parallel | Peak MiB prior/parallel
---|---|---:|---:|---:|---:|---:
18/256 | Descending | 264.18 | 205.00 | 161.02 | 1.64× | 42.7/20.2
18/256 | Alternate | 218.29 | 226.57 | 183.24 | 1.19× | 45.7/21.7
20/512 | Descending | 489.73 | 386.86 | 232.92 | 2.10× | 141.8/53.3
20/512 | Alternate | 442.63 | 402.14 | 255.08 | 1.74× | 149.8/59.3
22/1024 | Descending | 5503.92 | 5439.44 | 484.90 | 11.35× | 309.5/181.8
22/1024 | Alternate | 5545.64 | 5651.68 | 514.26 | 10.78× | 341.5/205.8

Normalized infidelity versus the prior result stayed below 2e-10.
The 1024 comparison includes a solver change from direct SVD to FP64
Gram on smaller blocks. Both modes use two GPUs. Only the center cut
can truncate, and the balanced placement increases traffic on alternating
sweeps. At 20 sites, reported traffic summed across ranks rose from
68.0 to 304.2 MiB on the alternating case.

### Batched boundary truncation

With two Gloo or NCCL ranks, a complete canonical sweep can share
truncating boundary gates across both owners. This applies to batches
of 2 or 4 at caps 128, 256 and 512 with the default rebalance threshold,
no global error budget and no explicit factorization policy. Each owner
sends half its samples, performs full decompositions for the other half
and returns the peer's updated sites. The site partition and sample order
stay unchanged. Within this batched path, each sample stays on one device during its solve.

For complete alternating layers, one or two ranks also use the compact
Pauli prefix at the same batch sizes and caps under the same defaults.
The schedule keeps site ownership fixed and retains the input projection
order. Only a two-rank run with exactly one potentially truncating cut
shares the boundary solve (16 sites at cap 128, 18 at 256, 20 at 512).
On longer alternating chains the boundary owner solves all samples.
The single-sample lookahead and directional split policies stay disabled
for these batches.

The left owner records the largest discarded weight and the smallest
singular-value gap across the batch. If a solver fallback makes the two
drivers differ, the record omits the driver. The return exchange includes
three float64 values for these diagnostics and the driver index.
Each shared projection uses five messages across two exchanges.
Check `shared_boundary_splits` in the forward summary for the number of
shared projections. To compare against one owner factoring the batch,
supply an explicit `FactorizationWorkspacePolicy` with the same driver.

### Automatic Gram selection

On NVIDIA A100-SXM4-40GB, complete single-sample sweeps can automatically
use the FP64 Gram eigensolver at caps 8, 16, 32, 64, 128, 256 and 512.
A singleton NCCL group also covers caps 96, 160 and 192 from 24 sites.
On 2, 4 or 8 NCCL ranks with at least 24 sites, the same single-sample
A100 policy also covers multiples of 32 from 96 through 1024. On two
NCCL ranks this range also applies to shorter sweeps when
`sites > 2 * max_bond.bit_length()`. Each side of a potentially
truncating cut must have at least `max_bond.bit_length()` qubits.
One additional site permits a second such cut. Each pair
matrix has at most twice the cap on each axis, regardless of chain length.
Above cap 512 the executor explicitly selects FP64 Gram for these sweeps.
This can increase peak solver memory. A rejected or failed solve keeps the
direct SVD fallback. Projections remain ordered. Compare the same solver policy across
rank counts to measure scaling.

[Two A100s](https://github.com/flagos-ai/FlagQuantum/actions/runs/52691365697/job/163068858422),
complex64, one canonical sample, seed 407. The
[probe](https://github.com/flagos-ai/FlagQuantum/blob/e3d08a558954d0722ed5b21e3ca00d5b1a154751/tests/distributed/mps_auto_gpu.py)
uses RX and RY followed by RZZ on every adjacent cut. Each latency is
the median of four synchronized maximum-rank samples after two warmups,
alternating mode order. Prior uses the earlier solver and tail scan.
Driver changes only solver selection. The last case already had the
same solver. Cuts count distinct bonds that underwent truncation.

Sites/layers/cap | Order | Cuts | Prior ms | Driver ms | New ms | Prior/new | Extra peak MiB
---|---|---:|---:|---:|---:|---:|---:
15/12/96 | descending | 2 | 184.93 | 90.07 | 86.77 | 2.131× | 1.70
19/13/320 | descending | 2 | 600.90 | 176.75 | 173.14 | 3.471× | 8.00
21/13/640 | ascending | 2 | 1102.55 | 287.71 | 285.09 | 3.867× | 36.63
22/13/768 | alternate | 3 | 1910.70 | 449.28 | 445.29 | 4.291× | 127.12
23/13/1024 | descending | 2 | 2150.70 | 709.68 | 705.55 | 3.048× | 162.28
32/10/128 | descending | 17 | 281.32 | 281.49 | 277.87 | 1.012× | 0.38

Normalized infidelity versus the prior pair stayed below 6e-11. No
Gram fallback occurred in the diagnostic passes. Message and byte counts
were unchanged. The extended scan alone gave 1.006–1.038× at fixed
solver policy. The larger gains include solver selection. All three
modes use two GPUs. Two-process Gloo timings were mixed, including a
0.7% slowdown at 16 sites and cap 96.

### Checked block alignment

On this A100, complete single-sample canonical sweeps can batch the
alignment between projections. Each rank uses ordinary QR on its first
long pass. Later passes group consecutive local sites with both bonds
at the cap. Each batch needs at least six sites. Limits bound input
storage to 8 MiB per batch, excluding workspace and validation buffers.

Cap | 32 | 64 | 96 | 128 | 160 | 192 | 256
---|---:|---:|---:|---:|---:|---:|---:
Maximum sites | 32 | 32 | 24 | 16 | 12 | 10 | 8

The planner scans each contiguous run once and reserves six sites for
each remaining batch where possible. At cap 128, a run of 17 sites
uses blocks of 11 and 6, avoiding a final single-site QR. Each rank
absorbs its incoming transfer, propagates the Gram matrices in complex128
and batches the Cholesky and triangular solves within a block.
The executor checks finiteness, orthogonality and rounded reconstruction
before replacing any site. A failed check leaves the original segment
available for sequential QR. The last site sends the usual transfer to
the next owner when the segment reaches a shard boundary.

These batches use extra device memory. An explicit workspace policy,
global error budget, nondefault rebalance threshold or a setting for
`FQ_MPS_CHAIN_QR`, `FQ_MPS_AUTO` or `FQ_MPS_SVD_DRIVER` keeps the original
alignment path. Once a rank has selected a segment width, the final
sweep to the requested center reuses it in either direction. Each rank
absorbs its incoming transfer before solving the local segment. No extra
boundary messages are needed. Ineligible runs keep the existing final
sweep policy.

[Two A100-SXM4-40GB GPUs](https://github.com/flagos-ai/FlagQuantum/actions/runs/52694562954/job/163079629769),
complex64, seed 407. The [probe](https://github.com/flagos-ai/FlagQuantum/blob/c308786cba51afb15df7ee3c3c5596298b5e85e8/tests/distributed/mps_auto_gpu.py)
runs RX and RY at every site followed by RZZ on each adjacent pair.
The table reports medians of four alternating synchronized maximum-rank
times after warmup. Prior uses the original widths and greedy blocks.
Single uses the new policy in a singleton group. The three modes used
equal FP64 Gram projection counts with zero solver fallbacks in the
diagnostic passes. Gain compares the two pair times. Peak change is
the difference in maximum rank allocation.

Sites/layers/cap | Direction | Single ms | Prior pair ms | New pair ms | Gain | Single/pair | Δ peak MiB
---|---|---:|---:|---:|---:|---:|---:
64/9/32 | ascending | 476.26 | 378.14 | 361.09 | 1.047× | 1.319× | +2.67
64/10/96 | descending | 932.36 | 880.58 | 813.37 | 1.083× | 1.146× | +27.83
48/11/160 | ascending | 832.12 | 842.58 | 779.49 | 1.081× | 1.068× | +27.08
48/11/192 | descending | 972.55 | 1028.89 | 919.02 | 1.120× | 1.058× | +40.09
40/11/256 | ascending | 733.75 | 740.01 | 695.46 | 1.064× | 1.055× | +59.01
54/10/128 | ascending | 624.97 | 578.45 | 576.73 | 1.003× | 1.084× | -5.62
128/8/64 | ascending | 978.25 | 817.80 | 819.81 | 0.998× | 1.193× | 0.00

The 128-site control accepted the same 114 sites in both modes and ran
0.2% slower. At 54 sites, rebalancing increased accepted sites from
64 to 76. Normalized infidelity versus the prior distributed result stayed
below 4e-11. Message counts and transferred bytes were unchanged on
each rank. The algorithm parallelizes local solves within a block.
Consecutive projections still depend on prior truncations.

### Gram solver details

At caps 8 and 16 the executor requests FP64 Gram directly because the
pair matrices fall below the general automatic selection threshold.
At caps 32 and 64 on PyTorch 2.13.0+cu126, the left Gram solve for a
single 64×64 or 128×128 matrix uses a two-entry broadcast batch to
select the faster batched backend. Only the first result is used.
This costs extra temporary memory. Other shapes keep the ordinary solve.

Shared boundary sweeps at caps 128, 256 and 512 on this A100 also
qualify for automatic FP64 Gram projection. Wide complex CUDA batches
with a smaller matrix dimension of at least 256 run FP64 Gram projection
one matrix at a time on each device. In tests, a batched solve returned
finite results but failed to preserve orthogonality for later samples.
The two owners still execute their assigned samples concurrently.

Use complex64 under `torch.no_grad()` with the
default rebalance threshold, no global error budget and no explicit
factorization policy. Compilation, graph capture and `torch.inference_mode()`
retain their existing paths. Explicit `FQ_MPS_AUTO` and `FQ_MPS_SVD_DRIVER`
settings take precedence.

The projection uses the leading eigenvectors of the smaller Gram matrix.
Squaring singular values reduces resolution in the tail. Tiny gaps and
discarded weights can round to zero even when the state overlap is close to
one. Set `FQ_MPS_SVD_DRIVER=gesvd` for direct SVD when those diagnostics
matter. Check `svd_driver` on SVD truncation records for the selected path.

## Disjoint two-site layers

### Local truncation

For brickwork circuits, list the pairs within each even or odd layer in
ascending or descending order. Either wire orientation works. With at least
eight sites per rank on average, a boundary owner can compute up to 128
following local pairs before waiting for its peer. The scan stops at the
first gap, overlapping gate, one-site operation or shard edge. It starts
only after any planned migration. Each split reads just its two sites and
the executor consumes its diagnostics in the original order.

This path runs automatically under no-grad for a single sample with built-in
rotations, a binding bond cap, zero cutoff, the default rebalance threshold
and standard Gloo or NCCL transport. Explicit workspace policies and global
error budgets disable it. Canonical truncation keeps its own alignment
schedule because a projection can depend on the rest of the chain.

For local truncation on Gloo, a shape bucket split across ranks can leave
one site on a rank. Its rotation now uses the packed contraction layout
when a remote site has matching bonds and gate sequence and capacity allows.
The rank derives this from the existing bond table without communication.
This reduces partition-dependent roundoff that can change later retained
subspaces. Local truncation remains gauge dependent. Use
`canonical_truncation=True` when the global Schmidt spectrum matters.

[Two A100s](https://github.com/flagos-ai/FlagQuantum/actions/runs/52679827127/job/163031170114),
complex64, local truncation. Each sample times the slowest rank through
forward completion. The table reports medians of four samples per mode
after warmup, alternating mode order. The [probe](https://github.com/flagos-ai/FlagQuantum/blob/a3de0e1a20893f335a8b9311fbd6e3bb5eeac55e/tests/distributed/mps_auto_gpu.py)
uses RX and RY on every site followed by alternating even and odd RZZ layers.
The two-rank control disables only the disjoint lookahead.

Sites/depth/cap | Direction | Single ms | Pair before ms | Pair after ms
---|---|---:|---:|---:
32/16/32 | Ascending | 803.73 | 462.33 | 434.77
64/16/64 | Ascending | 3078.36 | 1749.75 | 1638.01
64/16/64 | Descending | 3079.25 | 1774.12 | 1634.36
32/18/128 | Ascending | 2291.15 | 1348.01 | 1273.13

The two-rank runs produced identical tensors, truncation records, message
counts and byte counts with lookahead enabled and disabled. These comparisons
measure agreement at the same cap. They do not quantify truncation error
against an exact state.


### Canonical truncation on alternating layers

Pass `canonical_truncation=True` under `torch.no_grad()` with a binding
bond cap and the default scheduling, workspace and error settings.
For a single sample on at least eight sites, the executor recognizes
four or more complete layers of built-in nearest-neighbor rotations
alternating between even and odd cuts. Either parity can start. Within
each layer, list all its cuts in ascending or descending order. Wire
order inside each pair is independent of traversal direction. One-site
rotations can separate the cuts.

The plan uses `stationary_canonical_sweeps` and the existing estimate of
final shard storage. It keeps the center on the left during descending
projections and reuses the checked alignment and exact-gauge paths.
The estimate does not guarantee a smaller peak working set. Changing
the partition can also change the rank-major order of split diagnostics.

A Pauli rotation is a sum of two product operators. For an incoming
bond D and outer bonds L and R, the exact width is bounded by
`2 * min(D, L, R)`. When doubling D attains this bound and fits the cap,
the owners expand their own sites without exchanging a pair. All ranks
use the same width for later alignment and transport. At the first cut
where the bound exceeds the cap, ordered splitting resumes for the rest
of the circuit. This can change bond dimensions, gauges and split
records. The prefix itself discards no weight.

With at least eight sites per rank on average, a boundary owner may
advance disjoint local pairs before waiting for its peer. For outer
bond dimensions L and R the thin split must fit the cap, so
`2 * min(L, R) <= max_bond`. A stride of two leaves both outer dimensions
unchanged. The ordinary scan stops before a product expansion or a
possible projection. Either identity orientation can be computed early
when the choice depends only on those dimensions.

On NCCL at a projected cut with a cap of at least 64, the scan can skip pending
projections and advance exact pairs farther along the same layer. The
right owner can do this after sending its boundary tensor. In reverse
order the left owner can work before receiving the boundary tensor.
At the first local cut, work can also precede an incoming gauge if the
opposite exterior is already aligned. Each advanced pair must retain its
internal bond and preserve the exterior isometry (right for ascending,
left for descending). The scan examines at most 128 following gates and
stops at a product expansion, a stride change or the shard edge. Center
updates, projections and split records remain in circuit order.
At high entanglement most pairs require projection, limiting parallelism.

[Two A100s](https://github.com/flagos-ai/FlagQuantum/actions/runs/52681419993/job/163036348727),
complex64, canonical truncation. The [probe](https://github.com/flagos-ai/FlagQuantum/blob/95baa11df45ec360d733e9d302c1f80215ce5b22/tests/distributed/mps_auto_gpu.py)
uses the timing protocol above. The control disables recognition of
alternating layers. This measures the complete policy, including solver
selection, alignment, placement and overlap. The single GPU uses the new
policy. The alternating direction case reverses the odd layers.

Sites/depth/cap | Direction | Single ms | Pair before ms | Pair after ms | Exact pairs advanced | Alignment steps saved
---|---|---:|---:|---:|---:|---:
32/16/32 | Ascending | 287.99 | 772.31 | 268.32 | 14 | 0
64/16/64 | Ascending | 1090.01 | 3164.08 | 929.99 | 42 | 54
64/16/64 | Descending | 1110.52 | 3378.85 | 981.36 | 45 | 299
32/18/128 | Ascending | 578.06 | 2215.32 | 522.10 | 18 | 70
32/16/64 | Alternating | 361.25 | 1168.72 | 363.95 | 21 | 74

Compared with the prior pair, normalized infidelity stayed below 3.7e-10
and the change in total discarded weight stayed below 2.5e-6. Maximum
rank peak allocation increased by up to 20.1 MiB. Scaling from one GPU
to two ranged from 0.993× to 1.172×. The largest gain over the previous
pair therefore does not imply comparable scaling across devices.


### Reducing edge alignment in canonical layers

During internal alignment, a site with a square unfolding can leave an
identity and pass the entire matrix to its neighbor. In a left sweep this
requires `2 * L == R`, and in a right sweep it requires `L == 2 * R`.
This replaces a QR with an exact factorization. A completed batched segment
already includes its transfer and takes precedence. The requested final
center still uses the existing phase convention.

An exact two-site rotation inside a left-isometric prefix preserves its
orthonormal columns. Factoring out the left isometry therefore leaves the
right site left-isometric too. The next projection can reuse that prefix.
On the other edge, a right identity at the end of the unresolved interval
extends the right-isometric suffix by one site. Product expansions keep
both sites unresolved.

For no-grad complex64 and complex128 CPU SVDs with at least 128 singular values, the
executor compares the Frobenius norm of each input with the norm of its
full spectrum before truncation. A relative mismatch above 1e-4 in finite
norms triggers one complex128 retry for the affected matrices. For inputs
already in complex128 the retry factors the adjoint and swaps the factors
back to change the reduction order without reducing precision. The retry
must reconstruct the input within 1e-10 relative error. This detects a
finite but incorrect CPU spectrum observed at a 256 by 256 split. Norm
agreement alone cannot certify the singular vectors. The check does
not run on accelerators.

[Two A100s](https://github.com/flagos-ai/FlagQuantum/actions/runs/52683018244/job/163044443347),
complex64. This [comparison](https://github.com/flagos-ai/FlagQuantum/blob/f1ece9f9afd305cb7fd80dabf8b14a422df2307b/tests/distributed/mps_auto_gpu.py)
uses the same canonical layers and timing protocol as above. Both modes
use the alternating-layer schedule. The control disables the square
gauges and associated interval updates. A skipped step means no transfer
is needed. A square step still transfers the matrix but avoids a QR.

Sites/cap | Direction | Single ms | Pair before ms | Pair after ms | Steps skipped | Square steps
---|---|---:|---:|---:|---:|---:
32/32 | Ascending | 267.25 | 262.96 | 256.90 | 42 | 61
64/64 | Ascending | 1075.72 | 918.68 | 932.22 | 53 | 28
64/64 | Descending | 1087.44 | 968.81 | 949.38 | 52 | 28
32/128 | Ascending | 550.06 | 522.16 | 516.64 | 69 | 11
32/64 | Alternate | 346.52 | 359.68 | 349.33 | 28 | 12

The comparison includes a 1.5% slowdown on the 64-site ascending case.
The number of inter-rank messages and bytes was unchanged on this pair.
Normalized infidelity relative to the prior pair remained below 8e-11.
Maximum rank peak allocation rose by at most 0.13 MiB.

### Overlap across projected brickwork cuts

[Two A100s](https://github.com/flagos-ai/FlagQuantum/actions/runs/52687588585/job/163056540512),
complex64, same timing protocol. The [probe](https://github.com/flagos-ai/FlagQuantum/blob/dc86680d11e46544431d35327cec2c501faa8acd/tests/distributed/mps_auto_gpu.py)
disables only the new lookahead across projections in the control.
The last two columns count exact pairs advanced at a boundary and before
an incoming gauge, respectively, in a separate diagnostic pass.

Sites/depth/cap | Direction | Single ms | Pair before ms | Pair after ms | Boundary | Gauge
---|---|---:|---:|---:|---:|---:
32/16/64 | Ascending | 375.16 | 387.94 | 384.77 | 15 | 15
64/16/64 | Ascending | 1090.53 | 949.13 | 941.48 | 15 | 15
64/16/64 | Descending | 1092.40 | 959.85 | 955.84 | 15 | 15
32/18/128 | Ascending | 552.59 | 516.23 | 508.93 | 18 | 20
32/16/64 | Alternate | 348.92 | 353.70 | 349.52 | 15 | 15

Pair medians fell by 0.4–1.4%, small enough to warrant repeat measurements.
Both 32-site cases at cap 64 remained slower than a single GPU.
Distributed tensors and ordered truncation records matched exactly.
Message and byte counts were unchanged. Peak rank allocation rose by up
to 0.50 MiB. Gloo keeps the previous schedule because results varied,
including a 5% slowdown on four CPU processes at 64 sites descending.

### Compact exact prefix on alternating layers

[Two A100s](https://github.com/flagos-ai/FlagQuantum/actions/runs/52697450308/job/163088824612),
complex64, seed 407, RX/RY/RZZ. The [probe](https://github.com/flagos-ai/FlagQuantum/blob/7950aa93c8aa2451bf4d8084509693ad90867607/tests/distributed/mps_auto_gpu.py)
disables compact planning only for the pair control. One GPU uses the
new plan in a singleton group. Medians of four synchronized slowest-rank
forward calls after warmup, alternating order, include preparation from
IR and final canonicalization. Validation gather is outside timing.

Sites/depth/cap | Order | One ms | Pair before ms | Pair after ms | Before/after | One/pair | SVD before/after
---|---|---:|---:|---:|---:|---:|---:
32/16/32 | ascending | 155.08 | 266.48 | 152.72 | 1.745× | 1.015× | 116/63
64/16/64 | ascending | 416.43 | 941.44 | 411.04 | 2.290× | 1.013× | 255/102
64/16/64 | descending | 425.20 | 955.40 | 421.88 | 2.265× | 1.008× | 255/102
32/18/128 | ascending | 215.76 | 514.32 | 213.04 | 2.414× | 1.013× | 94/34
32/16/64 | alternate | 173.30 | 351.12 | 168.56 | 2.083× | 1.028× | 95/38
128/14/64 | ascending | 498.43 | 1867.76 | 489.31 | 3.817× | 1.019× | 460/115
32/10/32 | ascending | 33.06 | 133.57 | 27.64 | 4.833× | 1.196× | 53/0

The last circuit avoided all SVDs. For the other six, the new pair
was within 3% of the new singleton. Most of the speedup came from
doing less work on both. Normalized infidelity against the previous
pair at the same cap was below 1.3e-10. The sum of discarded weights
changed by less than 1e-6. These comparisons do not bound the error
against uncapped simulation.

### Batch scaling on alternating layers

[Two A100s](https://github.com/flagos-ai/FlagQuantum/actions/runs/52700266416/job/163100633155)
with [matched solver policies](https://github.com/flagos-ai/FlagQuantum/blob/9d652399872ca3673cb2183256231a884e064413/tests/distributed/mps_auto_gpu.py).
Seed 407, complex64, RX/RY/RZZ with distinct RX and RZZ angles per
sample. Medians of four synchronized maximum-rank calls from IR through
canonicalization after two warmups, reversing order each round. Validation
gather and overlap are outside timing. One uses a singleton subgroup.
The serial pair uses one owner for all samples of each boundary solve.

Sites/depth/cap | Batch | One ms | Serial pair ms | Default pair ms | One/pair | Shared cuts
---|---:|---:|---:|---:|---:|---:
16/20/128 | 2 | 181.06 | 118.93 | 106.92 | 1.693× | 3
16/20/128 | 4 | 255.37 | 171.98 | 148.31 | 1.722× | 3
18/22/256 | 2 | 283.67 | 188.13 | 161.92 | 1.752× | 3
18/22/256 | 4 | 476.46 | 298.49 | 249.41 | 1.910× | 3
20/24/512 | 2 | 540.44 | 354.96 | 294.55 | 1.835× | 3
32/18/128 | 2 | 572.80 | 491.39 | 490.02 | 1.169× | 0

For the first five cases, distributing samples across the boundary
owners gave 1.11–1.21× over the serial pair. The last row uses the
same policy in both pair runs. On two Gloo CPU ranks, forcing sharing
on that case raised the median from 1106 to 1186 ms. Maximum per-sample
normalized infidelity on GPU against the singleton at the same cap was
below 1.3e-11. An [earlier comparison](https://github.com/flagos-ai/FlagQuantum/actions/runs/52698839267)
hit CUDA gesvd nonconvergence on the old placement at batch four.
These numbers compare configurations of the updated executor only.

### Single sample with two adjacent parity projections

Complete ascending canonical sweeps of built-in RZ, RXX, RYY and RZZ
from the zero state can split two consecutive projections into sectors.
Use the default rebalance threshold, workspace and error settings.
This applies to one or two ranks at 19 sites / cap 256, 21 / 512 and
23 / 1024 on NCCL and Gloo. Gloo also accepts 17 / 128. With two ranks
the right shard has one extra site.

The first projection spans the partition. The second is local to the
right owner, which sends one block to the left and receives its factors
and spectrum. This adds three messages for a successful local split.
Only the first projection counts toward `parity_boundary_splits`. The
second still appears as a rank-local SVD. In both cases the sectors
share a global rank limit and the next cut waits for the selected basis.

One exterior is a compressed bond. The executor uses separate QR
factorizations for unmixed parity columns, then infers a permutation
by pairing the two physical states for each virtual index. Both cross
blocks must vanish exactly. Mixed support falls back to ordinary QR
or the dense split. Degenerate cutoffs can change the selected basis.

[Two A100s](https://github.com/flagos-ai/FlagQuantum/actions/runs/52702771524/job/163109546383)
and [probe](https://github.com/flagos-ai/FlagQuantum/blob/ce54f55ae5d366a3668dfc917607b7b62bcf9fb9/tests/distributed/mps_auto_gpu.py).
Seed 407, complex64, RZ followed by alternating XX and YY sweeps with
selected ZZ rotations. Medians of four synchronized slowest-rank calls
after warmup, alternating order, from IR through final canonicalization.
The singleton uses the same two-sector algorithm. Boundary shares only
the first cut. Both shares work on both cuts. Old disables the new
policy. The 17-site row is an experiment excluded from NCCL defaults.

Sites/depth/cap | One ms | Old pair ms | Boundary ms | Both ms | One/both | Peak per GPU MiB old → both | Traffic MiB old → both
---|---:|---:|---:|---:|---:|---:|---:
17/16/128 | 213.06 | 126.31 | 167.04 | 145.49 | 1.464× | 17.6 → 11.8 | 4.5 → 9.0
19/16/256 | 230.39 | 197.62 | 176.64 | 153.47 | 1.501× | 42.6 → 20.1 | 16.0 → 32.1
21/16/512 | 379.29 | 386.40 | 285.41 | 232.94 | 1.628× | 141.6 → 53.2 | 56.0 → 112.1
23/15/1024 | 594.65 | 948.50 | 454.72 | 363.13 | 1.638× | 471.6 → 181.7 | 160.0 → 320.2

Traffic is half the sum of endpoint counters. Validation gather and
complex128 overlaps were outside timing. Maximum normalized infidelity
was below 1.9e-11 against the old pair and 9.2e-12 against the singleton
at the same cap. These measurements cover one host and two adjacent
truncating bonds. They do not establish scaling for dense rotations.

### Dense sweeps with several central cuts

For bond cap `D = 2^e`, a cut with at most `e` sites on either side
cannot require truncation. Numbering sites from zero, only cuts with
left endpoints from `e` through `n - e - 2` can bind. On a complete
sweep with RX or RY, keep the exact outer gauges and put the singular
values on the inner site at each end of this interval. For two adjacent
cuts both projections now leave the center on their shared site, even
when the next sweep reverses. This preserves the order of projections.
The dense solves still depend on one another.

Automatic selection requires single-sample canonical inference with
default workspace and rebalancing, zero cutoff, no global error budget,
and one or two Gloo or NCCL ranks. It covers two through seven possible
cuts at caps 128, 256 and 512. Cap 1024 is limited to 23 sites on NCCL.

[Two A100s](https://github.com/flagos-ai/FlagQuantum/actions/runs/52705470925)
ran the [comparison](https://github.com/flagos-ai/FlagQuantum/blob/fd630c8663f186422486cdf5df793568129618ec/tests/distributed/mps_auto_gpu.py)
with complex64 RX/RY layers and complete RZZ sweeps. Times are medians
of four synchronized maximum-rank calls after warmup, alternating order.
They include final canonicalization and exclude validation. One uses
the updated singleton. Gauges keeps the balanced placement and square
gauges with the old projection directions.

Sites/depth/cap | Direction | One ms | Old pair ms | Gauges ms | New pair ms | One/new | Alignment steps old → new
---|---|---:|---:|---:|---:|---:|---:
17/16/128 | Forward | 136.13 | 119.85 | 113.98 | 110.85 | 1.228× | 16 → 2
19/16/256 | Forward | 205.75 | 193.04 | 185.35 | 176.10 | 1.168× | 16 → 2
19/16/256 | Reverse | 205.32 | 228.36 | 191.09 | 182.53 | 1.125× | 72 → 2
19/16/256 | Alternating | 205.76 | 198.34 | 186.20 | 186.20 | 1.105× | 9 → 2
21/16/512 | Forward | 418.78 | 399.75 | 388.43 | 368.16 | 1.137× | 16 → 2
23/14/1024 | Forward | 812.63 | 803.25 | 776.95 | 752.75 | 1.080× | 14 → 2
20/14/256 | Forward | 224.95 | 213.62 | 205.99 | 199.16 | 1.130× | 20 → 8
22/14/512 | Forward | 436.88 | 418.42 | 406.73 | 394.73 | 1.107× | 19 → 7
24/13/256 | Forward | 431.07 | 389.61 | 382.36 | 376.81 | 1.144× | 38 → 27

At equal cap the maximum normalized infidelity from complex128 overlaps
was below 4.2e-11 against the old pair and 2.4e-11 against one GPU.
Peak allocation grew by up to 3 MiB per rank. Reverse traffic fell from
20.5 to 16.5 MiB, counting each transfer once. On Gloo with one CPU
thread per process, the eight cases through cap 512 measured 1.007–1.105×
against the old pair and 0.985–1.144× against the updated singleton.
