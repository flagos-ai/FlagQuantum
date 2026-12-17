# Certify low orders, allocate shots and resume estimates

[Encoded surgery](ENCODED_SURGERY.md) · [Previous](ENCODED_SURGERY_SAMPLING.md) · [Next](ENCODED_SURGERY_FACTORIES.md)

## Certifying orders one through three by graph components

Use `certify_triples=True` to try a sufficient correction test for a
deterministic checked output on a fixed PyMatching or native plan. The budgets
remain active if the test is inconclusive. For example, with a
distance-seven two-H plan and Z readout, run

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, certify_triples=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    window=9, commit=3, batch_shots=2048, seed=2041,
)
print(report["triple_certificate"])
print(report["strata"][3], report["lower"], report["upper"])
```

On success the estimator replays the zero-fault reference and uses
its mismatch indicator for orders one through three. Those rows have
`exact=True`, `certified_patterns` equal to the combination count and
zero sampled shots and observed failures. A wrong expected bit can
therefore yield conditional rate one even in a certified row. Only
sampled orders consume the statistical error budget. A failed check
reports a reason and runs the original estimator with the original
random streams. It does not imply that a particular triple fails.

The certificate assumes the compiled detector error model and minimum
weight decoding in each window. It checks the following
conditions on the actual graph and decision schedule.

1. Remove the common boundary vertex and treat boundary ends as
   independent terminals. Each positive-probability mechanism must
   project to at most one edge in each connected component. XOR of
   the projected observable labels must reproduce the complete
   mechanism. Grouping by edge identity preserves cancellations.
   `triples_by_odd_edges` counts triples leaving zero through three
   odd edges in a component. Each component partitions the same
   triples. Never add counts across components.
2. Internal edge labels must be consistent with vertex parities.
   This rules out a logical cycle inside a component. After shifting
   the labels to the terminals, a path between different terminal
   labels must use at least seven edges, including the terminal edges.
3. In each actual decision the distance from any committed detector
   to an unseen detector must exceed six edges. A null gap means no
   unseen detector is reachable. Probe the compiled matcher with every
   single-edge syndrome. Let L and H be the minimum and maximum
   returned costs. Require positive costs and 3 H < 4 L.

With `matching_backend="native"`, each certificate window records
`backend="native"`. The proof reconstructs the visible graph, choosing
the cheapest edge per clipped endpoint pair, and probes the bundled
Sparse Blossom solver with its own weight discretization. The objective
probes omit frame labels, which do not affect costs. The component test
uses the original labels. On a binary graph cache hit, the program retains
the serialized payload so the proof can recover the exact graph without
recompiling the circuit. Four- and eight-edge cost checks use the same
backend. Eight-edge certificates have separate memory and disk cache
keys for the two solvers.

To see why these checks suffice, consider one component with at most
three residual edges. Its visible syndrome is feasible using the
projected edges, truncating edges leaving the window at the boundary.
Each has a correction costing at most H. Every edge used by a minimum
correction costs at least L, since its own syndrome has minimum cost
at least L. The correction can therefore use no more edges than the
residual errors, even with ties.

Lift temporary boundary edges back to their physical endpoints. The
symmetric difference of the correction and residual errors has at most
six edges. Any part touching the commit cannot reach an unseen detector.
It has even degree at every detector and trivial logical parity by the
terminal and cycle tests. Replacing just that part of the error by the
correction cannot increase its edge count. Otherwise the original
edges would give a cheaper correction there by the same cost inequality.
Discarding the committed correction preserves the bound for the next
window. Induction gives zero residual logical parity after the last
decision. This argument applies separately to all components and lanes,
even when one physical mechanism affects several of them.

The test is sufficient only for the stated model and matching
assumptions. It gives no hardware threshold or guarantee for higher
fault orders. Changes to noise, graph weights, decoder or overlap
require fresh checks.

## Directing the fourth-order budget

For a deterministic single-wire plan such as two successive H gates at
distance seven, try the following allocation.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_four=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    batch_shots=2048, seed=2041,
)
if result["directed_four"]:
    for group in result["strata"][4]["subgroups"]:
        print(group["name"], group["share"], group["contribution"])
```

The option also requests the triple certificate. It requires a successful
certificate, one decoder lane, a single component carrying observable 1,
and a shortest projected logical path of length seven. Full enumeration
takes priority when affordable. The implementation limits the packed
effect table to 32 MiB and the projection to 4096 distinct edges. All
three groups must have positive mass and the proposal must have acceptance
above 1%. If a check fails, the fourth order uses its usual estimator and
`directed_four` is false. A successful lower-order proof still applies.

Project each mechanism onto the checked component. Let the reference be
the zero-fault mismatch indicator. The proof above gives three cases.

* `corrected` has the reference outcome. Invisible or repeated projected
  edges leave at most three odd edges. For four distinct edges, assign
  the set to the first window committing an endpoint. If an entire edge
  is still unseen there, at most three edges are visible at the first
  commit touching an error or correction, even if a correction comes
  first. The local replacement argument above applies. At least one
  edge leaves the residual, so the triple proof covers the rest.
* `shortest` has the opposite outcome. Four edges on one seven-edge
  logical path have a three-edge complement with identical syndrome
  and opposite logical parity. The six detector vertices span at most
  five hops, inside the certified gap at the first endpoint commit.
  The decoder corrects the complement by the triple proof.
* `other_visible` contains all remaining sets. Only these use the
  fourth-order shots. Replay retains the joint effects of each original
  mechanism across components.

Conditional on four faults, a set has weight proportional to the product
of its four odds, each equal to p / (1 − p). Sum odds on parallel
projections. In each window, subtract the fourth elementary symmetric
sum on edges starting in the overlap from that on all visible edges.
This counts each visible set in its first commit window. Within that
mass, count chains of four compatible edges in shortest-path order.
Multiple completions of one chain contribute only once.

Draw a window proportionally to the fourth power of its total visible
odds, then draw four mechanisms independently by odds. Reject repeated
projections, sets owned by a later window and shortest chains. Each
accepted set has 24 permutations with equal weight. The reported
`failures` counts sampled mismatches only. Use the weighted
`conditional_rate` and `contribution` for the whole order. The residual
uses one simultaneous interval allocation, with exact contributions
added to both limits. The omitted tail still enters the upper limit.

## Separating eight-edge paths

Pass `split_eight=True` in the example above to request `direct_four`
and split its sampled group. Inspect `result["split_eight"]` to see
whether the split ran. Existing calls keep their original allocation.
When active, `length_eight` contains four projected edges that lie on
at least one eight-edge logical path and on no seven-edge path.
`other_visible` excludes both path groups. Each eight-edge path has
seven detector vertices, at most six hops apart, so the certified gap
places its selected edges in the same visible block at first commit.

The split requires at least two fourth-order shots, at most 2048
projected edges, and every projected vertex on a shortest path.
It also requires positive eight-edge mass and residual proposal
acceptance above 1%. Otherwise the estimator keeps the allocation
it would use with `direct_four=True` alone.

Assign each vertex its distance from the first terminal. An eight-edge
path advances seven levels and takes exactly one step within a level.
Order selected edges by level, placing a sideways step before an
advancing step at the same level. Between selections, prefer a connector
that only advances. If a sideways step is necessary, remember that it
has been used. If a selected sideways edge works in both orientations,
retain the union of possible destinations. Every vertex has an advancing
suffix to the other terminal. Thus a selection that still permits a
purely advancing completion belongs to the shortest group.

This gives each accepted set a unique sequence of transitions regardless
of how many paths realize it. A backward recurrence sums the products of
edge odds over all valid suffixes. Sample each edge by its odds times its
suffix mass and then select a mechanism on that edge by its relative
odds. The residual sampler rejects sets accepted by the same transitions.

The four complementary edges have the same syndrome and opposite logical
parity. Equal edge counts do not determine the minimum-weight decoder's
choice. Both sampled groups replay the actual decoder with separate
random streams and separate simultaneous interval allocations.
For a fourth-order budget B, the eight-edge group receives
`max(1, B // 32)` shots. The remaining shots go to `other_visible`.
This fixed allocation leaves most shots available to bound rare residual
failures. A zero failure count there still contributes an upper limit.

## Bounding the residual fourth-order contribution

Set `bound_four=True` to request the eight-edge split and a stronger
cost test. Check `result["bound_four"]` before interpreting the new
allocation. When active, `result["strata"][4]["cost_margins"]` records
one positive margin per window. The `corrected` group gains the newly
certified mass. The `length_eight` group gets `max(1, B // 4)` shots
from the fourth-order budget B. The rest go to the reduced
`other_visible` group. This option is off by default. If the test is
inconclusive, the estimator behaves as with `split_eight=True` alone.

The projected edges must cover the entire checked decoder component.
In each actual matching window, let L and H be the minimum and maximum
single-edge syndrome costs used for the triple test. Let I be the
minimum such cost for internal edges of the checked component. The
additional test requires a strictly positive margin
`3 I + 2 L − 4 H` with a numerical guard.

Consider the first commit touching an error or correction in this
component. Split the symmetric difference of the visible errors and
the lifted correction into simple cycles and paths between terminals.
Each piece can be switched separately without changing the visible
syndrome. For a piece with k error edges, its correction edges cost
at most k H by optimality. The k single-edge syndrome solutions give
a feasible replacement even when the window merges boundary edges.
Each correction edge costs at least its own single-edge syndrome
minimum. The triple test therefore bounds the correction count by k
for k up to three. For k equal to four, any five correction edges
include at least three internal edges since a path has at most two
terminal edges. The new margin excludes that case.

Any logical piece touching the commit now requires all four errors,
on a seven- or eight-edge path. An escaping piece needs at least seven
steps from the commit to an unseen detector. Two unseen ends would
require at least fourteen steps. With one unseen end there is room
only for a physical boundary edge at the committed detector and a
seven-step shortest connection to the cut. Absent both kinds of
pieces, switch just the pieces touching the commit. This preserves
logical parity and cannot increase the error count. Discarding any
committed correction leaves at most three residual errors, covered by
the triple certificate. If no correction is committed, the earliest
affected detector must have even error degree. Keep all selections
with two or more edges starting at that detector.

To implement this sufficient test, sort four distinct projected edges
by first detector, breaking ties by edge index. Keep repeated earliest
detectors and any chain whose consecutive pairs can each lie on a
logical path of at most eight edges or in the family of shortest
connections from a common committed port to a cut. Different pairs may
use different paths. This deliberately keeps a superset of possible
failures. Sum products of odds over increasing chains in the owning
window, counting unrestricted suffixes for the repeated-detector case.
Remove the already counted shortest and eight-edge groups. Use the same
predicate for rejection sampling. Require a positive reduction, positive
remaining mass and proposal acceptance above 1%. The supported residual
still needs decoder replay and its own statistical interval.

## Refining fourth-order paths and cancellations

Pass `refine_four=True` to request the cost bound above and a second
cover. Check `result["refine_four"]` for activation. Use it together
with `direct_five=True` to propagate the revised four-edge weights into
the fifth-order mixture. It also works with staged allocation.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    shots_by_order=(1, 256, 256, 131072, 2097152, 73728),
    direct_five=True, refine_four=True, tilted=True,
    target_width=1.25e-18, auto_extend=True, seed=2041,
)
```

Sort four distinct projected edges a, b, c, d by first detector with edge
index breaking ties. The window committing the first detector owns the
selection. Among visible selections keep the union of two classes.

1. Each of b, c, d can share a short logical or escaping path with a.
   Include escape paths from earlier windows too, since a correction
   can be committed before the first error. A shortest escape decreases
   distance to the cut by one at each step. Propagate reachable edges
   from the cut back toward each port to exclude incompatible branches.
   Different pairs can still use different paths.
2. The first two edges start together and a silent commit is possible
   under a necessary parity test. If c and d also start together, retain
   the selection conservatively. Otherwise the earliest remaining
   committed endpoint of a or b must equal the start of c, treating all
   endpoints outside the commit and physical ports as one sentinel.
   Indeed, the shared starts cancel, the two remaining physical detector
   endpoints cannot coincide on distinct projected edges, and d starts
   too late to cancel an earlier odd detector.

The cost proof above puts every possible failure in this union. The two
covers need not be nested. Use the new one only if its residual mass is
positive and smaller and its proposal acceptance exceeds 1%. Otherwise
retain the previous estimator. The new cover uses quadratic storage in
the number of projected edges, subject to the existing 2048-edge limit.

Sum products of edge odds over increasing compatible triples after a.
Then add the second class outside the first by summing eligible d
weights for each a, b, c. Sample three compatible successors of a or
two visible successors of the repeated pair a, b independently with
replacement. Divide the respective proposal weights by six and two
to account for permutations. Reject duplicates and assign overlaps to
the first proposal only. Resolve parallel mechanisms by their relative
odds and reject shortest and eight-edge classes already accounted for.
The residual still requires replay. The proof applies only to the
certified model and decoder configuration.

## Checking both leading edges of a fourth-order selection

Pass `refine_four="pair"` in a new experiment to tighten the
`other_visible` cover. The estimator first tries the single-edge
refinement above. When that succeeds and window right cuts are
nondecreasing, it also requires c and d to be compatible with b in
the path class. Every four-edge subset of a common short logical or
escaping trail passes all five pair checks. The second edge sees at
least as far as the first, and the path table includes earlier cuts.
The silent-commit class remains unchanged.

For each a, restrict the adjacency matrix to its later compatible
neighbors. For each b in that matrix, sum the products of odds over
increasing pairs c,d in its row and multiply by the odds of a and b.
Add the silent candidates outside this smaller class, subtracting
overlaps using the common neighbors of a,b. This uses quadratic
storage and work proportional to the sum of squared neighbor counts
for the path mass. It retains the original proposal ownership when
rejecting samples. A silent candidate that used to qualify on a path
still enters through that proposal alone.

Check `result["paired_four"]` to see whether the new cover was used.
It must reduce the positive residual mass and retain over 1% proposal
acceptance. Otherwise the previous eligible cover remains in use. The
same partition feeds the lifted order-five sampler. Keep the chosen
mode unchanged on checkpoint resume.

For fixed independent draws, let M be the residual probability mass
and F the mass of outcomes differing from the certified reference in
that group. Excluded patterns are corrected, so F stays fixed. The
variance of the weighted contribution per draw is F times (M - F),
including when the reference itself disagrees with the expected bit.
Shrinking M therefore reduces this variance for positive F. Rejection
and setup costs can increase, and the total staged width also depends
on the other groups and the observed failure counts.

## Drawing directly from the paired cover

For many fourth-order draws, request `refine_four="direct"` in a new
experiment. Check `result["conditional_four"]` for actual use and
`result["paired_four"]` for the underlying cover. The direct sampler
has the same subgroup probabilities as `"pair"`. It changes the random
stream, so the observations and later allocations may differ. Keep the
same option when resuming. The checkpoint also records whether the
conditional index was available.

Choose the first two edges a,b in proportion to their odds product
times the total eligible suffix weight. On the path branch, store
only their common successors in increasing order. Choose c with weight
equal to its odds times the sum of odds strictly after it. Draw d from
that suffix in proportion to its odds. On the silent branch, the upper
limit is the window cut or the end of the tie at c. If a,b,c already
meet the path checks, omit common successors from this last draw and
from the corresponding weight of c. Thus each eligible selection has
one owner and its probability is proportional to the product of its
four odds. Resolve parallel mechanisms as before.

Every proposal now belongs to the paired cover. The sampler still
rejects shortest and eight-edge path selections accounted for in
other subgroups. The lifted fifth-order sampler reuses the new draws.

Building the index takes time and memory. Each of the sparse successor
and dense repeated-pair tables is limited to eight million entries.
A distance-seven two-Hadamard run allocated about 237 MiB of additional
index arrays. Peak process memory can be higher. If a table exceeds
its cap or the indexed mass disagrees with the cover, the ordinary
paired proposal remains available. For small runs use `"pair"` to
avoid the index construction cost.

## Certifying corrections on eight-edge logical paths

Set `bound_eight=True` to request the fourth-order cost bound and
test individual four-edge selections in `length_eight`. This option
is independent of `refine_four`. Both may be used in the same call.
The flag defaults to false. Check `result["bound_eight"]` to see if
the residual sampler was installed.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    shots_by_order=(1, 256, 256, 131072, 2097152, 73728),
    refine_four=True, bound_eight=True, direct_five=True,
    auto_extend=True, tilted=True, target_width=1.25e-18, seed=2041,
)
```

Expand the same deterministic transitions used for the eight-edge
split, skipping prefixes that cannot finish in this class. Each
selection occurs once regardless of the number of completions. Two
sufficient conditions move probability mass to `corrected`.

1. Two adjacent selected edges can be replaced by the third side of a
   triangle. Internal cycles have trivial logical parity by the triple
   certificate. A triangle through a terminal uses ports with the same
   logical label. The replacement preserves the syndrome and logical
   parity, leaving at most three errors in the checked component.
2. Otherwise require a unique earliest detector and rule out escaping
   trails with the window path test. The unique start forces a nonzero
   committed syndrome unless a correction was already committed. By
   the fourth-order proof, a logical piece touching that first commit
   would have to use all four errors. Seven-edge completions have
   already been removed. For an eight-edge completion the four
   correction edges must connect the five gaps before, between and
   after the four selected edges.

For each projected edge probe its single-edge syndrome in every
visible decoding window, including truncation at the cut. The smallest
such cost lower-bounds the cost of that edge in a correction. The
largest bounds the cost of an alternative reproducing its visible
syndrome. Sum shortest distances for the five gaps using the lower
costs. Allowing arbitrary connecting walks can only lower this bound.
Advancing edges have fixed orientation. Try both orientations for the
possible sideways edge. In both cases require the lower bound to
strictly exceed the sum of the four selected upper costs, with a
relative guard of 1e-12. Such a logical piece contradicts local
optimality. Ties and inconclusive comparisons remain sampled unless
the triangle test independently applies.

Weight each remaining selection by the product of its projected odds,
then draw the original mechanisms conditionally to preserve correlations
across components. The membership test for the full eight-edge class
remains unchanged, so the other fourth-order sampler still excludes
all of it. With `direct_five=True`, a fifth invisible mechanism uses
the same revised weights and residual sampler.

The preprocessing limit is 16 million projected selections. The stored
residual needs 16 bytes per selection plus temporary enumeration,
distance and transition tables. Preprocessing does not spend decoder
replay shots and may dominate short runs. If the limit is exceeded,
the weight check fails, or either partition is empty, keep the
original eight-edge split.

## Reusing eight-edge certificates

Successful `bound_eight=True` calls automatically reuse the projected
residual selections, cumulative weights and surviving mass fraction
within a process. Each estimate still checks eligibility and uses
the mechanism mapping of its own base partition. Random
streams, sampled counts, decoder state and intervals belong to the
current estimate.

```python
info = qec.surgery_cache_info()
print(info["eight_proofs"], info["proof_sampling_tables"])
qec.invalidate_surgery_cache(version=info["version"])
```

A lookup compares the immutable decoding graph including probabilities
and observable labels, the ordered projected edges, the window cuts
and gaps, the exact grouped odds and total eight-edge weight. Equivalent
circuits can share a certificate when those inputs agree. Changing
the seed, shot allowance, expected bit or precision alone does not
invalidate it. A different physical mechanism ordering can share the
same projected distribution because mechanism resolution is local.

The two-entry least-recently-used cache retains up to 256 MiB of
read-only array data. The `bytes` and `budget` fields refer to those
arrays, excluding keys, temporary workspaces and arrays still used by
active estimates. Concurrent callers for the same key share one build.
An unsuccessful proof or exception leaves no retained entry. The
`eight_proofs` counters are cumulative. A waiting caller increments
`waits` separately from hits and misses.

### Sharing certificates across processes

Set `FQ_SURGERY_CACHE_DIR` to a trusted private directory before starting
the workers. Without it, only process-local reuse is enabled. With it,
a memory miss checks a disk slot before enumerating the projections.
Use the same directory for later processes.

```sh
export FQ_SURGERY_CACHE_DIR="$PWD/.fq-cache"
```

Inspect the two layers independently after a `bound_eight=True` call.

```python
info = qec.surgery_cache_info()
print(info["eight_proofs"], info["eight_proofs_disk"])
```

A process loading an existing record reports a memory miss and a disk
hit. A memory hit skips the disk lookup. The disk key includes the
proof inputs above, the format revision, the FlagQuantum release and
generation, NumPy and SciPy versions, and the PyMatching version or
native solver revision. Local memory
epochs and random seeds do not enter the disk key.

The `surgery-eight_proofs_disk` directory holds four direct-mapped
`.fqe` slots. The same grouped odds, edges and window cuts map to
adjacent slots (wrapping at four) for PyMatching and native matching.
Alternating the two backends preserves both records. Other workloads
can still evict them. Older records in a different slot are rebuilt on
demand. Each slot stores the residual mass fraction and four little-endian
16-bit edge indices per surviving selection, up to 16 million selections.
The limit is 128,000,144 bytes per slot including metadata. Allow extra
space for temporary files during publication. The reader checks the
full key, release tag, length, SHA-256 checksum and index bounds. It
reconstructs the cumulative weights from the current grouped odds and
checks the resulting total against the stored fraction. Physical draws,
decoder state and empirical results remain local.

Missing or damaged records trigger a fresh proof. Write failures leave
the estimate available. Checksums detect corruption but do not authenticate
writers. Only share the directory with trusted processes. POSIX workers
coordinate through the same slot-lock protocol as graph compilation.
Publication uses a temporary file followed by atomic replacement.
Invalidating the running release retires the disk generation and drops
local entries. Active estimates may finish. Use
`qec.prune_surgery_cache(dry_run=True)["eight_proofs_disk"]` to preview
retired proof records on POSIX systems.

## Directing the fifth-order budget

Enable `direct_five` to request the fourth-order cost bound and direct
the fifth-order shots to the remaining uncertain outcomes.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_five=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    batch_shots=2048, seed=2041,
)
if result["directed_five"]:
    for group in result["strata"][5]["subgroups"]:
        print(group["name"], group["share"], group["contribution"])
```

The option is off by default. The split requires an active fourth-order
cost bound, positive mass in all three fifth-order groups and acceptance
above 1% for the five-distinct-edge proposal. Affordable full enumeration
still takes priority. When the split is unavailable, `directed_five`
is false and the ordinary fifth-order estimator applies. The lower-order
options requested by `direct_five` can still take effect.

Project the five distinct mechanisms onto the checked component. Count
only edges of odd multiplicity. Three cases determine the allocation.

* Up to three odd edges give the zero-fault outcome by the triple proof.
* Four odd edges require four distinct projections and one mechanism
  invisible in this component. The fifth mechanism can affect other
  components. The fourth-order proof classifies the exact outcomes.
  Both uncertain fourth-order groups require replay with the invisible
  mechanism included.
* Five odd edges require five distinct projections. If all five lie on
  one logical path of length seven or eight, its two- or three-edge
  complement has the same syndrome and opposite logical parity. The
  triple proof guarantees a flip. Other five-edge sets require replay.

The `path_flip` and `corrected` groups have opposite and identical
outcomes respectively relative to the zero-fault reference. Their rates
therefore also cover a target that disagrees with that reference.
The conditional weights are products of mechanism odds. Sum the odds
of mechanisms mapping to the same edge before calculating the fifth
elementary symmetric sum for distinct projections. For common paths,
run the eight-edge transition recurrence for five selections and accept
every valid terminal state. A set admitting both path lengths counts
once. For each four-edge group with distinct projections, multiply its
unnormalized weight by the sum of invisible odds. Assign the leftover
mass, including parity cancellations, to `corrected`.

The `residual` sampler chooses each uncertain case in proportion to its
mass. It draws five visible mechanisms independently by odds, rejecting
repeated projections and paths of length at most eight, or draws from
the corresponding fourth-order sampler and adds one invisible mechanism
by odds. Each accepted five-edge set has 120 equally weighted orderings.
Replay combines all five original detector and observable records.
The resulting independent mixture uses one binomial interval allocation
and the full fifth-order budget. Use the weighted contribution when
combining orders. The raw failure count describes residual draws only.

## Allocating a pooled budget with an independent pilot

Set `adaptive=True` to let the estimator redistribute shots between
sampled orders and their sampled subgroups. This option is independent
of the proof and directed sampling options. For example, use both
options on the distance-seven plan above.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    direct_five=True, adaptive=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    batch_shots=2048, seed=2041,
)
for row in result["allocation"]:
    print(row["order"], row["subgroup"], row["pilot_shots"],
          row["pilot_failures"], row["shots"])
assert result["total_shots"] == result["pilot_shots"] + sum(
    row["shots"] for row in result["strata"]
)
```

Eligibility for full enumeration and proofs is determined from the
original `shots_by_order` request. Exact orders retain their actual
costs. The estimator pools the budgets for all remaining orders. If
the fourth-order split is active, the two sampled groups participate
separately. The fifth-order residual mixture remains one group. The
pool replaces the fixed fractions described above.

With B pooled shots and G sampled groups, each group gets
`min(4096, B // (32 * G))` pilot shots. If G is below two or the pilot
would be empty, the original allocation is used, `adaptive` is false,
`pilot_shots` is zero and `allocation` is empty. Omitting the option
preserves the fixed-budget output format.

For a group of unconditional mass m, pilot mismatch fraction p and
planned inference size n, the allocation heuristic estimates the
contribution to the interval width as

```text
m * sqrt((a/n)^2 + 4*z^2*p*(1-p)/n)
```

Here a is the negative natural logarithm of half the per-group error
probability and z is the corresponding upper standard normal quantile.
The first term approximates the zero-hit limit. Each group starts with
one inference shot. The group with the largest predicted marginal
reduction gets the next increment, approximately 1/128 of its current
size rounded down, with at least one shot and capped by the remaining
budget. A pilot with no failures can still receive substantial budget.

Pilot draws use separate random streams. Once allocation is fixed, only
fresh inference draws enter the point estimates and Clopper–Pearson
intervals. Conditional on the pilot, the same simultaneous coverage
argument and unexamined tail bound apply. The width model is used only
for planning. Rare events missed by a short pilot and ordinary sampling
variation can yield wider intervals than a fixed allocation.

The returned `shots_by_order` preserves the request. When adaptive
allocation runs, `allocation` records each sampled group's order,
subgroup name (or `None`), unconditional mass, pilot shots, pilot
failures and inference shots. The stratum and subgroup counts exclude
pilot draws. The overall `total_shots` includes them.
## Stopping at a target interval width

Pass `target_width` to use repeated allocation and a time-uniform
confidence sequence. The target is the **full absolute width** on
the total mismatch probability, including all unexamined tail mass.
Choose a value in (0, 1]. This mode works with ordinary strata or with
the directed options. The example uses the distance-seven plan above.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_five=True,
    target_width=1.25e-18,
    shots_by_order=(1, 256, 256, 131072, 2097152, 65536, 8192),
    batch_shots=2048, seed=2041,
)
print(result["stop_reason"], result["total_shots"])
for look in result["stages"]:
    print(look["total_shots"], look["lower"], look["upper"], look["width"])
```

The original budgets still determine enumeration and proof eligibility.
Exact rows run once. Pool the budgets of the sampled orders. For a pool
of B shots and G sampled groups, the first look uses
`min(2048, max(1, B // (16 * G)))` draws per group. Each new stage adds
roughly half the cumulative sampled count, with at least one draw per
group and a hard cap at the remaining budget. A remainder too small to
fund a separate look goes into the current stage. The marginal width
heuristic from the pilot allocator now uses cumulative observations
and starts from the existing counts. Each stage uses fresh random
streams. All draws contribute to estimation, including the first look.

For a group with s failures in n trials and candidate probability p,
mix the Bernoulli likelihood over a Beta(a, a) distribution with
a = 0.1. The likelihood ratio is

```text
M(p) = Beta(s+a, n-s+a) / (Beta(a,a) * p^s * (1-p)^(n-s))
```

Here Beta denotes the beta function. For background, see [Howard et al. on
time-uniform confidence sequences](https://arxiv.org/pdf/1810.08240).
For the true conditional probability
this is a nonnegative martingale starting at one, or a supermartingale
at the endpoints. By Ville's inequality, the probability of ever
reaching 1/alpha is at most alpha. Invert this test in log space with
alpha equal to the total error allowance divided by G. The union bound
covers all groups at every look, even when their sample counts depend
on previous outcomes. Exact contributions enter both limits. Add the
tail to the upper limit. Compute the width as the sum of weighted group
widths and the tail to avoid cancellation near probability one.

The first look meeting the target returns `target_met=True` and
`stop_reason="target_width"`. Otherwise the estimator returns
`stop_reason="budget_exhausted"` and the achieved interval. A target
below the omitted tail is unreachable at this cutoff. Even a completely
enumerated run reports one look. The `shots` and `failures` arrays at
each look are cumulative and follow the order of `allocation`. Look
totals also include exact replay costs. `interval_method` is
`"beta_mixture_cs"`. Supplying `adaptive=True` alongside `target_width`
uses this staged mode with zero pilot cost. Omitting `target_width`
preserves the previous inference modes.

For large replay budgets, pass `tilted=True` with `target_width` to try
`interval_method="tilted_odds_cs"`. Choose the method before looking at
the data. Selecting the narrower method after a run would require a
separate adjustment for multiple testing. The default remains the beta
mixture. The tilted method can be wider on small samples or at particular
failure rates. It changes the confidence sequence and allocation rule,
while retaining the same conditional fault samplers and budget cap.

For each candidate failure probability p, multiply its odds by exp(t).
After s failures in n draws the log likelihood ratio is

```text
t*s - n*log1p(p*expm1(t))
```

Before sampling, fix positive magnitudes starting at 8 and divide by
1.6 until the last magnitude is at most 4/sqrt(B), where B is the
sampled budget. Test both signs. Split 60% of the group's alpha equally
among these tests, with 20% each for the all-failure and no-failure
alternatives. The latter gives an upper bound of
`1 - (alpha/5)**(1/n)` when no failures occur. Each likelihood ratio
under p is a nonnegative martingale (a supermartingale at the endpoints).
Invert each test at the reciprocal of its assigned error allowance and
intersect the intervals. Ville's inequality and a union bound over tests
and groups cover all looks, including adaptive stopping.

For allocation only, use log(5/alpha) for the zero-failure coefficient.
For interior rates replace the normal quantile by
`sqrt(2*log(2*J/(0.6*alpha)))`, where J counts positive magnitudes.
This quadratic approximation guides the marginal allocation heuristic.
Reported limits use the likelihood ratios directly.

Time-uniform intervals can be wider than fixed-sample intervals. The
confidence guarantee concerns coverage at the stopping time. The
empirical point estimate may be biased by stopping. Decide on the
desired precision before running comparisons.

## Reserving finer odds tests for long runs

For a new staged experiment, pass `tilted="multiscale"` to select
`interval_method="multiscale_odds_cs"`. This is useful when later budget
extensions may exceed the initial pool by orders of magnitude. With a
fixed grid, even the smallest tilt leaves a positive limiting interval
width at interior empirical rates. The multiscale family includes tilts
approaching zero. It can give slightly wider intervals at first.

For each sampled group, keep the two endpoint bets at 20% each and
divide 48% of its error allowance equally among the signed original
tests. Reserve 12% for all finer magnitudes. Number these from j = 1
and divide the preceding magnitude by 1.6 each time. Each sign gets
`0.12 * alpha / (2 * j * (j + 1))`. The series of weights
`1/j - 1/(j+1)` sums to one. The same union bound therefore covers
every future scale and look, even under adaptive allocation.

At group count n, evaluate the original tests and enough finer tests
to reach a magnitude at most `4/sqrt(n)`. Omitting the remaining tests
can only widen the interval. Earlier thresholds never change. The
allocator keeps the original grid heuristic for both odds methods.
Forecasts use the selected tests at each projected group count. For
multiscale odds the projected floor is the omitted tail, subject to
finite precision and the maximum replay budget.

Choose the method before sampling. An existing fixed-grid checkpoint
cannot be converted into a multiscale run. Use a fresh path and
independent draws for a new inferential experiment.

## Restarting staged estimates and extending the budget

Pass `checkpoint` together with `target_width`. Use one trusted JSON file
per experiment. The first call creates the file and any missing parent
directories after the first complete stage. Run the same call again to
resume. An already complete estimate returns the same results without
replaying trajectories.

```python
from pathlib import Path

options = dict(
    expected="0", noise=1e-6,
    shots_by_order=(1, 256, 256, 131072, 2097152, 73728),
    direct_five=True, refine_four=True, bound_eight=True,
    auto_extend=True, tilted=True, target_width=1e-22,
    batch_shots=2048, seed=2041,
    checkpoint=Path("experiments/d7-seed2041.json"),
)
result = qec.estimate_surgery_stratified(plan, **options)
if result["stop_reason"] == "budget_exhausted" and result["allocation"]:
    result = qec.estimate_surgery_stratified(
        plan, extra_shots=1_048_576, **options
    )
print(result["total_shots"], result["stages"][-1]["width"])
```

Keep `shots_by_order` unchanged. The optional `extra_shots` is the
**cumulative** increase over the original sampled budget. Calling with
the same value twice is safe. Omitting it keeps the last saved cap.
To add another 1,048,576 draws after exhausting the first extension,
pass 2,097,152. Each increase must fund at least one new draw per sampled
group. Finish an interrupted run before increasing its cap. The estimator
rejects reductions and increases after the precision target has been met.
If the first stage of an extension was interrupted before publication,
repeat the call with the requested increase.

The original order cutoff, strata, per-group error allowances and
preassigned test family remain fixed. Added draws use fresh stage numbers.
The time-uniform guarantees therefore extend to the additional looks.
A larger budget cannot remove the omitted tail. Starting a new run
with larger initial allowances may change the first stage, cutoff,
test grid and allocation. Its random trajectory need not match an
extended run. The stage history and `total_shots` include all restored
work. After an extension the report includes `extra_shots` and, when
`auto_extend` is enabled, the revised `cutoff["sampled_budget"]`.

The file contains cumulative counts, per-order and subgroup results,
the stage history, an experiment fingerprint and a checksum. It excludes
individual trajectories and live simulator state. The estimator rebuilds
the model and checks the configuration before restoring work. Keep the
same software versions, plan, decoder settings, noise, seed, batch size,
confidence, target and sampling options. Incompatible or damaged files
raise an error. The checksum detects accidental damage and does not
authenticate the writer.

Use a single writer per path. A completed stage is flushed to a temporary
file in the same directory and published by atomic replacement. A failed
write raises an error. If interrupted, only the unfinished stage needs
to be repeated. No work is saved before the first successful publication.
Checkpoint files are independent of `FQ_SURGERY_CACHE_DIR` and survive
cache invalidation. The fixed-budget pilot mode does not use checkpoints.

## Forecasting remaining replay work

Use a trusted checkpoint path or the complete staged result dictionary.
Forecasting reads the last completed look without running the simulator
or changing the checkpoint. Older checkpoints lack the planning settings.
Pass the estimator result for those runs. The next saved look adds the
settings automatically.

```python
forecast = qec.forecast_surgery_budget(
    options["checkpoint"], target_width=2.35e-19,
    shots_per_second=1_777_220 / 15.033446,
)
print(forecast["status"], forecast["additional_shots"],
      forecast["additional_seconds"])
```

The example uses draws per CPU second measured on a previous segment.
Measure local throughput for comparable work. Wall-clock throughput
gives wall-clock seconds. Without a rate the time field is null.
Startup and cache costs can dominate small extensions.

The default target is the original interval width goal. An override
only explores another goal. Keep the original target when resuming.
The forecast holds empirical failure rates fixed, rounds projected hits
and reuses the staged allocator, interval method and original tilt grid.
Zero observed failures may lead to optimistic estimates. The forecast
finds a passing partial stage under these assumptions. It cannot guarantee
a minimum sample count or actual coverage of the planning goal.

- `target_met` means the observed width already meets the requested goal.
- `projected` gives additional draws from the current look, including any
  unspent budget. Actual stopping is checked only at complete looks.
  For an exhausted run eligible for extension, add these draws to the
  previous cumulative `extra_shots`. Check the new width and forecast again.
- `tail_floor` means the omitted probability mass prevents further
  sampling from reaching the goal with this cutoff.
- `projected_grid_floor` means the fixed odds tests leave too much
  width at the observed rates even as sample counts grow. Rates may
  change. Do not substitute a new grid in a running experiment.
- `budget_limit` means no crossing was found within the replay cap.

The last three statuses leave projected draws, width and time null.
Only actual observations contribute to the estimator's confidence interval.

## Extending the cutoff before staged sampling

If the omitted tail alone exceeds the requested full width, no amount
of sampling at that cutoff can meet the target. Set `auto_extend=True`
with `target_width` to select a higher cutoff before allocating shots.
For example, start with the distance-seven plan and a budget specified
only through order five.

```python
result = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_five=True,
    target_width=1.25e-18, auto_extend=True,
    shots_by_order=(1, 256, 256, 131072, 2097152, 73728),
    batch_shots=2048, seed=2041,
)
print(result["cutoff"], result["tail_mass"])
print(result["total_shots"], result["target_met"], result["stop_reason"])
```

This example moves from order five to six. The tail falls from about
3.56e-18 to 1.88e-21. A target of 1e-22 requires order seven. The
reduced tail leaves room for statistical uncertainty, but the available
shots may still be insufficient to meet the requested precision.

The estimator computes the original overflow probability using the
independent mechanism rates. If it exceeds the target, grow the range
of the Poisson-binomial recurrence geometrically and sum back from the
overflow bin to find the first higher order with a tail strictly below
the target. Recompute the masses at that cutoff. This avoids subtracting
a nearly unit cumulative probability from one. The cutoff and the
simultaneous error allocation are fixed before the first random draw.

The original `shots_by_order` remains in the result. New sampled orders
share the existing pool. Each new order initially requires one draw,
unless certified. Charge exact singleton enumeration against the same
budget. If the original sampled pool cannot fund one draw per order,
release unused allowances from exact and certified orders within the
original cap. An optional extra fourth-order subgroup requires a spare
draw. A `ValueError` before replay indicates insufficient budget if
even the minimum allocation cannot fit. The cap excludes orders above
the number of active mechanisms.

When requested, `cutoff` reports the initial and final orders, the
original `initial_tail` and the resulting `sampled_budget` before early
stopping. The final tail is `tail_mass`. When the original tail already
fits, only this diagnostic is added. Omitting `auto_extend` keeps the
explicit cutoff and the previous output format.
