# Stratify faults and select CPU or accelerator backends

[Encoded surgery](ENCODED_SURGERY.md) · [Previous](ENCODED_SURGERY_EXECUTION.md) · [Next](ENCODED_SURGERY_CERTIFICATION.md)

## Following a stratified estimate in the source

See the [module map](../../flagquantum/qec/_surgery/README.md) for package boundaries.
Start in [strata.py](../../flagquantum/qec/_surgery/estimation/strata.py). The public function collects
arguments and calls the private implementation. It prepares the problem,
certifies orders and partitions the remaining probability mass before
starting workers. The private `estimation` package divides the remaining work.

- `config.py` validates options and resolves implied settings on a frozen copy.
- `records.py` defines the data passed between stages.
- `resources.py` selects samplers and decoders and checks checkpoint compatibility.
- `orders.py` runs per-order draws and accounts for pilot and staged budgets.
- `report.py` assembles the result after the worker pools close.

When changing an allocation rule, check that pilot draws stay separate from
the final estimate and that the reported interval includes the uncovered
tail. Run the allocation, interval, partition, refinement and checkpoint
tests in `tests/qec` alongside the stratified estimator tests.

## Stratifying by the total number of active mechanisms

For a fixed H, CX and Pauli schedule, use
`estimate_surgery_stratified` to budget each fault count independently.
The example below assumes a one-wire, distance-three plan with two H
gates, ideal Z output zero and the usual PyMatching dependencies including
SciPy.

```python
from flagquantum.experimental import qec

report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    shots_by_order=(1, 700, 250000, 65536, 8192),
    batch_shots=2048, seed=2041, confidence=0.95,
)
for row in report["strata"]:
    print(row["order"], row["exact"], row["mass"], row["contribution"])
print(report["covered_failure_rate"], report["tail_mass"])
print(report["lower"], report["upper"])
```

Entry k of the budget tuple covers exactly k active independent DEM
mechanisms across all decoder lanes. Repeated uses of a lane have
separate fault coordinates. A joint detector and observable flip from
one mechanism counts once. The model uses the same round assembly and
nominal decoder as the importance sampler. Injection and feedback are
unsupported because the set of active lanes must be fixed. Both
`pymatching` and `native` are supported.

The estimator computes the Poisson-binomial count probabilities with
a separate overflow bin. For deterministic checked outputs, if all
subsets of size k fit the budget, it enumerates them and weights them
by their actual probabilities. The raw failure fraction in such a row
can differ from `conditional_rate`. Otherwise it independently draws
subsets with probability proportional to the product of their odds.
Each order has a separate random stream. Changing one budget leaves
the other orders' samples unchanged. Intrinsically random ideal outputs
are sampled jointly to preserve correlations. Impossible counts above
the mechanism count are omitted and `total_shots` reports actual work.

For exact orders one and two the estimator can precompute each mechanism's
packed detector and logical observable flips. The two-fault replay
combines these masks by XOR before passing the result to the same
window decoder. Shared flips cancel. Both faults retain their own
probabilities, including when they affect different lanes. The
enumerator visits every unordered pair of distinct positive-probability
mechanisms once. It generates only one batch of pair indices at a time.

The row's `packed_effects` flag reports use of this optimization.
If the lookup table would exceed 32 MiB, the estimator uses ordinary
Stim replay with the same enumeration budget. The limit covers the
lookup table alone. Batch buffers and the decoder require additional
memory. Sampling and exact higher orders continue to use Stim replay.

During stratified replay, PyMatching can consume complete records
directly in little-endian packed form when every round has a multiple
of eight detectors. This applies to both Stim output and precomputed
effects. The decoder inspects only the current window and uses the
same commit boundaries as the round stream. It skips rows with zero
syndrome in that window and applies corrections to future endpoints
in a private packed copy. Multiple toggles in one byte accumulate by
XOR. Active isolated detectors still raise an error. Unaligned rounds
use the ordinary PyMatching round stream.

With `matching_backend="native"`, the Sparse Blossom packet reader
accepts packed records even when rounds cross byte boundaries. Each
batch starts a fresh syndrome stream. Batches of the same program in
one estimate reuse the native matcher and its bounded window cache.
The handle is private to the estimate and is rebuilt on resume. These
optimizations are independent of the `packed_effects` flag.

For CPU parallelism within a batch, set `decoder_workers` from 2 to 10
with native matching. For example, keep the sampling batch fixed while
varying the decoder thread limit.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 256, 256, 2048, 65536),
    matching_backend="native", decoder_workers=4, batch_shots=2048,
    certify_triples=True, seed=2041,
)
```

The default is one worker. The caller draws faults and builds detector
records in the original order. Workers decode contiguous trajectory
ranges with independent native matchers and window caches. The caller
joins predictions in row order before updating the logical frame. Each
parallel range contains at least two shots to preserve the native
multi-shot matching path. Batches below four shots run on the caller.
Threads are reused across batches and joined before the estimate exits.

The report includes `decoder_workers` only for parallel requests. It is
a limit, not a count of active cores. Additional matchers can increase
memory use, and small batches may run faster serially. Keep the same
`batch_shots` when resuming a checkpoint. The worker limit may change
because it affects only decoding after random draws.

### Experimental Apple GPU matching

For short, byte-aligned windows, use the Metal device with the native
backend. This requires a PyTorch build with `torch.mps.compile_shader`,
an available Apple GPU and the native Sparse Blossom extension. The CPU
remains the default.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 256, 256, 2048, 65536),
    matching_backend="native", decoder_device="mps", decoder_workers=4,
    batch_shots=2048,
    certify_triples=True, seed=2041,
)
print(report["decoder_records"], report["decoder_fallback_records"])
```

Use a compatible plan such as a distance-seven two-H execution with
window 9 and commit 3. The counts refer to lane records processed in
this invocation, including any pilots. A resumed estimate excludes
previously completed stages from these two counters.

On Metal, `decoder_workers` limits the CPU threads for unresolved
records. The default is one. With the default synchronous schedule, the
caller keeps small retries local. For at least
96 unresolved records and multiple workers, the estimator splits the
retries into contiguous groups of at least 48 records. The pool reuses
a private matcher per thread and scatters predictions back to the
original positions. Changing this limit on resume preserves sampling
and does not count a retried record twice.

Set `decoder_pipeline=True` with `decoder_device="mps"` to overlap
CPU retries for one batch with sampling and Metal matching for the
next. For example, keep the same estimator options as above and add
the pipeline flag.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 256, 256, 2048, 65536),
    matching_backend="native", decoder_device="mps", decoder_workers=4,
    decoder_pipeline=True, batch_shots=2048, certify_triples=True, seed=2041,
)
```

The caller runs the Metal kernel and reads its result before submitting
the unresolved rows to the native worker pool. Even a single retry
group can run in the background. At most two batches are in flight.
The estimator applies frames in input order and drains pending work
at the end of each sampling group before interval updates or checkpoint
writes. A retry error propagates to the caller. A restart can switch
the pipeline on or off without changing the random streams. The report
includes `decoder_pipeline=True` only when enabled.

Allow memory for a second batch of lane records and predictions.
Single-batch groups cannot overlap. Measure both schedules for your
workload as scheduling costs can outweigh the savings.

The CPU precomputes shortest paths for each clipped window using the
native integer cost scale. Each path carries the XOR of committed
observable labels and future detector toggles. A Metal thread processes
one trajectory in causal window order. Within each connected component
of the graph without the shared boundary, it minimizes over pairings by
subset dynamic programming. Pair paths can pass through the boundary,
and an odd defect count adds a boundary endpoint. A tie with conflicting
frame updates, an unresolved cost, more than eight defects in a component
or more than 32 defects in a window sends the original trajectory back
to native CPU decoding. The fallback starts with an unmodified record.

Unsupported graph shapes raise an error. Each detector round must
contain a multiple of eight bits. The implementation supports 1 to 30
observables and positive quantized edge weights. In each window the
observable bits followed by the span of carried detector positions from
the commit cut must fit in 64 bits. The sum of squared window sizes
(including one boundary per window) is capped at four million pair
entries per program. Each entry occupies 16 bytes on device.

Measure end-to-end time including table preparation, GPU transfers,
CPU fallback and sampling. Large batches can amortize dispatch costs.
Compare against native CPU decoding with the same sampling configuration
and inspect the fallback fraction before selecting a device.

### Automatic decoder selection

Set `decoder_device="auto"` with native matching to select CPU, CUDA
or Metal. The default remains CPU. Explicit devices retain their original
requirements and never switch to another device under this policy.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 32, 32, 64, 1048577),
    direct_four=True, batch_shots=8192, seed=2041, matching_backend="native",
    decoder_workers=4, decoder_device="auto", decoder_pipeline=True,
)
print(report["decoder_device"], report["decoder_auto_reason"],
      report["decoder_auto_cpu_records"])
```

The initial policy targets a single deterministic lane with a successful
directed fourth-order partition. It counts the fixed fourth-order budget
and the fifth-order budget if the fifth-order partition succeeded.
Adaptive reallocation, sequential stopping, other layouts and unavailable
accelerators stay on CPU. A requested pipeline runs only when an accelerator
is selected. Operator selection remains independent and explicit.

| Device | Minimum batch size | Minimum directed rows with cached tables | Minimum directed rows without cached tables |
| --- | ---: | ---: | ---: |
| CUDA with Triton | 2,048 | 65,536 | 1,048,576 |
| Metal | 8,192 | 65,536 | 1,048,576 |

These are conservative heuristics informed by H800 and Apple M5 runs,
not guaranteed crossover points. The cache check does not build tables
or change hit counters. A CPU choice leaves an empty accelerator cache
empty. Use an explicit GPU call to warm a smaller recurring workload.
Automatic selection does not enable optional FlagOS or FlagGems providers.

`decoder_device` reports the initial choice. `decoder_auto_reason` reports
the initial decision, such as `small_workload`, `cold_tables`,
`cached_tables` or `large_workload`. Before each directed batch, if at
least 2,048 records have been submitted and at least 25% have required
native retry, the remaining directed batches go straight to CPU.
`decoder_auto_cpu_records` counts these bypassed rows only. They are
excluded from `decoder_records` and `decoder_fallback_records`. A run
that starts on CPU reports zero bypassed rows. The retry guard is a
heuristic and does not persist across estimates. Kernel execution errors
propagate to the caller.

### Reusing directed sampling preparations

For directed single-wire, single-lane requests, `estimate_surgery_stratified`
reuses the flattened detector error model and byte-padded probabilities
by compiled program identity. Each call gets independent copies. A second
entry stores fault-count masses and the overflow probability by program
and initial cutoff. Changing the cutoff reuses the model. Plan validation
and schedule dispatch still run on every call.

For deterministic outputs with a sampled fourth order, the estimator
also reuses host preparations for directed sampling. A certificate and a partition occupy
separate entries. The partition includes the packed effects and the
conditional fourth-order and optional fifth-order distributions.
Calls with and without `bound_eight=True` can reuse the same base
partition. Each proof request still consults the independent eight-edge
proof cache. On success the estimator binds the residual to a private
view and updates the fourth- and fifth-order weights. The original
partition stays unchanged. A failed proof can be retried.

The certificate key uses the compiled program identity, matching backend,
window, commit and a digest of the mechanism probabilities. Recompiling
or restoring a program creates a new identity tied to its circuit and
graph. The partition also distinguishes effective length-eight splitting,
support bounds, refinement mode and fifth-order sampling. Changes to
shot budgets can change these choices. Seeds and batch sizes do not
identify a preparation. Calls retain independent generators, decoder
state, mutable report fields and counters. CUDA sampling uses a separate
device cache for conditional tables.

```python
info = qec.surgery_cache_info()
host = info["preparations"]
print(host["entries"], host["bytes"], host["hits"], host["waits"])
```

The shared LRU retains at most 16 entries and 128 MiB of estimated
host data. Accounting includes Python payloads and NumPy backing arrays,
counting shared storage once within each entry. The native Stim model
estimate adds 128 bytes per instruction and the length of its text
representation. This is an estimate of retained data, not a process
memory limit. Accounting excludes cache
bookkeeping, transient builds, live references after eviction and device
allocations. Oversized entries serve the current request without being
retained. Concurrent requests for one key share one build. Exceptions
are propagated to waiters and the next request can retry. Calling
`qec.invalidate_surgery_cache(version=info["version"])` also releases
this layer. The preparations themselves are never written to disk.

### Reusing CUDA sampling tables

With `sampling_device="cuda"`, repeated estimates automatically share
read-only sampling tensors for the same host partition key and concrete
CUDA device index. Torch and Triton can use the same tensors across
changes of seed, batch size and pipeline settings. Each call still creates
its own generator and record counter. A hit skips conditional CDF
construction and the upload of sampling data, including the packed
effects and length-eight tables. Other decoder transfers can still occur.

```python
info = qec.surgery_cache_info()
sampling = info["sampling_tables"]
print(sampling["hits"], sampling["misses"], sampling["bytes"])
```

The ordinary sampling LRU holds at most eight entries and 128 MiB of tensor
storage across all CUDA devices, independently of host preparations and
matching tables. The four length-eight path distributions share the same
compact layout for Torch and Triton. Each row stores only the first edge
at each distinct positive cumulative probability. Normalization happens
before compaction to preserve the original double-precision thresholds
and right-sided search results. Rows with no completion mass are empty.
A large mixed-order partition can evict other entries.
Oversized tables are usable by the current estimate without retention.
Concurrent misses for one key share one build. Uploads finish before
publication, and each consumer records its stream on the shared tensors.
The budget excludes temporary allocations, allocator reserves and tensors
still used by active estimates after eviction. To release this cache
along with the other local layers, call
`qec.invalidate_surgery_cache(version=info["version"])`.

Successful eight-edge proofs use a separate CUDA sampling cache.
`info["proof_sampling_tables"]` reports its occupancy and lookup counts.
It retains up to two complete sets of tensors with a combined limit of
384 MiB per process across all devices. The key includes the identity
of the live host proof, the base partition, the concrete device and
the sixth-order sampling mode. A replacement proof cannot retrieve a
retired proof's tensors. Eviction from the host proof cache can leave
the old device entry resident until its own eviction or invalidation.

For a process pool each worker maintains its own caches. Statistics
and in-memory invalidation apply to the calling process. Close the pool
to release all worker allocations. CUDA allocator reservations can
outlive individual tensors.

### Reusing accelerator matching tables

Metal and Triton reuse immutable pair distances, correction masks and
window plans across calls to `estimate_surgery_stratified` in one process.
Each call still checks the requested runtime and creates its own decoder
state, native retries and counters. The cache key includes the full
decoding graph (including probabilities and labels), ordered detector
widths, window, commit and concrete device type and index. Equivalent
graphs can share tables across seeds, batch sizes and pipeline settings.
When the window strictly exceeds the number of rounds, only the final
cut runs. Such schedules share a table for any valid commit size. A
window equal to the number of rounds can still commit a prefix and
keeps its own key. Automatic routing uses the same rule as replay.

The optional native Sparse Blossom extension builds shortest-path
tables on the CPU before upload. The builder releases the GIL during
the search and preserves integer costs, frame differences and tie
ordering. If the extension or its path builder is unavailable, the
Python search constructs the same packed format. Rebuild the extension
after upgrading to enable the faster builder. This optimization leaves
the matching device, retry policy and Triton compilation unchanged.

```python
info = qec.surgery_cache_info()
tables = info["accelerator_tables"]
print(tables["hits"], tables["misses"], tables["waits"], tables["bytes"])
```

The process holds at most eight entries and 128 MiB of pair and plan
tensors in total across devices. The least recently used entries are
evicted first. This budget excludes graph keys, temporary allocations,
allocator reserves and tensors held by active estimates after eviction.
Concurrent lookups of the same key share one build. Waiters are counted
separately. Failed builds are not retained.

`qec.invalidate_surgery_cache(version=info["version"])` releases the
current version's cached tables along with other surgery cache layers.
It also prevents unfinished builds from repopulating that generation.
Existing callers can finish with their original tensors. Statistics
remain cumulative. Device tables are never written to disk. If a cache
directory is configured, changing the directory or rotating its version
generation prevents reuse of earlier entries.

### Experimental Triton matching

Set `decoder_device="cuda"` for the Triton kernel on the current PyTorch
CUDA device. PyTorch ROCm builds also use the CUDA device interface.
This path needs a compatible accelerator, the optional Triton runtime
with `triton.language.gather`, and the native Sparse Blossom extension.
It does not automatically select a different device. CPU and Metal
estimates do not import the optional kernel.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 256, 256, 2048, 65536),
    matching_backend="native", decoder_device="cuda", decoder_workers=4,
    decoder_pipeline=True, batch_shots=2048, certify_triples=True, seed=2041,
)
print(report["decoder_records"], report["decoder_fallback_records"])
```

Triton shares Metal's 32-defect window limit, native weight scale and
checkpoint rules. The first kernel handles components of up to eight
defects. If it encounters nine to fourteen defects, it marks the trajectory
for GPU replay. A second kernel on the same stream reads the markers
and restarts only those rows from the original packed input. Replaying
from the first window reconstructs earlier frame updates and detector
toggles without copying intermediate state to the CPU. Each launched
kernel runs one program per row. The replay kernel shares one matching
loop across component sizes and selects the number of candidate groups
at runtime. Unused pairs occupy padding slots and contribute zero cost.

A prefix sum gathers defects by component, adding a boundary endpoint
for odd counts. For one or two defects the kernel reads the only
possible pair directly from the path table, including its ambiguity
flag. Three to eight defects use the 105 perfect matchings on eight
slots. Unused slots may pair only with each other. For nine or ten
defects, Triton tries each of nine partners for the last slot and
evaluates the same 105 patterns on the remaining eight slots. This
covers all 945 matchings. For eleven or twelve defects it first chooses
one of eleven partners for slot 11, then matches the remaining ten
slots. The kernel evaluates all 10,395 matchings in 99 groups using
the same eight-slot pattern table. For thirteen or fourteen defects,
slot 13 has thirteen possible partners. Matching the other twelve
slots for each choice covers 135,135 matchings in 1,287 groups.
The kernel compares costs and frame updates across groups, so equal-cost
optima with conflicting frames remain unresolved. Components above
fourteen defects retry on the CPU. Metal retains its
eight-defect component limit.

For multiple windows, a third Triton kernel revisits unresolved rows.
A single cut has no later window in which distinct frames could merge.
The host checks the plan length and skips compilation and launch of
this kernel for single-cut plans without synchronizing the device.
This tie replay handles components with at most twelve defects. It keeps
up to three distinct minimum-cost frame updates, including
observable labels and future detector toggles. Two paths can disagree
at one window and still produce the same final prediction. Each incoming
state advances independently. Equal states merge after each window.
The kernel accepts only a unique final frame. A fourth distinct candidate,
unreachable matching, size overflow or unresolved final tie sends the
original packed row to the native CPU decoder. Metal still retries ties
directly on the CPU.

For single-lane counts on CUDA, only observable 1 affects the final
X frame. The matcher can omit detector components that cannot change
that observable. It follows physical detector edges across the entire
graph, including edges that carry corrections to later windows. The
shared boundary can absorb defects independently. A component is kept
if any edge can toggle observable 1 or any visible detector lacks a
finite path to the boundary in any window. The matching table cache
accounts for both device and host copies of the packed mask.

The full two-observable table has two hard representation limits. It
may contain at most 4,000,000 packed pair-table rows in total, and a
future-detector carry must fit below bit 64 of the native table word.
Crossing either limit on a CUDA two-observable matcher activates the
experimental split-table path.

The split path partitions the physical detector components into the
components that can change observable 1 and their complement. Each
view keeps the original detector order. Only possible window starts
and the end of the record need byte alignment. A window may end
inside a byte because both matching passes mask out later bits.
The two views are disjoint and together
cover every physical detector. If either view would have an empty
detector round, the split is rejected. The same 4,000,000-row budget is
shared by both views. Each split window stores one triangle including
the diagonal. Reversing an undirected path preserves the cost and
the set of possible XOR frame updates. The virtual boundary is the
last endpoint. With `n` endpoints including that boundary, each window
uses `n * (n + 1) // 2` rows plus ambiguity metadata. The host still
builds a square scratch table per window, subject to a 4,000,000-entry
limit on its dense part. Unsplit tables retain their square layout.

For a distance-eleven H-Z-H plan with 24 rounds of 60 detectors per
view, a final-only window uses 2,077,922 rows before ambiguity metadata.
The square layout would require 4,152,962 rows. Both `window=25, commit=3`
and `window=18, commit=8` fit the split budget for this example.

For the distance-eleven two-Hadamard example below, a streaming
alternative is `window=17, commit=7`. The first cut commits seven
rounds and the final cut decodes the remaining sixteen. In each view,
the first 420 projected bits occupy 424 bits after alignment. The two
windows span 1,024 and 960 bits. The shared triangular requirement is
`1025 * 1026 + 961 * 962` rows, plus ambiguity metadata. The table
budget and certification are independent checks. A shorter window
can require more tables because overlapping cuts repeat detectors.

A full decode runs both projections on the current CUDA stream and XORs
their final frame predictions. An ambiguity or unreachable matching in
either view marks the complete row for a native CPU retry from the
original unpacked record. A single-lane count runs only the view that
can change observable 1 and skips the complementary launch. The other
view is still checked when the tables are built, so it cannot hide an
impossible syndrome that would make that optimization unsound.

CPU retries start from the original records. For CUDA single-lane
counts, native multi-shot decoding solves components independently,
so the retry worker applies the same mask to a private copy. The
decoder keeps the full graph, weight quantization, edge order and
window schedule. A single retry from a larger batch retains the two
copies used to preserve multi-shot semantics. A true single-shot solve
can combine components and keeps all detectors. Full predictions also
keep all detectors. The host mask only reduces retry work and does
not affect which rows are sent back by the device.

For projected CUDA counts with at least 4096 records per batch and
up to 256 detector bytes per record, matchers can reuse native decisions
across estimates, including runs with different seeds. The split path
raises this width to 512 detector bytes. On the first eligible CPU
retry, a cold matcher allocates a table on the GPU. It stores the
projected detector bytes and the predicted observable 1 bit. A
subsequent unresolved row must match every projected byte before the
GPU can use that bit. Hash collisions can evict entries. The current
record supplies its own actual frame and baseline. Full predictions
and small batches bypass this table.

Sharing requires the same process, device, CUDA stream, decoding graph,
round widths, window, commit length, edge budget and projection mask.
A matcher skips its attached table on other streams. A row hit counts
as a device decision. CPU retry counts can vary with device assignment,
previous estimates and when prior batches finish. Misses still use the
native decoder, including its handling of equal-cost choices.

Each table has 32,768 slots and an array of writer indices. At 90
detector bytes these tensors use 2.97 MiB. The process retains up to
four tables within a separate 16 MiB LRU budget. The
`decision_tables` entry in `qec.surgery_cache_info()` reports table
lookups and retained tensor bytes. Its hit count measures table reuse,
not individual row matches. Calling `qec.invalidate_surgery_cache`
with the current version clears local cache references. Active matchers
can finish with tables they still hold, even after eviction. Persistent
workers have their own caches, released when the pool closes.

The shared path table stores one representative frame for each pair
and up to two XOR differences from that frame. A single difference
that fits in 31 bits stays in the ambiguity field. A wider difference
or a pair of differences uses one extra row in the same window table.
These rows count toward the table limit and cache size. An overflow
marker records more than three distinct optimal path frames.

Equal-cost matching alternatives contribute a union of possible frames.
Independent paths in one matching instead combine by XOR. For example,
two independent paths with the same three choices can produce four
distinct results. In that case replay falls back to native decoding.

For 512-slot matching blocks on NVIDIA compute capability 9.0, the
three matching passes use two warps per program. Other block sizes
and targets keep four warps. The block still covers the same detector
slots and matching candidates.

The split-table path is experimental evidence for the two-observable
CUDA workflow in this guide. It does not establish universal support
for arbitrary detector graphs, hardware timing, or production-level
fault tolerant quantum computing. A CPU result remains semantic
validation and is not device-performance evidence.

For a device check, run
`python -m pytest -q tests/qec/test_surgery_triton.py -m gpu`
with interpreter mode disabled. Check for skipped tests and compare the
full output against the native CPU reference before timing a new target.
In a separate process, use
`TRITON_INTERPRET=1 python -m pytest -q tests/qec/test_surgery_triton.py -k interpreter`
for CPU semantic checks. The estimator rejects interpreter mode for
a device request. Offline compilation and interpreter tests provide no
device throughput measurements.

### Parallel directed fault sampling

On a certified directed fourth-order partition, set `sampling_workers=4`
in `estimate_surgery_stratified` to prefetch fault IDs on four CPU
threads. The same pool handles directed fifth-order and length-eight
draws when available. Ordinary draws and exact strata are unchanged.
This option works independently of the decoder device and retry pool.

The default (`0`) preserves the original per-group stream and report.
Values from 1 to 32 select `sampling_stream="directed-batch-v1"` and
report the requested `sampling_workers`. Use 1 as the inline reference.
Each batch has a separate generator keyed by seed, order, pilot or
inference stage, subgroup and batch index. A fixed seed can therefore
give different results when switching from zero to a positive value.
Keep the batch size and stream mode fixed for checkpoint resume.
Changing between positive worker counts preserves draw order, including
partial final batches, and permits reuse of the same checkpoint.

The sampler queues at most twice the worker count in batches, separate
from decoder queues. Budget host memory for those IDs and concurrent
rejection draws. Thread contention and small groups can limit throughput.

### Experimental single-device CUDA fault sampling

To sample, pack and decode on the current CUDA device, pass these options
to `estimate_surgery_stratified` with an eligible distance-seven plan:

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6,
    shots_by_order=(1, 32, 32, 64, 65537, 196608),
    direct_five=True, batch_shots=8192,
    matching_backend="native", decoder_workers=4,
    decoder_device="cuda", decoder_pipeline=True, sampling_device="cuda",
)
```

For fourth order alone use `direct_four=True` and omit the final budget.
The sampler requires a certified single lane with two observables and a
directed partition for orders four and five when requested. To sample
order six, keep `direct_five=True` and append a seventh budget entry,
for example `shots_by_order=(1, 32, 32, 64, 65537, 196608, 262144)`.
Leave `sampling_workers` and `effect_backend` at their defaults.
For adaptive allocation or staged stopping, supply an explicit
`decoder_devices` tuple, even for a single GPU. CUDA can extend the
cutoff through order six with `auto_extend=True`. Higher automatic cutoffs and
checkpoint resume still require CPU sampling. The fixed distance-eleven
case below can explicitly sample order seven. Incompatible options raise an error.

The host prepares conditional CDFs and the packed effect table. A private
Torch generator draws double precision uniforms on the device. Tensor
operations select window proposals, reject invalid edge sets, sample
length-eight paths and resolve parallel mechanisms. Fifth-order draws
include the mixture with one invisible mechanism. Device indexing and
XOR pack the effects directly for the decoder. Rejection and variable
mixture sizes still synchronize with the host. Ambiguous syndromes use
native CPU retries. The length-eight sampler stores four compact double-precision
CDFs with per-state offsets and original edge indices, in addition to
the transition table.

By default, order six samples the full distribution conditional on exactly six
faults. Each distinct mechanism subset has weight proportional to the
product of its six odds. The host builds six normalized suffix tables
from the same recurrence used for CPU draws. The device uses independent
double-precision uniforms to select increasing mechanism indices by
inverse CDF, including mechanisms with no visible effect. The sampler
skips zero-probability entries. Both kernels use Torch for these draws.
The Triton path fuses the six effect lookups and XORs. The sixth-order
row has one failure count and no directed subgroups.

### Refining fourth-order CUDA draws

Both the estimator and the single-host process pool accept
`refine_four=True` for the first-edge compatibility test and
`refine_four="pair"` for the additional second-edge test. The
conditional index selected by `"direct"` remains CPU-only. Use
`bound_eight=True` independently to exclude certified corrections
from the length-eight group. For example, inside a CUDA pool:

```python
report = pool.estimate(
    plan, expected="0", noise=1e-6, seed=2041,
    shots_by_order=(1, 32, 32, 64, 209715201),
    batch_shots=100000, sampling_kernel="triton",
    direct_six=True, refine_four="pair", bound_eight=True,
    target_width=1e-19, auto_extend=True,
)
print(report["paired_four"], report["bound_eight"], report["target_met"])
```

The host computes the same proof and subgroup masses as in CPU
sampling. Inspect the returned flags to check which tests succeeded.
The device draws either three successors of the first edge or two
successors of a pair starting at the same detector. It excludes overlap
before resolving parallel mechanisms. The Triton kernel filters and
compacts projected proposals in draw order. For a successful eight-edge
proof the device selects a surviving word by its cumulative weight and
resolves all four original mechanisms conditionally. The same restrictions
apply to lifted fifth- and sixth-order draws.

Each device stores its own tables. A successful eight-edge proof adds
16 bytes per surviving word. A hit in the proof sampling cache skips
uploading the residual. First use and cache misses still pay setup costs. Compare complete estimates at the same
width target. For staged runs the pool also accepts `tilted=True` or
`tilted="multiscale"` to use the corresponding odds tests.

### Certifying the leading order at distances nine and eleven

For a single deterministic two-observable lane, fixed budgets can
extend the triple certificate. Use a two-Hadamard plan at distance nine
or eleven and choose a window wide enough for the proof. The example
uses a full record at distance eleven. For the same circuit and noise,
try `window=17, commit=7` for two cuts and check the certificate again.

```python
d = plan["distance"]
k = (d + 1) // 2
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-8, matching_backend="native",
    window=11 if d == 9 else 24, commit=3, seed=2041,
    direct_five=True, direct_six=(d == 11),
    shots_by_order=(1,) + (8,) * (k - 1) + (65536,),
    batch_shots=4096, sampling_device="cpu",
)
print(report["triple_certificate"].get("corrected_through"))
print(report["strata"][k].get("subgroups"), report["upper"])
```

Each cut must separate the commit from unseen detectors by more than
`2*t` edges. Distinct boundary labels must also be farther apart than
`2*t`. Every window must satisfy `t * max_cost < (t + 1) * min_cost`
with a numerical margin. A successful extension records
`corrected_through=t` and uses the zero-fault reference through that
order without consuming samples. The code distance alone cannot certify
a particular decoder, noise model or window schedule.

When the checked component has shortest boundary paths of length
`2*t + 1`, the sampler counts each distinct set of `t + 1` edges on
such a path once. Its complement is correctable, so `path_flip` has
the opposite logical outcome. Fewer distinct visible edges give
`corrected`. Only `residual` consumes draws. Its confidence interval
and the unsampled higher-order tail still contribute to the upper bound.
A zero residual count does not establish a zero failure probability.

CPU sampling remains the default. For one GPU, set
`decoder_device="cuda"` and select the proposal device separately.

| Sampling device | Leading-order residual | Effect packing |
| --- | --- | --- |
| `cpu` | NumPy on the host | NumPy by default |
| `cuda` | Torch on the decoder device | Torch or fused Triton XOR |

For fixed CUDA sampling, end the budget at the leading order or append
one ordinary order. To spend 131,072 draws across both orders, replace
the budget in the example with
`shots_by_order=(1,) + (8,) * (k - 1) + (126976, 4096)` and set both
`sampling_device="cuda"` and `decoder_device="cuda"`. Keep
`direct_six=(d == 11)`. At distance nine this samples all of order six
conditionally on six faults. At distance eleven it does the same for
order seven. The suffix CDF includes hidden and parallel mechanisms,
excludes zero-probability padding and selects distinct mechanism IDs.
The additional order has its own random stream.

To evaluate the tradeoff, add `tail_mass` to the sum of the stratum
upper contributions, capped at one. The new order replaces part of the
tail with a confidence interval. Both sampled rows now share the error
budget, so the leading interval can widen even with unchanged samples.
Compare complete bounds at a fixed cost before choosing a cutoff.


The CPU still certifies the lane and computes exact masses. The GPU
draws visible mechanisms by odds, rejects repeated projected edges and
shortest-path subsets, then passes packed effects directly to the decoder.
Here `sampling_kernel="triton"` only fuses packing. Compare distributions
across CPU and CUDA, as their random streams differ.

Check `sampling_records` against the total draws across sampled orders. For this device path,
`resident_detector_records` includes retries and `device_counted_records`
excludes them. Check `decoder_fallback_records` for native retries across
all orders, including the reference. Adaptive budgets, target widths and
multi-device decoding retain their existing partitions. Missing proofs
can leave order five on ordinary CPU draws. CUDA sampling requires a
supported directed partition and fails if none is available.

### Directing sixth-order samples to unresolved cases

Set `direct_six=True` on `estimate_surgery_stratified` or
`SurgeryProcessPool.estimate` to request the fifth-order partition and
sample only the unresolved part of order six. The distance-eleven
case above can certify order five in full with fixed budgets. The
construction below requires a certified fifth-order partition and
supports fixed budgets, pilot allocation and staged stopping, including
automatic extension to order six. For example:

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, direct_six=True,
    shots_by_order=(1, 32, 32, 64, 65537, 196608, 262144),
    batch_shots=8192, matching_backend="native",
    decoder_device="cuda", decoder_devices=(0, 1), sampling_device="cuda",
)
print(report["directed_six"], report["strata"][6]["subgroups"])
```

A visible mechanism projects onto the detector component carrying the
checked observable. Given six faults, three or fewer visible mechanisms
are covered by the triple certificate. Four visible mechanisms can be
paired with two distinct invisible ones, and five with one. The sampler
uses the existing fourth- and fifth-order proofs for those projections.
It keeps every six-visible subset in the sampled group. The relative
weight of a projection includes the sum of products of odds over its
possible invisible extensions.

The three subgroups are `path_flip`, `residual` and `corrected`.
Only `residual` consumes samples. Its mixture probabilities follow the
conditional mass of each remaining class. Its failure count is a binomial
observation within that group. Use the weighted `conditional_rate` and
interval of the whole row to interpret order six. Dividing the raw
failure count by the row budget ignores the two exact contributions.
A smaller sixth-order interval may have little effect on the overall
width when other orders dominate. Mixture selection also adds work.

### Triton sampling kernels

Set `sampling_kernel="triton"` alongside `sampling_device="cuda"` to
fuse conditional binary searches, edge projection, ordering and rejection
tests for each proposal batch. A second kernel follows all four transitions
of a length-eight path and resolves the mechanism for each selected edge.
The default `sampling_kernel="torch"` uses the original tensor operations.
Both paths use the same Torch uniform draws and preserve the order of
accepted candidates. The Triton sampler computes a prefix sum within
each tile of 128 proposals and uses cumulative tile counts to compact
the accepted rows in order. At low acceptance, consecutive draws can
reach the same proposal limit. The Triton sampler groups up to four
such rounds, retaining each original random draw and reading the last
two cumulative counts together. The penultimate count verifies that
the final draw still needed the full limit. If the draw should have
shrunk or sampling should have stopped, the sampler restores its private
generator and repeats the first round alone. This trades temporary
storage for fewer host waits. Other rounds read one count at a time.

A stable sort groups fifth-order
mixture rows and transfers both group boundaries together. A Triton
kernel gathers and XORs all four or five packed effects in one launch
per batch without materializing intermediate packed rows. The single-lane
CUDA decoder uses the retry count
already returned by its summary for fixed-size retry selection.
The fused path requires Triton and incurs a first-use compilation cost.
Its report adds `sampling_kernel="triton"`.

Without `decoder_devices`, the report identifies
`sampling_stream="torch-cuda-group-v1"`.
`sampling_records` excludes the exact baseline included in
`decoder_records`. Keep the software stack, hardware, seed and batch size
fixed for repeatability. CPU and CUDA streams differ. To check decoder
parity, capture the sampled mechanism IDs and replay those same batches
on CPU as in [the device sampling tests](../../tests/qec/test_surgery_device_sampling.py).

### Experimental directed replay across local CUDA devices

Pass a nonempty tuple of distinct visible CUDA indices to
`decoder_devices`. For example, use a deterministic single-wire plan
at distance seven with two Hadamard gates.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, seed=2041, direct_four=True,
    shots_by_order=(1, 32, 32, 64, 1048577), batch_shots=8192,
    matching_backend="native", decoder_device="cuda",
    decoder_devices=(0, 1), decoder_pipeline=True, decoder_workers=4,
)
print(report["decoder_distribution"]["shards"])
```

This path requires NumPy effects and a successful directed fourth-order
partition with one final lane and two observables. It also distributes
directed fifth-order batches when enabled. By default the caller draws mechanism
IDs from the per-group stream. Device threads receive disjoint batches
in round-robin order, gather packed effects on the host and match on their
assigned devices. The caller sums integer failures before computing group
rates and confidence bounds. Changing the device tuple leaves the draw
order and batch boundaries intact. Keep the same seed and batch size
for parity checks. Ordinary groups and the zero-fault baseline use CPU.

For device-local sampling, add `sampling_device="cuda"` and optionally
`sampling_kernel="triton"` to the example above. Each device draws
mechanisms, packs their effects, decodes and counts failures locally.
The host collects counts and processes unresolved records. Proposal
counts and mixture boundaries still require host synchronization.
Each device retains its own sampling and matching tables.

An explicit device tuple, including `(0,)`, selects
`sampling_stream="torch-cuda-batch-v1"` with CUDA sampling.
A private generator is seeded by the run seed, order, subgroup and
batch index. Rejections in one batch cannot shift another batch's draws.
To compare runs, keep the GPU model, software, seed and batch size fixed.
Change only the tuple of indices. Omitting the tuple preserves the
original single-device group stream and can produce different samples.
The total and per-shard `sampling_records` exclude the exact baseline,
as does `decoder_records` for explicit device tuples.

The implementation uses one host process, one submission thread per
device and a shared native retry pool bounded by `decoder_workers`.
Within one estimate, all devices reuse the compiled program's graph
topology for CPU retries. Each CPU thread keeps its own native matcher
across batches from different devices. Each retry creates a fresh
syndrome stream. Device counters and batch ownership remain separate.
At most one batch per requested device is outstanding on average, or
two with pipelining. With multiple explicit devices, CUDA sampling and
`decoder_pipeline=True`, each device can start its next assigned subgroup
without waiting for the other devices to finish the preceding one.
This includes the transition from fourth to fifth order. Only range
descriptors are queued ahead of time. Each device still processes batches
in its original order and the host reduces results in subgroup order.
A short group can leave some devices idle. All
devices retain full matching tables. Device indices are local to the
visible set and can be reordered. The API rejects invalid indices and
does not select a replacement device after failure.

`decoder_records` and `decoder_fallback_records` aggregate directed rows
and native retries for this invocation. `decoder_distribution` reports
one process, the data-parallel ownership model and each device's batch,
record and retry counts. No distributed process group is required.
A larger device count does not increase the maximum supported graph
size. Host draws, memory transfers, retry work and setup can limit
throughput. Measure a single-device tuple first using the same total
workload and compare complete estimates before interpreting timings.

### Reusing CUDA processes for directed estimates

For repeated runs, the experimental `SurgeryProcessPool`
starts one Python process per visible CUDA index you supply. The regular
estimator keeps its single-process default. Run this example in a Python
file with an importable main module. The guard prevents spawned workers
from starting their own pools.

```python
import flagquantum as fq
from flagquantum.experimental import qec


if __name__ == "__main__":
    circuit = fq.Circuit(1).h(0).h(0)
    resources = qec.optimize_surgery_resources(
        circuit, distances=(7,), parallelism=(1,),
        physical_qubit_budget=100000, error_budget=0,
        physical_error=0, raw_state_error=0,
    )
    plan = qec.compile_surgery_execution(circuit, resources)
    with qec.SurgeryProcessPool((0, 1), decoder_workers=4) as pool:
        for seed in (2041, 2042):
            report = pool.estimate(
                plan, expected="0", noise=1e-6, seed=seed,
                shots_by_order=(1, 32, 32, 64, 262145, 786432),
                split_eight=True, bound_four=True,
                batch_shots=100000, sampling_kernel="triton",
            )
            print(report["upper"], report["decoder_distribution"]["shards"])
```

The pool requires the same certified plans as CUDA device sampling,
native matching and pipelined CUDA decoding. A five-entry budget selects
directed order four, a six-entry budget adds directed order five and
a seven-entry budget adds conditional sampling at order six.
The sampling kernel defaults to `"torch"`. The total CPU retry thread
budget defaults to one per device and is divided as evenly as possible
among processes, with one to ten threads each.

Calls on a pool run serially. Each process receives the plan and maintains
its own tables. Global batch indices determine ownership and random streams
as in the explicit device tuple above. Even an idle process contributes
a zero count when the parent combines subgroup failures. The report gives
the process count in `decoder_distribution["world_size"]` and the per-process
thread budgets in `workers_per_rank`.

To tune CPU retries, compare pools with different total thread budgets
under the same CPU quota. For example, on two GPUs, compare
`decoder_workers=4` and `decoder_workers=8` if the host has spare cores.
Warm each pool with the same plan and proof options before timing.
Alternate which pool runs first for each seed, keeping the batch size,
sampling kernel and stopping rule fixed. Compare complete call times
and check the interval endpoints, shot counts and total
`decoder_fallback_records`. A small fraction of retries can still delay
a batch while the GPU waits for the CPU. If profiling, separate the
wait for queued device work from the time to copy retry rows to the
host. CPU retries can overlap subsequent batches, so adding thread
times to GPU times overstates elapsed time.

For a fixed total cost, pass `adaptive=True` to `pool.estimate` to use
an independent pilot when the sampled budget can fund it. Pilot draws
count toward `total_shots` and are excluded from inference. Alternatively,
pass `target_width` for staged allocation using time-uniform confidence
sequences. This takes precedence over the pilot. For example, inside the
same context manager:

```python
report = pool.estimate(
    plan, expected="0", noise=1e-6, seed=2041,
    shots_by_order=(1, 32, 32, 64, 2621441, 7864320),
    batch_shots=100000, sampling_kernel="triton", target_width=6e-18,
)
print(report["total_shots"], report["stop_reason"], report["stages"][-1]["width"])
```

The target applies to the full interval including the omitted tail.
Check `target_met` before interpreting a run that consumed its budget.
Each stage uses only earlier observations to choose the next allocation.
Within an adaptive subgroup, a free process claims the next batch from
a shared counter. The parent checks coverage and combines failure counts
before releasing the next subgroup. Per-device counts can vary with load.
With the same hardware and software, seed and batch size, the batch
streams match the explicit device tuple regardless of which process
runs them. Small groups can leave devices idle and frequent barriers
can cost more than the saved sampling work. Fixed runs retain round-robin
assignment and cross-subgroup pipelining.

To check the omitted tail before spending the sampling budget, pass
`auto_extend=True` with `target_width`. Start at order four with five
budget entries. For example, inside the same pool:

```python
try:
    report = pool.estimate(
        plan, expected="0", noise=1e-6, seed=2041,
        shots_by_order=(1, 32, 32, 64, 10485761),
        batch_shots=100000, sampling_kernel="triton",
        target_width=6e-18, auto_extend=True,
    )
except ValueError as exc:
    print(exc)
else:
    print(report["cutoff"], report["tail_mass"], report["target_met"])
```

When the fourth-order tail is at least the target, CUDA checks order
five and then order six if necessary before drawing any samples. The
sampled orders share the original sampling budget. The report preserves
the requested `shots_by_order` and records the selected order in `cutoff["final"]`.
A six-entry budget starts the check at order five. For example,
change the target above to `1e-19` to request a width below the fifth-order
tail for this plan. This selects order six. A seven-entry budget starts
at order six.

If the sixth-order tail is at least the target, no width remains for
sampling uncertainty. The estimator raises `ValueError` with the tail and
target. When all workers agree on that rejection, the pool remains usable.
Increase the target or use CPU sampling with automatic cutoff extension
for higher orders. Passing the tail check still leaves statistical
uncertainty, so inspect `target_met` after sampling. With the default
`auto_extend=False`, the original cutoff is retained and a tight target
can consume the entire budget.

The default 300-second timeout applies separately to startup responses
and each group of replies. A worker failure, timeout or disagreement
closes the pool and raises an exception. Start a new pool to retry.
Include startup and replicated memory costs when deciding whether to
use this single-host option.

### Experimental FlagOS and FlagGems support

Set `decoder_device="flagos"` with `matching_backend="native"` to select
the current Torch-FL device through the platform registry. The vendor
Triton driver must support that device, the kernel operations above and
the current device index. Installing Torch-FL alone does not establish
kernel compatibility. A missing platform raises a capability error.

Independently, `effect_backend="flaggems"` requests strict registration
of ATen `index_select` on the device reported by FlagGems. The default
is `"numpy"`. For example, use the distance-seven single-lane plan with
a successful triple certificate and directed fourth-order sampling.

```python
report = qec.estimate_surgery_stratified(
    plan, expected="0", noise=1e-6, shots_by_order=(1, 32, 32, 64, 513),
    matching_backend="native", decoder_device="cpu", direct_four=True,
    effect_backend="flaggems", batch_shots=127, seed=2041,
)
print(report["effect_vendor"], report["effect_device"], report["effect_records"])
```

The packed table is transferred once per call. Each batch gathers one
row per selected fault and XORs the rows on device using PyTorch.
This applies to packed exact
orders one and two and directed orders four and five. Ordinary sampling
stays on CPU. A missing table or unavailable operator raises an error.
`effect_records` counts rows gathered in this invocation, including pilot
batches. A completed checkpoint can report zero. Operator registration
and row counts alone do not establish vendor kernel execution or speedup.
Use a device profiler to verify dispatch and account for transfers.

When lookup and matching use the same device type and index, packed
detector rows stay on that device. Set `decoder_device="flagos"` or
`"cuda"` in the example above to use a compatible Triton device.
Triton reads a contiguous detector view or a device-local copy. Metal
takes a private device copy because it writes carry bits into the input.
Ordinary replay returns observables and predictions to the host.
Only unresolved detector rows return for native retries. CPU matching or a different
device retains host staging. This optimization also applies with
`decoder_pipeline=True`.

With FlagGems and accelerator matching, `resident_detector_records`
counts detector rows passed directly from lookup to matching, summed
over lanes. `resident_retry_records` counts the subset copied back for
CPU retry. Both exclude restored checkpoint work. Ordinary sampling
can increase `decoder_records` without increasing either counter.
These counts measure routing, not physical bus traffic or elapsed time.

For directed fourth- and fifth-order sampling on one deterministic
wire with one final lane, the matching device also compares observable
1 against the prediction and the no-fault result. It returns two
32-bit integers per batch, the failure count for resolved rows and the
number of unresolved rows. The latter rows return with their packed
observable byte for native decoding and counting on CPU. A batch still
synchronizes to read the summary. Compacting retries may also synchronize.

`device_counted_records` counts rows included in these device reductions
during the current call. It excludes CPU retries and exact enumeration,
which needs individual failure flags for probability weighting. For a
purely directed set of resident batches, adding `resident_retry_records`
to this count gives `resident_detector_records`. These counters do not
measure wall-clock speedup.

Run `python -m pytest -q -rs tests/qec/test_surgery_flagos.py` on the
target. Check the FlagGems and Torch-FL tests separately for skips.
The Metal stub exercises PyTorch operations and estimator wiring only.

For an end-to-end comparison, use identical per-order budgets, seed,
noise, window, commit, batch size and sampling options. Keep separate
checkpoints for different backends. Inspect `triple_certificate`,
`conditional_four`, `directed_five` and `bound_eight` to see which
checks and samplers were active. If a previous native run fell back to
ordinary sampling and the new run certifies the first three orders,
start a fresh checkpoint because the sampling allocation changed.

For example, the distance-seven two-H execution model at noise 1e-6
has 12,567 mechanisms. A budget of 78,958,461 for entry two covers all
pairs. The required budget depends on the compiled schedule, so check
`report["strata"][2]["exact"]` before interpreting a zero count.
Pair coverage alone does not bound the contribution from triples or
higher orders.

The reported `conditional_lower` and `conditional_upper` are two-sided
Clopper-Pearson limits with Bonferroni correction over sampled orders.
Exact orders have zero interval width. Multiplication by `mass` yields
the per-order contribution bounds. The top-level bounds sum these
limits and include all unexamined probability in the upper bound.
`covered_failure_rate` estimates only the sum through the cutoff.
Zero observed failures can still leave a large upper bound in a
high-probability stratum. Set budgets before sampling. Repeatedly
increasing budgets in response to observations requires a separate
coverage analysis.
