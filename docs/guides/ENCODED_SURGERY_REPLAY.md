# Stream detector records and replay native windows

[Encoded surgery](ENCODED_SURGERY.md) · [Previous](ENCODED_SURGERY_FACTORIES.md) · [Next](ENCODED_SURGERY_CACHES.md)

## Reusing compiled windows and measuring native CPU service

The patch VM and its online decoder reuse compiled sliding windows.
A program owns the graph, detector adjacency and the farthest nonboundary
endpoint at each detector. The latter preserves the rule that an unseen
endpoint postpones a decision. Within one graph, cache keys include the
left edge, commit boundary, visible right edge and backend. Each worker
retains at most 64 windows and 32768 matching edges per graph per backend. Oversize
windows are compiled without retention. The mutable solver is local to
the calling thread. Frames, syndrome rows and carry bits belong to each
stream. The syndrome byte limit covers the detector buffer separately.

PyMatching remains the default. Select `matching_backend="native"` in
the hybrid VM or distance selector to use FlagQuantum's bundled C++
Sparse Blossom solver. Both VM and selector examples expose
`--matching-backend native`. After rebuilding the extension, each
native push copies a binary detector block into the C++ stream. Window
selection, clipping, matching, parity transfer and buffer compaction
run with the Python interpreter lock released. Each worker owns its
graph cache. A graph mutex serializes access to shared solver arenas.

Up to 64 combined logical and carry labels fit in the native mask.
Wider windows recover parity by tracing matched paths through the
bundled search graph. This covers the 82-label distance-5 injection
window. The standalone Sparse Blossom batch API keeps its 64-label
limit. Wide windows require extra search storage beyond the syndrome
buffer. The dense input path makes one Python call and byte copy per detector block.

```sh
python -m examples.qec.surgery_calibrate --distances 3 5 --backend native \
  --samples 100 --warmup 10 --cycle-ns 1000 --output native.json
python -m examples.qec.surgery_throughput --distance 3 --backend native \
  --batch 1024 --repeats 128 --workers 1 2 4 --trials 5 --output cpu.json
```

Calibration reuses the same graph across samples. Warmup populates the
cache. Recalibrate when switching backends or changing builds. A timing
profile controls the simulated service costs. The matching backend
selects the solver that actually decodes sampled histories. Configure
both when evaluating a deployment. The one-shot statistics below sum
all timed push and finish calls within each trial before taking the
higher empirical 95th percentile. They exclude graph preparation,
simulator sampling, stream construction and transport.

Historical measurements before moving the window loop to C++

| Distance | Previous PyMatching P95 | Cached PyMatching P95 | Python-managed native P95 |
| ---: | ---: | ---: | ---: |
| 3 | 2576.29 us | 74.42 us | 67.30 us |
| 5 | 19063.75 us | 149.54 us | Unsupported |

On the same ARM64 host, a separate replay alternated cache-disabled and
warm-cache runs on identical detector rows. Without retention the window
compiler accounted for 72.4% of measured stream time at distance 3 and
63.0% at distance 5. That timer excludes lazy initialization in the
first decode call. The cache also avoids that repeated initialization.

The throughput command pre-samples one batch, compares each worker's
predictions against uncached PyMatching, warms all worker-local caches
and synchronizes workers with a barrier. The same total number of
replays is split between real threads. The timed interval covers stream
construction, input pushes and final decisions. Results are median
injection trajectories per second over five trials.

Historical throughput with Python-managed windows

| Distance | Backend | Shots per batch | One thread | Two threads | Four threads |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | Native | 1 | 17370 | 15697 | 13509 |
| 3 | Native | 1024 | 703889 | 1308404 | 1784901 |
| 3 | PyMatching | 1024 | 800926 | 815771 | 718676 |
| 5 | PyMatching | 512 | 119338 | 118462 | 109280 |

Threading helped the large native batch on this host. It reduced
throughput for single-shot replay. These figures exclude fresh detector
generation and do not establish closed-loop hardware timing. In the
two-synchronized-T scheduling check, the earlier distance-3 native profile
gave 63 cycles at 1 microsecond per cycle and 4 at 10 microseconds,
with two streaming decoder lanes and one cycle of controller latency.
Only the latter met the five-cycle deadline. The original profile in
this comparison was remeasured before the change on the same host.

## Native streaming measurements

On the ARM64 development host with Python 3.12.14, Stim 1.16.0 and
PyMatching 2.4.0, 100 single-shot injection trials after ten warmups
gave these whole-stream times. Both backends used seed 2026 and noise
0.001. Host scheduling affects tail latency.

| Distance | PyMatching median | PyMatching P95 | C++ median | C++ P95 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 75.46 us | 80.29 us | 12.54 us | 33.67 us |
| 5 | 163.71 us | 375.87 us | 41.63 us | 98.50 us |

Native trajectories per second with the same replay procedure

| Distance | Batch | Replays per trial | One thread | Two threads | Four threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 2048 | 83538 | 26806 | 13008 |
| 3 | 1024 | 128 | 755973 | 1205417 | 2056050 |
| 5 | 512 | 48 | 101486 | 161507 | 260926 |

For two simultaneous T requests, two streaming decoders and one
controller cycle, simulated worst responses at 1, 5 and 10 microseconds
per cycle were 32, 4 and 3 cycles at distance 3 and 94, 9 and 4 at
distance 5. These simulations use per-segment P95 service times.
They exclude device I/O and do not guarantee hardware deadlines.

A separate replay checked injection, CX, H and storage at distances
3, 5 and 7 with noise 0.003, windows of 9 and 5 rounds and commits
of 3 and 1 respectively. All 98304 trajectories agreed with PyMatching
on final logical frames. Commit positions, decision counts and peak
buffer dimensions agreed after each push. Both matchers use the same
underlying decoding algorithm. This check measures implementation
agreement and does not establish a logical error threshold.

## Packed native syndrome input

Native hybrid probes group consecutive detector rounds up to the next
possible commit, flushing any partial group when the VM requests a
prefix or a final result. Rounds still enter the matching window in
order. A deferred commit retries as soon as another round arrives.
Multi-shot probes can use Stim's detector-major packed records directly.
Single-shot probes pack detectors across round boundaries. The private
stream interface also accepts individual dense rows.

The native packet uses little-endian bits with zero padding at the end
of each row. Each packet carries its round widths separately. The decoder
checks the total width, payload size, padding and fixed buffer capacity
before consuming any rounds. Fixed-capacity windows use one byte per shot
and detector. The capacity check accounts for intervening commits.
Dynamic native windows retain sorted detector indices.

To time ready-to-consume single-shot packets, rebuild the C++ extension
and run the following command. Omit `--packed` to time dense pushes.

```sh
python -m examples.qec.surgery_calibrate --distances 3 5 --backend native \
  --packed --samples 300 --warmup 20 --cycle-ns 1000000 --output packed.json
```

The calibration planner replays zero events to locate prefix decisions
from graph topology and round widths. It merges the terminal readout
with the last segment. The profile records the input mode in `packed`.
The measured interval includes pushes and final decoding. It excludes
packing, sampling, transport, graph construction and stream creation.
A VM requesting intermediate prefixes can cause extra packet flushes.

A separate paired ARM64 replay rotated the execution order of three
input paths on identical injection samples. Each path had 20 warmups
and 300 measurements at noise 0.001. The table shows whole-stream P95
times using the higher empirical percentile. The final column includes
NumPy concatenation, packing and conversion to bytes. Round widths and
group boundaries were precomputed. This replay flushes every decision
and the remaining tail separately, so its packet counts can exceed
the number of calibration segments.

| Distance | Pushes dense / packed | Payload bytes dense / packed | Dense | Prepacked | Pack and push |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 16 / 4 | 340 / 43 | 23.00 us | 12.38 us | 21.79 us |
| 5 | 26 / 7 | 1644 / 207 | 62.88 us | 41.46 us | 64.29 us |

The distance-5 gain disappeared when converting dense NumPy blocks
inside the timed loop. The byte counts exclude width metadata. The
two-injection scheduling simulation using prepacked calibration and
two streaming decoders yielded 13 and 82 cycles at a 1 microsecond
cycle for distances 3 and 5 respectively. Neither met five cycles.
At 10 microseconds per cycle the responses were 2 and 4 cycles.
These results describe a CPU replay and simulated feedback.

## Reading packed Stim records directly

Native hybrid probes now borrow the packed NumPy arrays exported by
Stim 1.16.0 for the duration of each decoder call. Stim still materializes
the export. The bridge
removes Python-side row concatenation, repacking and conversion to bytes.
It counts the new events as it fills the window, before applying any
carry corrections. The dense and prepacked interfaces remain available.

A single shot uses a detector bit vector, including prefixes ending in
the middle of a byte. Multiple shots use detector-major packed rows.
The decoder checks the cumulative detector count against its own stream
position and consumes only the new suffix. For small tails whose prior
history is more than eight times the new width, individual row reads
avoid repeated large exports when the prefix exceeds 4096 detectors or
its detector-major representation exceeds 64 KiB. These cutoffs are
CPU heuristics. The buffer capacity still applies to the working window.

Run the paired measurement and the separate calibration as follows.

```sh
python -m examples.qec.surgery_record_replay --distances 3 5 --shots 1 19 128 \
  --samples 300 --warmup 20 --output paired.json
python -m examples.qec.surgery_calibrate --distances 3 5 --backend native \
  --stim-record --samples 300 --warmup 20 --cycle-ns 1000000 --output record.json
```

The paired measurement rotates three implementations over the same live
injection prefixes. Each interval includes detector export, raw event
counting, ingestion and decoding through the final frame. Times exclude
simulation steps, graph construction and stream initialization. The
middle column of timings uses the revised read strategy while retaining
the previous copy operations. Values below are empirical P95 in
microseconds per batch on the ARM64 development host, with rounding
to the higher sample and 300 trials after 20 warmups.

| Distance | Shots | Previous | Revised reads with copies | Borrowed arrays |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 22.17 | 15.17 | 12.63 |
| 3 | 19 | 52.00 | 45.92 | 47.46 |
| 3 | 128 | 192.42 | 190.58 | 190.00 |
| 5 | 1 | 115.00 | 62.25 | 54.46 |
| 5 | 19 | 324.21 | 291.13 | 286.88 |
| 5 | 128 | 1433.62 | 1375.92 | 1374.38 |

Most single-shot savings came from the revised tail reads. Borrowing
arrays gave little additional benefit at 128 shots. At distance 3 with
19 shots the copy control had a slightly lower P95 than borrowing.

The separate `--stim-record` calibration includes export. The older
`--packed` calibration assumes the input bytes are ready. Both combine
terminal readout with the last service segment. For two simultaneous T
requests, two streaming decoders and one controller cycle, the record
profile yielded simulated responses of 9 and 48 cycles at distances
3 and 5 with a 1 microsecond cycle. At 2 microseconds distance 3 took
4 cycles. At 5 microseconds distance 5 took 5 cycles. These are modeled
responses based on per-segment P95 values, without device transport.

## Fused Stim frame simulation and matching

Select `matching_backend="fused"` in the experimental hybrid VM or
distance selector. Both example CLIs accept `--matching-backend fused`.
This requires the optional embedded Stim build on macOS arm64 or Linux
x86-64. Python Stim is still used to construct circuits and derive
detector graphs. PyMatching remains the default. The existing `native`
path remains available with an ordinary Sparse Blossom build.

```sh
FQ_BUILD_EMBEDDED_STIM=1 python setup.py build_ext --inplace
python -m examples.qec.surgery_fused_replay --distances 3 5 --shots 1 19 128 \
  --samples 300 --warmup 20 --output paired.json
```

The fused path compiles each program's extraction fragments and terminal
readout once. Each probe owns a simulator, RNG and matching stream.
Within one requested advance, C++ processes each fragment, injects
ordered faults after its extraction tick, and reads the simulator's
SIMD-padded detector rows directly into the matching window. It reuses
the detector storage for the next fragment and keeps measurement history
according to the circuit's maximum lookback. The Python interpreter lock
is released during this loop. Only counters and the terminal observable
frame cross the bridge. The matcher retains uncommitted events
across advances. Advancing beyond a VM boundary requires a new call.

In the paired CPU replay, native and fused probes use the same seeds,
shots and decision boundaries. The run order alternates within each pair.
The timer includes simulated extraction, fault processing, incremental
decoding and final frame readout. It excludes circuit compilation, probe
construction, first-use cache setup after warmup and result comparisons.
Each row summarizes five ARM64 runs with 20 warmups and 300 recorded
injection trials per run. Times are the median across runs of each
run's higher empirical 95th percentile in microseconds per batch.

| Distance | Shots | Native P95 | Fused P95 | Runs with lower fused P95 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 154.50 | 120.04 | 5/5 |
| 3 | 19 | 188.50 | 149.42 | 5/5 |
| 3 | 128 | 361.67 | 317.71 | 5/5 |
| 5 | 1 | 718.21 | 583.25 | 4/5 |
| 5 | 19 | 970.92 | 805.17 | 5/5 |
| 5 | 128 | 2847.00 | 2643.25 | 4/5 |

These measurements include the cost of generating the detector data.
They cannot be substituted for decoder-only latency or a hardware
feedback guarantee. One distance-5 single-shot run had higher P95 on
the fused path. A separate same-host replay of 98304 trajectories across
distances 3, 5 and 7 agreed with PyMatching on VM prefix counters, peak
window dimensions, observed flips and final predictions. Stim seeds
may give different samples across versions or SIMD configurations.

## Sparse input and incremental overlap corrections

Dynamic native and fused streams now maintain a sorted list of fired
detectors per shot. Packed records skip zero bytes. At a decision, the
stream drops committed events, rebases the surviving indices and toggles
only the predicted carry destinations. An empty syndrome can skip
matching. Fixed-capacity streams retain the byte-bounded detector
buffer, including its dense scan. Detector capacity does not include
matcher workspace, event lists or caches.

The private native `_Stream.push_sparse(events, width)` accepts one
round of sorted, unique (shot, detector) pairs as an N by 2 NumPy int64
array. Detector indices are zero-based within the round. Supply the full
width even when no detector fires. The decoder checks pair order and
bounds before committing any part of that round. Coordinate input can
be mixed with packed and dense pushes. Its byte snapshot costs 16 bytes
per event. Use the existing packed input when that is smaller.

A cached compiled window can remember up to 128 corrections for
component syndromes with at most four events and eight flipped labels. The exact
event list must match within the same graph, left boundary, commit
boundary and visible right edge. Hash collisions cause replacement.
The cache is worker-local, bounded by the lifetime of the window, and
disabled when the graph edge budget prevents retention. Each table
uses about 14 KiB on a 64-bit host. No partially solved matching is
carried into a different graph. See the component counters below for
the distinction between shot windows and individual solver calls.

```sh
python -m examples.qec.surgery_sparse_replay --distances 3 5 --shots 1 128 \
  --warmup 15 --samples 150 --output inputs.json
```

This command times prepared input, pushes and final decoding. It excludes
event generation and conversion into the input format. Each mode owns a
separate cache. At distance 5 for batches of 128, the coordinate payload
averaged 41261 bytes versus 26304 detector-major packed bytes at noise
0.001. A sparse internal representation does not require sending
coordinates.

A separate ARM64 replay compared the previous extension at 63ce8114
and 6b3afe8d using identical inputs in alternating order. Each
of three runs used the same seeds, 30 warmups and 300 new measured
batches. Values below are medians of the three empirical P95 times in
microseconds per batch. Packed service starts with prepared packets.
Fused service includes Stim simulation. Both exclude stream construction.

| Distance | Shots | Packed previous | Packed updated | Fused previous | Fused updated |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | 5.38 | 5.38 | 119.29 | 119.21 |
| 3 | 128 | 192.08 | 140.46 | 321.54 | 264.63 |
| 5 | 1 | 32.83 | 31.50 | 547.50 | 548.33 |
| 5 | 128 | 1420.75 | 1180.75 | 2105.71 | 1852.00 |

At 128 shots, exact reuse accounted for 4.93% and 0.32% of nonempty
shot windows at distances 3 and 5. Empty windows are excluded from
these rates. The paired timings include all changes to ingestion and
matching. Single-shot fused service showed little change. These CPU
measurements do not establish a hardware feedback deadline.

## Matching independent detector components

For each retained window, the native decoder partitions the clipped graph
using only edges between real detectors. The virtual boundary can absorb
arbitrarily many defects, so it imposes no shared parity constraint.
A connected component without a boundary still needs even parity.
The decoder preserves detector order within each component and uses
the original window's weight scale, label space and matcher. Shared
logical labels and carry corrections combine by XOR.

A new shot can reuse an unchanged component while another component
requires matching. The event indices identify the component within
that exact window. Moving a window can change connectivity, weights or
carry labels, so it always requires a separate lookup. An uncached
window uses the original whole-syndrome solve. The additional retained
index uses space linear in detector count, edges and their labels.

For a component with exactly two fired detectors, let the lightest
incident weights at the two detectors be a and b. Every alternative
to their direct edge uses two distinct incident edges, including a
solution that sends both defects to the boundary. All weights are
nonnegative. A direct edge strictly lighter than a + b is therefore
optimal. The index checks this sufficient condition after integer
quantization. Ties and inconclusive bounds go through normal matching
or exact cache lookup.

The private native stream exposes two sets of counters.

- `matching_stats()` classifies each shot window once. A solve includes
  a direct pair or a Blossom call. Reuse means every active component
  hit the cache. Empty windows have no events.
- `component_stats()` separates Blossom calls, component cache hits and
  direct pairs. The partial window counter counts windows with both
  cache hits and newly computed corrections. It overlaps the first
  counter's solved windows. With retention disabled, a whole nonempty
  window counts as one Blossom call.

### Single-shot commits and full injection replay

A paired ARM64 CPU replay compared 6b3afe8d with component matching
on identical inputs. The injection circuit used noise 0.001, a nine-round
window and a three-round commit. All entries are medians of three P95
measurements in microseconds, using the higher order statistic in each
run. The same seeds repeat across runs. A positive change means slower
service. Graph creation, stream creation and hardware I/O are excluded.

The first experiment times a single prepared, detector-major round
push that commits one window. It excludes noncommitting pushes and
final drain. After 30 warmups each run used 1,000 shots with retained
windows or 100 shots with fresh graphs. Fresh graphs include window
compilation in the timed call. Commits within a shot are correlated.

| Distance | Window | Commits per run | Previous | Component | Change |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | Retained | 3000 | 1.167 | 1.375 | +17.8% |
| 3 | Fresh | 300 | 187.958 | 200.209 | +6.5% |
| 5 | Retained | 6000 | 4.625 | 4.708 | +1.8% |
| 5 | Fresh | 600 | 1145.834 | 1176.125 | +2.6% |

The second experiment times all packets and final drain for one batch.
Packed service uses prepared detector data. Fused service includes Stim
simulation. Each run used 30 warmups and 300 measured batches. The last
column counts runs with a lower P95 out of three.

| Distance | Shots | Mode | Previous | Component | Change | Faster runs |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 3 | 1 | packed | 5.21 | 5.92 | +13.6% | 0 |
| 3 | 1 | fused | 102.46 | 102.17 | -0.3% | 1 |
| 3 | 128 | packed | 138.12 | 103.88 | -24.8% | 3 |
| 3 | 128 | fused | 248.54 | 217.17 | -12.6% | 3 |
| 5 | 1 | packed | 28.46 | 28.83 | +1.3% | 0 |
| 5 | 1 | fused | 548.58 | 550.42 | +0.3% | 0 |
| 5 | 128 | packed | 1060.75 | 964.12 | -9.1% | 3 |
| 5 | 128 | fused | 1617.58 | 1509.29 | -6.7% | 3 |

Component counters describe algorithmic work. They do not predict a
deadline. Partitioning, indexing and multiple small solves add costs,
particularly on fresh windows. Replay results depend on the device,
the graph, the error model and the fraction of reusable syndromes.

## Adaptive selection for single-shot streams

For a retained native window with one shot, the decoder sends up to
two events directly to the whole-window correction lookup. A certified
direct edge is still eligible. For more events it inspects the active
components. If none contains exactly two events, it uses the complete
syndrome as one key and makes at most one Blossom call. Otherwise it
uses component matching so independent pairs can take the shortcut.
A two-event component is only a candidate. The strict integer weight
test still applies. Multiple shots keep component reuse, skipping
grouping when both events of a two-event syndrome share a component.
These are fixed heuristics, without hardware-specific timing thresholds.

Both routes share the exact event cache. A nonempty key restricted to
one component is valid on either route because other components have
no events in a whole-window lookup for that same key. The window owns
the group scratch storage and clears it even when matching fails. The
graph mutex serializes use. This retains scratch capacity between streams
until window eviction. The input byte limit excludes this memory.
Existing component counters count a whole solve or whole cache hit as
one unit. No public API or decoder option changes.

The following ARM64 replay compares 6b3afe8d (whole), 50ae8d82 (local)
and adaptive dispatch on identical injection inputs, cycling through
all six execution orders. Noise was 0.001 with nine visible rounds and
three committed rounds. The table reports the median P95 in microseconds
across three runs with identical seeds and 30 warmups. Each percentile
uses the higher order statistic. Change is relative to local matching.
Positive values mean slower service.

| Distance | Shots | Service | Whole | Local | Adaptive | Change | Faster runs vs local |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | warm | 3.167 | 3.500 | 3.167 | -9.5% | 3/3 |
| 3 | 1 | cold | 436.708 | 462.625 | 479.542 | +3.7% | 2/3 |
| 5 | 1 | warm | 11.250 | 11.166 | 11.375 | +1.9% | 0/3 |
| 5 | 1 | cold | 2666.042 | 2682.625 | 2755.333 | +2.7% | 0/3 |
| 3 | 1 | packed | 9.958 | 10.833 | 10.042 | -7.3% | 3/3 |
| 3 | 1 | fused | 196.916 | 192.959 | 193.250 | +0.2% | 2/3 |
| 3 | 128 | packed | 237.167 | 181.208 | 177.583 | -2.0% | 2/3 |
| 3 | 128 | fused | 470.667 | 410.667 | 418.042 | +1.8% | 1/3 |
| 5 | 1 | packed | 65.500 | 63.375 | 63.834 | +0.7% | 1/3 |
| 5 | 1 | fused | 983.833 | 981.375 | 998.333 | +1.7% | 2/3 |
| 5 | 128 | packed | 2439.500 | 2281.292 | 2315.667 | +1.5% | 0/3 |
| 5 | 128 | fused | 3617.875 | 3359.791 | 3358.291 | -0.0% | 1/3 |

Warm and cold rows time one prepared detector-major push that commits
one window. Warm runs use 1,000 shots with retained windows. Cold runs
use 100 shots with fresh graphs, including compilation of each window
on first use. Commits within a shot are correlated. Packed and fused
rows cover the complete circuit and drain for 300 batches per run.
Packed inputs are prepared in advance. Fused service includes simulation.
Graph and stream construction and hardware communication are excluded.
These measurements do not establish a feedback deadline.

## Preparing native windows before detector input

Native and fused surgery probes prepare matchers when a probe is created.
A program caches the sizes of detector-bearing rounds, including the
tail. The planner uses those sizes and the graph's reach constraint to
enumerate the same commit boundaries as online decoding. The final
drain is included. Preparation never simulates shots, advances a frame
or consumes a detector result. It leaves the input buffer, prediction
and matching counters untouched.

A private native stream can call `stream.prewarm(widths)` before its
first round. Supply a tuple describing every round that will be pushed,
including zero widths if empty rounds will be pushed explicitly. The
return value is the number of cache hits and new builds during planning.
Both contribute to the worker's graph cache counters. Streams that skip
this call continue to build windows on demand. No public option changes.

Preparation stops before exceeding 64 windows or the worker's edge
budget. A zero budget disables preparation. An unretained suffix,
a different schedule or intervening eviction can cause online builds.
The exact window key is checked on every decision. Preparation does
not reserve memory for shot buffers or remove input capacity checks.
If the VM creates a probe during execution, that stage pays the setup
cost. Only calls after probe construction benefit from preparation.

### Paired native replay against f31051df

These are ARM64 CPU timings in microseconds for one injection shot at
noise 0.001 with a nine-round window and three-round commits. Each row
compares the previous and prepared streams on the same packets. Values
are medians of three empirical P95s using the higher order statistic.
Fresh graphs use 100 shots per run and retained graphs use 300, after
ten warmups. Order alternates and seeds repeat across runs.

| Distance | Graph | Phase | Previous | Prepared |
| ---: | --- | --- | ---: | ---: |
| 3 | Fresh | Setup | 0.708 | 773.792 |
| 3 | Fresh | First committing push | 272.500 | 3.417 |
| 3 | Fresh | Service through drain | 1047.541 | 16.042 |
| 3 | Fresh | Setup plus service | 1048.166 | 785.958 |
| 3 | Retained | Setup | 0.209 | 0.750 |
| 3 | Retained | First committing push | 1.250 | 1.209 |
| 3 | Retained | Service through drain | 8.084 | 7.958 |
| 3 | Retained | Setup plus service | 8.250 | 8.583 |
| 5 | Fresh | Setup | 2.084 | 11323.166 |
| 5 | Fresh | First committing push | 834.625 | 9.333 |
| 5 | Fresh | Service through drain | 11353.375 | 83.250 |
| 5 | Fresh | Setup plus service | 11354.292 | 11375.041 |
| 5 | Retained | Setup | 0.250 | 1.334 |
| 5 | Retained | First committing push | 3.584 | 3.542 |
| 5 | Retained | Service through drain | 40.500 | 40.375 |
| 5 | Retained | Setup plus service | 40.708 | 41.625 |

The first committing push is part of service. Setup includes stream
construction and matcher preparation. The total measures setup through
drain directly. Separate percentiles are not additive. Timing excludes
graph creation, schedule extraction, input generation, teardown and
hardware communication. All four windows at distance three and seven
windows at distance five fit the default budget. Fresh prepared streams
built no matchers during service. This shifts work to setup and does
not establish a hardware deadline.
