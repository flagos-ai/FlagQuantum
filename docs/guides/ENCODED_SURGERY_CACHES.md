# Reuse compiled histories and manage disk caches

[Encoded surgery](ENCODED_SURGERY.md) · [Previous](ENCODED_SURGERY_REPLAY.md)

## Reusing compiled histories across VM executions

Repeated calls to `run_surgery_vm` in the same Python process can reuse
compiled gate and lane programs. The cache is automatic. A lane key
includes distance, noise, matching backend, register width, injection
wire and the ordered sequence of local operations, operands, stages,
patch roles, move counts and durations. Gate keys include the channel,
distance and noise. Absolute time, sampled flips, seeds, shot counts
and injected faults belong to the current execution. Window boundaries
are still checked separately by each matcher.

The process keeps at most 12 templates. Their combined
number of edges, detectors and extraction rounds is limited to 131,072.
Oversized entries bypass retention. This limit is a count, not a byte
limit. Active tasks can hold evicted templates until they finish.
Concurrent requests for the same missing key share a compilation.
A failed compilation is not retained.

The in-memory cache uses GreedyDual-Size-Frequency eviction. Each load
measures the time to restore or compile the program, including optional
disk publication. A program's weight is this duration (at least 1 ms)
divided by its unit count (at least one). Priority starts at the last
evicted priority plus this weight. Each direct hit refreshes priority
using that same eviction floor plus weight times the number of accesses,
capped at 32 accesses. The lowest priority leaves first, with the least
recently used entry breaking ties. As entries leave, the rising floor
lets new programs displace formerly popular ones. Concurrent waiters do
not increase frequency. The timing measurements can change eviction
order between runs. The memory section of `surgery_cache_info()` reports
the policy and cumulative eviction count. Explicit invalidation resets
priorities and leaves the counters intact.

Each retained native or fused template keeps up to two idle native graphs.
A probe takes exclusive ownership of one graph or creates its own if
all are busy. Only successful completion returns a graph to the pool.
The native extension clears correction entries before reuse. The new
probe has its own stream, counters, simulator or frame cursor, and seed.
Individual native graphs retain the existing window and edge limits.
PyMatching keeps its worker-local decoder storage. Rebuild the bundled
extension when updating the Python package.

### Repeated VM jobs on ARM64

Two isolated interpreters loaded the preceding wheel at 4102a223 and
the updated wheel. Each call used an H on wire zero followed by CX
from zero to one. Each hybrid job used two workers, 32 shots, noise
0.001, window nine and commit three. Order alternated between versions.
The two warmups and 24 measured jobs per configuration used changing
seeds. All paired results matched, including traces. Each timing covers
one complete VM call, including worker creation and teardown. Plan
construction and process startup are excluded.

| Distance | Backend | Previous P50 ms | Reuse P50 ms | Previous P95 ms | Reuse P95 ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | native | 191.104 | 1.573 | 194.808 | 1.760 |
| 3 | fused | 193.787 | 1.496 | 200.619 | 1.622 |
| 5 | native | 828.443 | 18.367 | 847.579 | 19.177 |
| 5 | fused | 837.400 | 17.675 | 867.762 | 19.030 |

Percentiles use the higher order statistic. The small sample makes P95
sensitive to individual runs. These measurements apply to repeated
histories that fit in the cache. A new process, new schedule, different
noise model or eviction may require fresh compilation. The measurements
do not predict physical device feedback latency.

## Reusing decoding graphs after a process restart

Set `FQ_SURGERY_CACHE_DIR` to a private, writable directory before
starting the VM. Leave it unset or empty to disable disk access. For
example, run the same surgery workload in two separate interpreters
with this environment setting.

```sh
export FQ_SURGERY_CACHE_DIR="$PWD/.fq-cache"
```

The first process publishes each eligible graph under `surgery-graphs/`.
The next process can skip the detector error model and graph conversion.
In-memory program reuse takes precedence. Changing the environment does
not flush existing in-memory entries. The disk cache contains edge
endpoints, probabilities and observable labels. It does not persist
shots, corrections, simulator state or live matchers. Each process validates the graph
and prepares native windows. VM jobs can also restore round templates
as described below.

A SHA-256 key covers the format revision, FlagQuantum and Stim versions,
PyMatching version for native graph conversion, conversion path, noise,
dimensions and generated circuit. Ordered instructions include tags,
targets, unrounded arguments and nested repeat blocks. A changed key is
a miss. Bump the format revision for incompatible graph compiler changes
within one release. Old files remain eligible for replacement.

Each of 128 slots holds at most one 4 MiB record with at most 131,072
edges. Larger graphs bypass storage. The complete key and a checksum
cover the binary payload. A reader reconstructs validated graph objects
using the current circuit dimensions. A missing, corrupt or incompatible
entry triggers compilation. A temporary file in the same directory is
atomically renamed on publication. POSIX workers coordinate cold misses
through the slot locks described below.
Slot collisions replace a record and can reduce hit rates. Failed writes
leave normal execution available. The checksum detects damage and does
not authenticate writers. Use a trusted directory. Stop writers before
removing the cache subdirectory to reclaim space.

### First VM call in a fresh process with the original JSON format

The ARM64 test launches a new isolated Python interpreter for every
measurement. It runs H on wire zero followed by CX from zero to one.
Each hybrid VM call uses 32 shots, two workers, noise 0.001, a nine-round
window and a three-round commit. Each configuration has five matched
triples with a new seed and empty directory per triple. The writer exits
before the reader starts. The off run alternates between first and last.
Every graph lookup in the reader was a hit. All three results in each
triple matched, including execution traces.

| Distance | Backend | Off ms | First write ms | Reload ms | Whole process off ms | Whole process reload ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3 | native | 278.28 | 286.47 | 175.16 | 974.62 | 870.57 |
| 3 | fused | 261.10 | 275.77 | 185.74 | 929.43 | 910.03 |
| 5 | native | 1087.57 | 1185.34 | 468.41 | 1794.41 | 1148.78 |
| 5 | fused | 1080.72 | 1078.38 | 466.84 | 1740.30 | 1128.54 |

Entries are medians. VM time excludes imports and plan construction.
Whole-process time includes startup, imports, plan creation, the VM
call, result hashing, IPC and shutdown. The three modes use the same
wheel. These measurements describe this circuit and host only.

### Binary graph reload for native and fused jobs

Revision two replaces the JSON payload. The directory setting, checksums,
limits and atomic publication policy are unchanged. Revision one keys
miss on the first run, which regenerates the graph. Rebuild the bundled
Sparse Blossom extension for direct native loading. The Python reader
also accepts the new format.

After the 32-byte key and 32-byte checksum, the payload starts with
`FQG2` and an unsigned 32-bit edge count. Each edge stores two unsigned
32-bit detector endpoints, a binary64 probability, an unsigned 32-bit
label count and that many unsigned 32-bit labels. Fields are little
endian without padding. The readers check counts, endpoints, probabilities,
canonical order, label bounds and complete consumption of the payload.
Native loading computes matching weights from the original probabilities.
Only immutable edges are shared. Each active matcher owns its workspace.
This avoids building Python edge objects and a second Python adjacency
index on native and fused VM hits. The graph-only path still prepares the graph key,
frame plan and native windows.

The following ARM64 comparison uses two isolated wheel installations,
3dc13a28 for JSON and the updated wheel for binary. Each configuration
used separate cache directories, one writer per version and five reload
pairs. All 48 calls ran in fresh processes. Both versions returned the
same full result for each pair. The two-qubit circuit applies H then CX
in hybrid mode with 32 shots, noise 0.001, a nine-round window and
three-round commits. A single worker keeps the three read intervals
disjoint. The versions alternate order with matching seeds in each pair.

| Distance | Backend | JSON read ms | Binary read ms | JSON VM ms | Binary VM ms | JSON KiB | Binary KiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | native | 5.587 | 0.321 | 166.791 | 160.888 | 98.558 | 59.453 |
| 3 | fused | 5.781 | 0.356 | 172.767 | 163.122 | 98.558 | 59.453 |
| 5 | native | 27.741 | 0.715 | 449.321 | 420.921 | 584.062 | 331.918 |
| 5 | fused | 27.002 | 0.628 | 457.675 | 413.248 | 584.062 | 331.918 |

Values are medians of five cache hits per configuration. Read time sums
three file reads, checksums and payload conversions in each job. VM
time includes these reads, key generation, matcher setup and execution.
It excludes interpreter startup, imports and execution plan creation.
The small sample and single host limit generalization. The earlier
two-worker JSON results use a different timing setup.

## Reusing generated Stim rounds after restart

The same optional `FQ_SURGERY_CACHE_DIR` setting enables VM round
templates. Keep this directory private. Templates reveal generated
circuit instructions and parameters. Disable disk caching by unsetting
the variable before starting the process. To remove stored data, stop
writers and remove the `surgery-templates`, `surgery-graphs` and
`surgery-eight_proofs_disk` subdirectories.

A template contains losslessly serialized Stim fragments, their ordered
indices including the unticked tail, and the full key for the separate
binary graph. Repeated fragments share a table entry. The schedule key
includes the gate or lane inputs, distance, noise, backend, generator
revision, graph schema and FlagQuantum, Stim and PyMatching versions.
Bump the generator revision whenever the same schedule can produce
different rounds. Seeds, sampled results and injected faults remain
local to each execution. The graph and template each use a separate
128-slot table with a 4 MiB limit per file. A template has at most
131,072 fragment references.

On a hit the VM parses the distinct fragments, restores their order,
derives graph dimensions and validates the referenced graph. This skips
channel generation, tick splitting and circuit hashing. It also supplies
the original round text to fused frame preparation. Each process still
creates its own native matchers, frame plan and live shot state. Missing
or incompatible records fall back to compilation. A valid graph can
still be reused when its round table is missing. Standalone graph
construction continues to use the graph-only path.

### First VM call after restart

The ARM64 comparison uses the graph-only wheel at b484ef7f and the
template wheel. Each of four configurations has one initial writer per
version and five fresh reader processes per version. The paired calls
use the same seeds and alternate execution order. The workload is H on
wire zero followed by CX from zero to one, with 32 hybrid shots, one
worker, noise 0.001, a nine-round window and three-round commits. All
24 paired results matched. Every new reader restored all three templates.

| Distance | Backend | Graph VM ms | Template VM ms | Graph process ms | Template process ms | Graph KiB | Template plus graph KiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | native | 175.461 | 14.690 | 899.373 | 694.738 | 59.453 | 118.772 |
| 3 | fused | 167.362 | 15.510 | 833.671 | 690.752 | 59.453 | 118.772 |
| 5 | native | 441.293 | 48.368 | 1225.956 | 747.151 | 331.918 | 516.567 |
| 5 | fused | 433.312 | 51.336 | 1100.354 | 709.915 | 331.918 | 516.567 |

The table reports reload medians. VM time excludes interpreter startup,
imports and plan construction. Process time also includes those steps,
result hashing, communication and shutdown. First writers pay for
serialization. The measurements cover five reloads per configuration
on one CPU host and do not imply a hardware feedback deadline.

## Precompile and inspect a static VM plan

Use the experimental entry points with the same mode, backend, noise
and window settings as the execution. Both calls default to statevector
mode with PyMatching. The example assumes a compiled execution plan.

```python
from flagquantum.experimental import qec

options = dict(mode="hybrid", matching_backend="native", noise=0.001,
               window=9, commit=3)
warm = qec.precompile_surgery(plan, **options)
before = qec.surgery_cache_info()
result = qec.run_surgery_vm(plan, shots=32, seed=51, **options)
after = qec.surgery_cache_info()
print(warm, after["memory"]["hits"] - before["memory"]["hits"])
print(after["templates"], after["graphs"])

# Retire this release when its compiled data should be rebuilt.
qec.invalidate_surgery_cache(version=after["version"])
```

Planning visits both outcomes of guarded Y operations without sampling
shots. Control mode has no decoder programs. The request count includes
repeated lane lookups. Statevector mode requests each gate kind once.
Retained native and fused programs also prepare decoder windows. Fused
programs prepare the embedded frame plan. PyMatching creates its matchers
during execution. Large plans can evict earlier programs, and controller
or factory retiming can introduce histories absent from the static plan.

Lookup counters accumulate in the current process across directories and
invalidations. Each layer reports hits divided by hits plus misses, or
null before the first lookup. Concurrent callers waiting for a pending
compile in memory count as waits. A disk wait can also produce a hit
or miss after the slot is checked again. A memory hit bypasses both disk layers. A
template hit requires a valid referenced graph. Memory units sum edges,
detectors and rounds. File and byte counts include all occupied slots in
the configured directory, including obsolete records. These counts can
change while other workers publish files.

Invalidation matches an exact FlagQuantum version. For the running
version it releases local retained programs and eight-edge certificates. In a configured directory
it atomically changes that version's generation marker. Processes using
this protocol observe the change on subsequent lookups. Active work
can finish. Without a directory only the calling process is affected.
Old slots are overwritten during normal replacement. To reclaim space
immediately, stop writers and remove the three cache subdirectories. Keep
generation markers while records remain. Older builds that predate
generation markers cannot honor this operation.

## Reclaim retired disk records

After invalidation, preview the recoverable space for a version and
remove its retired slots when convenient. These operations use the
configured private directory. A disabled disk cache yields zero counts.

```python
from flagquantum.experimental import qec

version = qec.surgery_cache_info()["version"]
preview = qec.prune_surgery_cache(version=version, dry_run=True)
print(preview["templates"], preview["graphs"], preview["eight_proofs_disk"])
cleanup = qec.prune_surgery_cache(version=version)
print(cleanup["removed"], cleanup["reclaimed_bytes"])
```

Pruning defaults to the running package version. Each layer reports
eligible file counts and bytes. The top-level totals count actual
removals and logical file lengths. A preview performs no removals.
Concurrent work can change the eligible set between calls.

New graph and template records append two SHA-256 digests covering the
release name and generation token respectively. The 64-byte trailer
counts toward the 4 MiB slot limit. A domain-separated checksum covers
the key, payload and trailer. Readers strip the trailer before decoding.
Legacy records remain readable. Pruning skips untagged records,
unverified checksums, symlinks, other releases and the current generation.
Without a generation marker there is no proven retirement to reclaim.
A damaged marker raises an error. Use a trusted cache directory.

Pruning requires POSIX directory locks. It holds one layer's lock during
the scan, serializing publication while readers continue. A job that
started before invalidation may publish a retired record after the scan.
A later pass can reclaim it. Stop older writers before pruning because
they do not take the lock and may replace tagged records. Older readers
treat tagged records as misses. For full removal including legacy data,
stop writers and remove the three data subdirectories.


## Share cold compilation across processes

Point workers at the same trusted local directory before starting them.
On POSIX filesystems with working advisory locks the VM coordinates
cold template, graph and eight-edge proof requests automatically.

```sh
export FQ_SURGERY_CACHE_DIR="$PWD/.fq-cache"
export FQ_SURGERY_CACHE_WAIT_SECONDS=30
```

A valid disk hit needs no compilation lock. After a miss, the worker
claims the corresponding slot and rechecks its full key and checksum.
Only a continuing miss requires compilation. A template holds its slot
while building the graph and publishing the round table. The two layers
have separate lock files, and graph builders never acquire template
locks. Unrelated slots can compile concurrently. Slot collisions may
serialize unrelated keys. Native matcher state stays process-local.

The wait limit applies separately to each slot. The default is 30 seconds.
Values from 0 to 3600 seconds are accepted, including fractions. Invalid
values use the default. Zero tries the lock once without waiting. On
timeout or lock failure, the worker checks the slot one last time and
can compile locally without publishing to that slot. Other layers can
still cache their own results. Failed builds release the lock. The OS
releases a crashed owner's lock once the last open descriptor closes.
A waiter can then build any missing record. Timeouts, uncacheable results,
invalidations and publication failures can lead to duplicate work.

The hidden `.surgery-locks` directory holds at most 128 lock files per
layer under the default layout. They remain after invalidation and
pruning so all workers lock the same inode. Leave these files in place
until workers stop. They are excluded from reported data bytes. Systems
without POSIX support keep atomic publication and may compile in parallel
on a miss. Use `surgery_cache_info()` to check `process_locking` and
`wait_seconds`. The flag reports configuration and platform support.
Consult the disk layer counters to detect actual filesystem failures.

| Counter in each disk layer | Meaning in this process |
| --- | --- |
| `waits` | Lookups that encountered a busy slot, including zero-timeout attempts |
| `coalesced` | Initial misses served by a valid record on recheck, included in hits |
| `timeouts` | Wait limits reached before obtaining the slot |
| `lock_errors` | Failures opening or acquiring the compilation lock |
| `read_errors`, `write_errors` | Record I/O failures and failed publication attempts |
| `invalid_records` | Failed length, checksum or graph decoding checks |
| `collisions` | Slot reads with a different full key |

Hit and miss counts cover logical lookups. Record diagnostics count
individual checks, so a damaged slot can be observed twice during a
single lookup. A template checks its referenced graph as a separate
graph lookup. An ordinary absent file is a miss without a read error.
