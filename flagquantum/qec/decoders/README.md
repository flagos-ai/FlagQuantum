# Decoder algorithms and registration

Core owns the existing repetition-history protocols, in-tree decoder algorithms
and the single detector-model decoder registry. This package does not own code
construction, DEM text parsing, circuit execution, SDK imports or provider tasks.

| Module | Responsibility |
| --- | --- |
| `repetition.py` | Existing `Decoder`/`StreamingDecoder` protocols and lookup/temporal repetition decoders. |
| `matching.py` | Exact in-tree matching and its result record. |
| `belief_propagation.py` | Existing factor-graph decoder and result records. |
| `bposd.py` | Ordered-statistics decoder over the original model. |
| `sliding_window.py` | Existing windowed matching and chunk-stream decoder/state. |
| `registry.py` | Existing DEM decoder protocols and sole name table; duplicate/replacement and graph-carrier policy. |
| [`_ai/`](_ai/README.md) | Private offline neural predecoding, training and paired assessment; no public exports or registry entries. |

Allowed dependencies are standard-library utilities, PyTorch, QEC algebra,
model/graph/chunk records and the optional adapter's class. The registry imports
that class without importing its SDK. No new protocol or second registry is
introduced. Code-independent and repetition-history protocols retain their
distinct established meanings.

Public users can keep importing from `flagquantum.qec`; the canonical algorithm
modules are available for expert imports. `decoders/__init__.py` retains the
surviving former `qec.decoders` exports and pickle identifiers. Registration
through root or `decoders.registry` reaches the same table. Windowed defaults
remain lazy and never overwrite an explicit plugin replacement.

The approved 0.4.0 retirement removes flat decoder/registry imports and their
pickle lookups. Moved algorithms, methods, the registry TypeVar and returned
decorator now use canonical module metadata. New in-progress stream checkpoints
resume unchanged; surviving repetition-decoder pickle identifiers remain valid.
No unpickling bridge, custom reducer or second registry is introduced.

For a ten-minute change, run `PYTHONPATH=. python
examples/qec/decoder_registry_and_pickle.py`, edit the owning algorithm, and run
its existing test file plus `tests/qec/test_restructure_decoders.py`. The example
needs no SDK: three decoders predict observable index `(0,)`, the restored matcher
class is `flagquantum.qec.decoders.matching`, and five default names remain registered.
Never refresh the frozen 001–006 fixtures to accommodate a relocation.


## Weighted optimization graphs

`matching_graph.py` owns immutable MatchingEdge, MatchingGraph and
MatchingSolution records. Costs and optional rates are independent; this is
not the probability-owned DEM graph. Matrix imports expose column mapping,
merge and boundary choices; exports retain edge order. Numerical SDK objects
do not belong here. The canonical classes are opt-in, with no root re-export.
Run `python -m pytest -q tests/qec/test_matching_graph.py` for the core path.
The [matrix example](../../../examples/qec/check_matrix_matching.py) is the
ten-minute SDK workflow; edit one input column and inspect its chosen edge.

### Resident FP64 belief propagation

The wide CUDA path fuses tangent conversion, ordered check products and
inverse tangent conversion into a single warp kernel. Each group of 32 edges
starts from the ordered product of all earlier groups. Only the current
group needs to skip its own edge. This preserves FP64 multiplication
order and handles exact zeros without division.

When no check has degree one, the first round of zero messages cannot change
a decision.
For plans with at least two iterations, the next round can reuse two
precomputed messages per edge, one for each syndrome sign. This costs
16 bytes per edge of static FP64 plan storage. The iteration count still
includes both rounds for active samples. Singleton checks retain the
ordinary initialization. The generic and FP32 paths are unchanged.

### Packed CUDA OSD-0

The optional `csrc/osd_cuda.cu` library uses register panels for models with
more than 8,192 mechanisms, up to four detector targets per mechanism and
16-bit detector indices. A warp keeps the active panel in registers and
publishes it before claiming a pivot. The final panel masks unused words.
The original stable magnitude ordering and tie break by mechanism ID apply.

For 1,025 through 4,096 detectors, the short panel covers 1,024 columns.
The leading pivot can consume a second published pivot when its bit
survives the first elimination. At 65,536 or more detector rows across
the batch, two warps share each block to release scratch earlier.
When targeting SM80 with NVCC 13 or later, only the short-panel
elimination kernel caps register use at 32 per thread. The larger
panels retain the compiler's register allocation. Both entry points
share the same pivot selection and row operations.

For 512 through 4,096 detectors on that route, `detector_solve_packed`
computes intra-panel dependencies in parallel and reuses the completed
elimination workspace for the metadata. The backsolve prefetches four
16-pivot panels at a time and applies their residual updates in order.
Other supported shapes retain their previous backsolve. Older shared
libraries fall back to the original symbol until rebuilt.

Build in the actual imported package directory. For an A800 with CUDA
and the embedded stabilizer profile installed, run from the checkout:

```sh
base=flagquantum/qec/decoders
nvcc -std=c++17 -arch=sm_80 -O3 --shared -Xcompiler -fPIC "$base/csrc/osd_cuda.cu" -o "$base/_osd_kernels.so"
nm -D "$base/_osd_kernels.so" | grep detector_solve_packed
python -m pytest -q tests/qec/test_cuda_osd.py
```

### Independent-shot Sparse Blossom matching

The bundled CPU decoder uses [Sparse Blossom](https://arxiv.org/abs/2303.15933)
on a graph of independent matching edges. It reads packed syndromes in
increasing detector order by visiting the set bits of each byte. Set
`FQ_SPARSE_BLOSSOM_THREADS` before constructing a `SparseBlossomDecoder`
to split independent shots across CPU workers. The default is 1 and the
accepted range is 1 through 32. Each requested worker allocates its own
graph and solver arenas at construction, so memory grows with this setting.
Each call uses at most one worker per eight rows, with at least one worker
for any nonempty batch. Additional workers launch per call. Calls on one
decoder still serialize. Keep the default for small batches or when
parallelizing externally.

To measure prepared rotated Z memory circuits, install the embedded Stim
build, the bundled matching extension, Stim, NumPy and PyMatching 2.4.
From the checkout run

```sh
python tools/development/compare_surface_matching.py --threads 8 --shots 256 --seed 71
```

The benchmark samples the original noisy circuit using the CPU detector
event plan. Only the decoder graph uses decomposed errors. It checks
logical predictions on identical inputs against the PyMatching adapter.
Pipeline timings include sampling, packing, prediction and failure counting.
Single-shot timings cover a packed batch of one complete memory experiment.
Neither metric measures streaming feedback. A live controller also needs
a sustained syndrome input test, a final-round feedback deadline and a
backlog measurement. Independent shots cannot stand in for consecutive
rounds of a single evolving state.

### Causal surface-memory replay

The native window stream retains detector parity across commits. When a
window tracks more than 64 logical and carry labels, the solver recovers
the matched paths to find their label flips. For a matched pair with a
direct edge strictly cheaper than the sum of its endpoints' minimum
incident weights, any alternative path must cost more. The stream can
apply that edge's labels and weight directly. All comparisons use the
solver's quantized units. Ties, boundary matches and longer paths still
go through path recovery. This shortcut operates after matching.

Run the following from a build with the bundled matching extension,
NumPy, Stim and PyMatching installed.

```sh
python tools/development/compare_surface_stream.py --distances 5 7 9 11 13 15
python tools/development/compare_surface_stream.py --distances 9 13 15 --lookahead 3
```

Each trajectory is a single rotated Z memory with 16 packets of d rounds.
The initial and terminal detector layers are half width. The terminal
layer arrives with the last packet. The decoder commits d rounds at a
time after observing d additional rounds by default. Reducing lookahead
can change predictions. The tool reports disagreements with full-graph
PyMatching and failures against the simulated logical observable.

Replay uses one CPU thread and prebuilt windows. The unpaced pass reports
mean service time per round including the final drain. The paced pass
releases a packet every d microseconds using a host spin wait. It reports
feedback delay from the scheduled last packet to the returned logical bit
and the worst packet start delay within each trajectory. A start delay of
at least one packet interval indicates backlog. The clock restarts between
trajectories. Simulation, packing, graph construction, stream allocation
and hardware transport are outside the measurements. This is a host
replay experiment with finite trajectories. Controller latency remains unmeasured.
