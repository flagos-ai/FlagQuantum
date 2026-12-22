# Tensor-Network Planning

This directory owns FlagQuantum's CPU-only, Torch-free tensor-network
contraction planner. It adapts the pure-Python planning subset used from
cotengra 0.8.3 so path search, slicing, reconfiguration, and cost accounting
can run without a runtime cotengra dependency.

## Ownership And Boundaries

The planner accepts labels, dimensions, and output labels. It owns problem
validation, contraction-leg arithmetic, path search, contraction-tree
accounting, slicing, reconfiguration, and estimated contraction costs.

It does not own tensor storage, numerical contraction, dtype or device
selection, CUDA state, or Triton kernel generation. Modules in this package
must not import `torch`, `triton`, or `cotengra`. Optional NumPy, NetworkX and igraph imports remain lazy.

## Supported Surface

- Greedy, optimal, and stateful random-greedy path planning.
- Pure-Python `HyperOptimizer` for `greedy`, `random-greedy`, `random`, `labels`, and `labels-agglom` with
  the `random` and `random-uniform` baselines or the adaptive `sses`,
  `neldermead`, `neldermead-adapt` and `sbplx` samplers. Adaptive samplers
  use trial scores to tune search parameters. No tensor weights are trained.
- Optional KaHyPar search supports `kahypar`, `kahypar-balanced` and
  `kahypar-agglom`. AutoHQ pairs greedy with KaHyPar when installed and
  labels otherwise. The agglomerative driver can select `greedy-compressed`
  to estimate local bond compression during path construction.
- Community partitioning with `spinglass` and `labelprop`, and dendrogram
  search with `betweenness` and `walktrap` require the optional igraph package.
- `flowcutter` needs the `flow_cutter_pace17` executable and NetworkX.
  `quickbb` needs `quickbb_64`. Both drivers validate the ordering and stop
  after three empty results, increasing the time limit by 50% per retry.
- `AutoOptimizer`, `estimate_optimal_hardness()`, and `find_path()` dispatch.
- `ContractionTree` traversal, statistics, slicing, subtree reconfiguration,
  and slice-and-reconfigure operations.
- `SliceFinder`, contraction costs, slicing objectives, `HyperGraph`,
  `LineGraph`, node-operation backends, and `plan_greedy()`.

Set `parallel=2` to run trials in two spawned CPU processes. Guard the script
entry point with `if __name__ == "__main__"`. Trial inputs must be picklable.
An integer `optlib_opts={"seed": 17}` fixes proposals and worker seeds. Trials
are scored in proposal order. Early stopping waits for the active batch.
Parallel trials have a separate random stream from the serial reference.
Pass `slicing_reconf_opts={"target_size": 256}` to refine each trial before
scoring. Explicit `slicing_opts` and `reconf_opts` configure standalone
slicing and subtree stages. Pass `None` for unused stages.

`HyperCompressedOptimizer(chi=4)` searches surface orderings with
`greedy-compressed`, `greedy-span`, and optionally `kahypar-agglom`.
`greedy-span-max` fixes the starting point at maximum centrality.
Compressed trees estimate FLOPs, writes, maximum tensor size and peak
memory for both early and late compression. The corresponding `*_exact`
methods retain exact path costs. These estimates do not execute an SVD.

Compressed paths support `windowed_reconfigure()`, `compressed_reconfigure()`
and `simulated_anneal()`. Use `order_only=True` on either reconfiguration
method to restrict the search to the current tree topology. Window sizes
are clamped to the path length. A bounded branch-and-bound run that finds
no feasible candidate retains the input tree.

Exact trees support seeded `simulated_anneal()` and `parallel_temper()`.
Pass `forested=True` in subtree or sliced reconfiguration options to refine
several candidate trees per round. Local worker pools support process and
thread execution. Distributed backends require the matching optional packages.
Use `parallel=False` for serial refinement. Random greedy distributes its
trial budget over workers in deterministic submission order.

## Reusable searches

`ReusableHyperOptimizer`, `ReusableRandomGreedyOptimizer` and
`ReusableHyperCompressedOptimizer` store path and slice metadata in memory
or in locked JSON files. Use `hash_query()` to check for a miss and
`update_from_tree()` to save an improved plan. `last_opt` and `cache_hit`
are local to the calling thread.

The default `hash_method="native"` preserves label rebinding and ordered
output axes. Set `hash_method="a"` or `"b"` for cotengra 0.8.3 geometry
hashes. Physical cache keys additionally isolate optimizer settings and
dimension bindings. The cache does not load upstream pickle files.
`directory_split="auto"` recognizes flat records and defaults to two-digit
subdirectories. `cleanup()` removes verified records owned by this configuration,
leaving lock files and unrelated data in place.

## Module Layout

Use the public imports in `planning/__init__.py` from application code.
The subpackages below contain implementation details. Import optional
dependencies inside the operation that needs them.

| Package | Role |
| --- | --- |
| `pathfinders/` | Build candidate contraction paths, including optional graph solvers. |
| `samplers/` | Propose parameters for trials scored by `hyper.py`. |
| `visualization/` | Draw a tree or search history after planning. |
| `rust/` | Accelerate selected CPU planning operations when the extension is available. |

The bridge in `../planner_backend.py` selects a planner and applies slicing
settings. `../planner_metadata.py` normalizes tensor shapes and scalar dtypes
without allocating tensor storage. Both stay outside the Torch-free core.

| Module | Responsibility |
| --- | --- |
| `graph.py` | `ContractionProblem` and shape-free input validation |
| `cost.py` | Leg arithmetic, contraction costs, and slicing objectives |
| `greedy.py` | Greedy and optimal search, processor, and path conversion |
| `pathfinders/kahypar.py`, `pathfinders/kahypar_profiles.py` | Sparse hypergraph partitioning and SEA20 configuration |
| `pathfinders/compressed_greedy.py` | Compressed greedy and spanning paths |
| `compressed.py`, `compressed_cost.py`, `compressed_tree.py` | Compression simulation, scoring and traversal |
| `partition.py`, `pathfinders/labels.py` | Recursive and agglomerative label partitioning |
| `pathfinders/edgesort.py`, `pathfinders/random.py` | Edge elimination and random pairs |
| `search.py` | Random-greedy multi-start search and optimizer state |
| `registry.py`, `pathfinders/igraph.py`, `pathfinders/solvers.py`, `treedecomp.py` | Driver registration and optional graph solvers |
| `hyper.py` | Serial and parallel trial scheduling and scoring |
| `reusable.py`, `cache.py` | Reusable tree search and atomic plan records |
| `hypergraph.py` | Hypergraph and line-graph helpers |
| `nodeops.py` | Frozenset, bitset, and SSA node operations |
| `tree.py`, `tree_meta.py` | Construction, traversal and shared tree state |
| `tree_nodes.py`, `tree_order.py` | Node accounting, path ordering and summaries |
| `tree_refine.py`, `forest.py`, `anneal.py` | Slicing and local or multi-tree refinement |
| `parallel.py` | Pool management, worker setup and task dispatch |
| `slicing.py` | `SliceFinder` |
| `reconfigure.py` | Auto/optimal dispatch and optimal hardness |
| `planner.py` | `ContractionPlan`, `SlicingConfig`, and `plan_greedy()` |
| `utils.py` | Pure-Python planning helpers |

## Example

```python
from flagquantum.simulation.tensor_network.planning import (
    ContractionProblem,
    SlicingConfig,
    plan_greedy,
)

problem = ContractionProblem(
    inputs=(("a", "x"), ("b", "x")),
    output=("a", "b"),
    size_dict={"a": 2, "b": 2, "x": 4},
)
plan = plan_greedy(
    problem,
    slicing=SlicingConfig(target_size=4, seed=0),
)
print(plan.ssa_path, plan.peak_size, plan.nslices)
```

Run the focused parity tests with:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest \
  tests/unit/test_planning_cotengra_parity.py \
  tests/unit/test_planning_random_greedy_cotengra_parity.py \
  tests/unit/test_planning_hyper_cotengra_parity.py \
  tests/unit/test_planning_reconfigure_cotengra_parity.py -q
```

The tests require `cotengra==0.8.3` and skip explicitly when it is absent.
They compare paths, tree topology and statistics, slicing decisions, scores,
trial state, exceptions, and RNG consumption against cotengra's pure-Python
serial implementation.

The planning benchmark is runnable with:

```bash
PYTHONDONTWRITEBYTECODE=1 python \
  benchmarks/runners/tn/benchmark_planning_vs_cotengra.py
```

It verifies strict parity before measuring timing and peak memory. Default
outputs are written under `artifacts/benchmarks/tensor_network/`; use
`--output-json` and `--output-md` to choose another location.

## Compatibility Notes

The frozen oracle is `cotengra==0.8.3` with `accel=False` and serial,
pure-Python execution. The native implementation does not reproduce
cotengra 0.8.3's single-leaf `ContractionTree.slice()` FLOP bookkeeping
defect. The native planner reports positive FLOPs on that input. Native
`BitSetInt` also returns a proper iterator for non-contiguous sets with
512 or more members. The upstream NumPy branch returns an ndarray directly
and raises TypeError during iteration. The parity tests record the
upstream failure separately and check all native member indices.

## Attribution

Source modules adapted from cotengra 0.8.3 retain the upstream copyright and
Apache-2.0 notice in their module docstrings. Upstream files, modifications,
and the frozen baseline are documented in
[UPSTREAM_SOFTWARE.md](../../../../docs/reference/UPSTREAM_SOFTWARE.md). The
complete upstream license is preserved in
[cotengra-0.8.3-LICENSE.md](../../../../docs/reference/licenses/cotengra-0.8.3-LICENSE.md).

## Optional Rust CPU kernels

A normal checkout works with Python alone for planning. To build the optional
extension from a checkout, use Rust 1.85 or newer and an environment that
already has the project's Python build dependencies and PyTorch installed.

```bash
python -m pip install setuptools-rust==1.14.0
FQ_BUILD_TN_RUST=1 python setup.py build_rust --inplace --release
python -m pytest -q tests/unit/test_tn_rust_planning.py
PYTHONPATH=. python benchmarks/runners/tn/benchmark_rust_planning.py --output rust-planning.json
```

Set `FQ_BUILD_TN_RUST=1` when building a wheel to include the extension.
This flag is independent of the compiler build. If the extension is available,
native planning dispatches eligible work automatically. Set
`FLAGQUANTUM_TN_RUST=0` before importing FlagQuantum to use Python throughout.
A missing module selects Python. A broken installed module raises its load error.

- Deterministic greedy search uses Rust after simplification with at least 12
  active terms, unit cost modifier and zero temperature. Python retains index
  normalization, simplification and path conversion. Disconnected searches
  that need final outer products retry with Python. `GreedyOptimizer(accel=False)`
  keeps the Python path.
- Hypergraph distances expand each incident hyperedge once per source when
  at least eight target nodes are requested. Node IDs must fit signed 64 bits.
- Default native slicing with at least 12 inputs scores internal axes for
  `write`, `size` and `flops`. Python applies the selected axes to the tree.
  Other objectives and randomized slicing use Python.

The extension accepts metadata only and releases the GIL during search.
Checked 128-bit cost overflow returns to Python arbitrary-precision arithmetic
before mutating the plan. The optional extension does not depend on cotengra,
cotengrust or a GPU runtime. The benchmark checks exact results before timing
and reports separate medians for paths, distances, slicing and the full
metadata plan on closed grids. Numerical contraction time is excluded.


## Reusable hyper search

```python
from flagquantum.simulation.tensor_network.planning import ReusableHyperOptimizer

optimizer = ReusableHyperOptimizer(directory="work/tn-plans", max_repeats=8)
tree = optimizer.search(("ab", "bc", "cd"), "ad", dict.fromkeys("abcd", 2))
path = optimizer(("ab", "bc", "cd"), "ad", dict.fromkeys("abcd", 2))
assert optimizer.cache_hit
```

Omit the directory for an in-memory cache. The key includes ordered input
and output positions, dimensions and JSON-compatible optimizer options.
Consistent label renaming reuses the same path. Each call rebuilds a fresh
tree with the current labels and cached cuts. Use `search` for sliced trees
because the path alone omits slice information. Use `overwrite=True` to
refresh or `cache_only=True` to raise KeyError on a miss. With
`overwrite="improved"`, the search runs again and replaces an existing
record only for a strictly better objective score. A retained incumbent
sets `cache_hit` even when a new candidate was evaluated. Disk caching
requires a writable directory with POSIX advisory locks and atomic rename.


## Automatic path selection

Both `auto` and `auto-hq` switch from exact search to native hyper search
at their hardness cutoffs (250 and 650). The native presets use the random
sampler with supported greedy drivers, with larger subtrees for auto-hq.
The default cached mode keeps an optimizer per thread. With `cache=False`,
each new search starts without an incumbent from a previous network.

## Array planning

Use `array_contract_tree(inputs, output, shapes=...)` with arbitrary hashable
indices or `einsum_tree("ab,bc->ac", (2, 3), (3, 4))` with shapes. The array
form infers output axes in appearance order. Equation syntax uses sorted
singletons and places implicit ellipses first. Interleaved shapes and indices,
explicit paths, optimizer search methods and existing trees are supported.

`array_contract_path` caches up to 16,384 normalized requests with full key
equality. Treat returned paths as read-only or pass `cache=False`.
`register_preset` invalidates prior path lookups and can register aliases
with optional opt_einsum. Built-in presets stay local. Unlike the reference,
shape inference rejects rank mismatches and incompatible dimensions, preserves
the larger broadcast dimension and skips redundant unary index sorting.

The optional optlibs `optuna`, `cmaes`, `nevergrad` and `skopt` load the
corresponding library only on sampler setup. For `skopt` the distribution is
`scikit-optimize`. Pass library-specific options in `optlib_opts`. The Optuna
adapter preserves the application's logging level.

## Hyper search defaults

`HyperOptimizer()` pairs greedy with KaHyPar when available, otherwise
labels. Default sampling selects Optuna, CMA-ES or Subplex in that order.
The lower-overhead AutoOptimizer chooses CMA-ES, Nevergrad or SS-ES.
With all refinement options left on auto, exact search applies subtree
reconfiguration. Specifying one stage disables the other automatic stages.
For reproducible baselines select the sampler, methods and seeds explicitly.
Progress and tabular reports use optional tqdm and pandas respectively.

Alternatively, pass `parallel=True`, `"auto"`, `"threads"`,
`"concurrent.futures"`, `"loky"`, `"dask"`, `"ray"` or a supported
executor to hyper search. Pool mode has bounded outstanding work, reports
in completion order and cancels remaining queued tasks at early exit.
Already running work can finish. The caller retains ownership of supplied
executors. A seed fixes proposal and trial streams, but adaptive feedback
can depend on completion order. For proposal-order reproducibility use an
explicit positive integer count.

The tensor-network bridge uses local planning for both `planner_backend="auto"`
and `"native"`. Unsupported methods raise a local error. Only explicit
`"reference"` selection (argument or environment) loads cotengra.

## Multiple configurations

`ContractionTreeMulti.from_path(..., sliced_inds=("a", "e"), path=path)`
models several fixed values of selected indices. Dense, uniform and linear
multiplicity estimates are available. Use `exact_multi_stats(configs)` for
actual assignments, e.g. `[{"a": 0, "e": 0}, {"a": 0, "e": 1}]`. Estimates
count pairwise intermediate storage, excluding the original inputs.
`contract_configs(arrays, configs)` yields one result per assignment in
input order, sharing subtrees and releasing them after the last consumer.
It materializes the schedule before execution. Repeated results may alias.
Use `contract(arrays)` to evaluate the full equation instead.

In 0.8.3 HyperMultiOptimizer references uninitialized attributes and missing
setters. The native extension accepts `varmults` as the labels to vary and
`numconfigs` as the number of assignments. Dimensions come from the problem.
Each proposed path is rebuilt with the selected multi-objective before
scoring. The default estimate assumes independent uniform draws.
`ReusableHyperMultiOptimizer` stores paths and variable indices, without
persisting arrays. Additional slicing during multi search is unsupported.

Use `optimize_simplify` for preprocessing alone. It may return an incomplete
path, including unary reductions. Pass the original input count to
`linear_to_ssa` and `ssa_to_linear` when converting partial paths.
The `greedy_optimize`, `optimal_optimize` and `optimal_outer_optimize`
presets are callable. The QuickBB and FlowCutter functions require their
respective external solver executables.

Plotting dependencies load on demand. For example, call
`fig, ax = tree.plot_ring(show_and_close=False)` with Matplotlib, NetworkX
and SciPy installed. Trial, slicing and contraction diagnostics also offer
Altair charts with pandas. Matplotlib slicing plots use Seaborn.
A span layout requires an embedding in the original graph. If no embedding
exists, use a ring or tent layout.

`contract_stats()` returns immutable `TreeStats` values. Both
`stats.flops` and `stats["flops"]` work. Use `dict(stats)` for a mutable
copy. The interface hash is a transient Python key, distinct from the
persistent geometry hashes. The ordered bit-set utilities preserve the
original subset object after in-place operators. This fixes an upstream
case where the variable became `None` after an in-place operation.

## Experimental parameter samplers

`de` (alias `diffev`) and `pe` (alias `parallelev`) use Python differential
and parallel evolution. Experimental `scipy`, `pymoo` and `smac` drivers load
optional packages when selected. PyMOO supports serial search. SciPy uses
one callback thread per outstanding request, routes out-of-order feedback
to the originating thread and shuts down workers at search exit. Both SciPy
and PyMOO require feedback on every trial, so leave `max_training_steps`
unset. SMAC writes its scenario data under a per-optimizer temporary directory.

The upstream 0.8.3 experimental modules refer to sibling modules in the
wrong package. Native drivers use the planning sampler registry and shared
parameter conversion functions. Evolutionary drivers release unused trial
tokens at generation boundaries.

## Experimental compressed path search

`pathfinders.compressed_mcts.MCTS(chi, max_rollouts=...)` scores aggregate peak
elements with late compression. It supports stochastic and optimizer-guided
rollouts. Without a limit it explores until the frontier is exhausted or
pruned. Small graphs can be enumerated with `prune=False`. The native
implementation initializes the running mean at zero, handles exhaustion
of the root and includes compressed dimensions in the state key.
`branchbound.CompressedTreeRefiner` prioritizes the highest peaks in a
collection and updates the reusable optimizer only on improvement. It
preserves the compression schedule and uses a peak objective for both
the order-only and unrestricted passes.

### opt_einsum interoperability

When installed, `opt_einsum` supplies its optimizer base class at import
time and can itself load NumPy. Pass native optimizers directly to
`opt_einsum.contract_path` or `opt_einsum.contract`. The fourth
`memory_limit` argument is accepted for protocol compatibility. Use
`SliceFinder(tree_or_info=info, target_size=...)` to search for a specific
size target from a returned PathInfo. Without opt_einsum, native planning
still works and requires no NumPy installation. Both `N` and `n_inputs`
are accepted for partial path conversions.

### Explicit incidence acceleration

With a freshly built extension, `get_hypergraph(..., accel=True)` and
`tree.get_hypergraph(accel=True)` invert dense label incidences in Rust.
Python retains arbitrary labels and node identifiers. Greedy, random-greedy
and optimal optimizers also accept `accel=True` for this preprocessing
step. Eligible deterministic greedy searches can additionally run the
existing Rust search. Stochastic selection and optimal dynamic programming
remain Python. Explicit requests fail if the incidence kernel is unavailable.
Automatic construction uses Python lists and freezes each incidence once,
avoiding repeated tuple copies and the boundary cost of a Rust call.

### Standalone utilities

`utils.DiskDict` accepts string and tuple keys. Use a **private trusted
directory** because reopening the mapping deserializes Python pickle values.
The storage format uses one SQLite file with transactional updates and
isolated cleanup. It does not open upstream cache files or share storage with
the JSON plan cache. Cached objects are local to a mapping instance. Reopen
the mapping to observe another writer's changes.

`pathfinders.kahypar.get_kahypar_profile_dir()` exposes the four bundled profiles
matching the installed KaHyPar version in a process-owned temporary directory.
