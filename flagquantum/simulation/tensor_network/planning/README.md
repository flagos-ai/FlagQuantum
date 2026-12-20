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
must not import `torch`, `triton`, or `cotengra`. Optional NumPy and NetworkX
imports remain lazy inside the hypergraph methods that need them.

## Supported Surface

- Greedy, optimal, and stateful random-greedy path planning.
- Pure-Python `HyperOptimizer` for `greedy` and `random-greedy` with
  the `random` and `random-uniform` optlibs.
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
scoring. Leave other refinement options at `None`.

Progress bars, annealing, standalone refinement options, methods
outside the greedy family, compressed contraction, and optimal-cutoff hyper
fallback are outside this surface. Unsupported requests fail explicitly rather
than silently changing the algorithm.

## Module Layout

| Module | Responsibility |
| --- | --- |
| `graph.py` | `ContractionProblem` and shape-free input validation |
| `cost.py` | Leg arithmetic, contraction costs, and slicing objectives |
| `greedy.py` | Greedy and optimal search, processor, and path conversion |
| `search.py` | Random-greedy multi-start search and optimizer state |
| `hyper.py` | Serial hyper-optimization, sampling, and trial scoring |
| `hypergraph.py` | Hypergraph and line-graph helpers |
| `nodeops.py` | Frozenset, bitset, and SSA node operations |
| `tree.py` | Contraction tree, statistics, slicing, and reconfiguration |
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
defect: cotengra reports negative FLOPs there, while the native planner
reports the correct positive count. This exception is isolated in tests and
does not relax parity for other behavior.

## Attribution

Source modules adapted from cotengra 0.8.3 retain the upstream copyright and
Apache-2.0 notice in their module docstrings. Upstream files, modifications,
and the frozen baseline are documented in
[UPSTREAM_SOFTWARE.md](../../../../docs/reference/UPSTREAM_SOFTWARE.md). The
complete upstream license is preserved in
[cotengra-0.8.3-LICENSE.md](../../../../docs/reference/licenses/cotengra-0.8.3-LICENSE.md).
