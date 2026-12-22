#!/usr/bin/env python3
"""Benchmark FlagQuantum's native planning core against cotengra 0.8.3.

All seven workloads are reconstructed and checked field-by-field for strict
parity against cotengra's pure-Python reference implementation before any
timing or peak-memory measurement begins. Any parity mismatch exits non-zero
without writing JSON or Markdown.

Timing and memory are measured separately: timing uses ``time.perf_counter``
without tracemalloc enabled, while peak memory uses ``tracemalloc`` in a
separate pass so allocation tracing does not distort the timing numbers.
"""

from __future__ import annotations

import argparse
import copy
import functools
import gc
import json
import math
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cotengra as ctg

if ctg.__version__ != "0.8.3":
    raise RuntimeError(
        "planning benchmarks require cotengra==0.8.3; "
        f"found {ctg.__version__!r}"
    )

from cotengra import presets as ctg_presets
from cotengra.pathfinders import path_basic as ctg_path_basic
from cotengra.pathfinders import path_greedy as ctg_path_greedy

from flagquantum.simulation.tensor_network.planning import (
    ContractionTree,
    HyperOptimizer,
    estimate_optimal_hardness,
    optimize_greedy,
    optimize_optimal,
)

REFERENCE_BACKEND_DESCRIPTION = (
    "cotengra 0.8.3 pure Python: path_basic.optimize_greedy "
    "(use_ssa=True), path_basic.optimize_optimal, and serial "
    "HyperOptimizer (accel=False semantics, parallel=False, no worker pool)"
)


def force_pure_python_reference() -> None:
    """Pin all exercised cotengra paths to pure-Python implementations."""
    reference_ssa_greedy = functools.partial(
        ctg_path_basic.optimize_greedy,
        use_ssa=True,
    )
    ctg_path_greedy.ssa_greedy_optimize = reference_ssa_greedy
    ctg_presets.greedy_optimize._optimize_fn = (
        ctg_path_basic.optimize_greedy
    )
    ctg_presets.optimal_optimize._optimize_fn = (
        ctg_path_basic.optimize_optimal
    )
    ctg_presets.optimal_outer_optimize._optimize_fn = (
        ctg_path_basic.optimize_optimal
    )

    for function_name in ("get_optimize_greedy", "get_optimize_optimal"):
        function = getattr(ctg_path_basic, function_name, None)
        cache_clear = getattr(function, "cache_clear", None)
        if cache_clear is not None:
            cache_clear()

    active = ctg_path_greedy.ssa_greedy_optimize
    if not (
        isinstance(active, functools.partial)
        and active.func is ctg_path_basic.optimize_greedy
        and active.keywords == {"use_ssa": True}
    ):
        raise AssertionError("failed to pin cotengra to pure-Python greedy")
    if (
        ctg_presets.greedy_optimize._optimize_fn
        is not ctg_path_basic.optimize_greedy
    ):
        raise AssertionError(
            "failed to pin cotengra greedy preset to pure Python"
        )
    if (
        ctg_presets.optimal_optimize._optimize_fn
        is not ctg_path_basic.optimize_optimal
    ):
        raise AssertionError(
            "failed to pin cotengra optimal preset to pure Python"
        )
    if (
        ctg_presets.optimal_outer_optimize._optimize_fn
        is not ctg_path_basic.optimize_optimal
    ):
        raise AssertionError(
            "failed to pin cotengra optimal-outer preset to pure Python"
        )


def normalize_path(
    path: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], ...] | None:
    if path is None:
        return None
    return tuple(tuple(int(index) for index in step) for step in path)


def canonical_node_signature(tree: Any, node: int) -> tuple[Any, ...]:
    if tree.is_leaf(node):
        return ("leaf", node)
    return (
        "node",
        tuple(
            canonical_node_signature(tree, child)
            for child in tree.children[node]
        ),
    )


def stats_dict(tree: Any) -> dict[str, int]:
    stats = tree.contract_stats()
    if isinstance(stats, Mapping):
        return dict(stats)
    return {
        "flops": stats.flops,
        "write": stats.write,
        "size": stats.size,
    }


def sorted_sliced_inputs(tree: Any) -> tuple[int, ...]:
    return tuple(sorted(int(index) for index in tree.sliced_inputs))


def sorted_slicing_data(tree: Any) -> tuple[tuple[Any, ...], ...]:
    rows = []
    for key, slice_info in tree.sliced_inds.items():
        rows.append(
            (
                (type(key).__name__, repr(key)),
                bool(slice_info.inner),
                (type(slice_info.ind).__name__, repr(slice_info.ind)),
                int(slice_info.size),
                (
                    None
                    if slice_info.project is None
                    else int(slice_info.project)
                ),
            )
        )
    return tuple(sorted(rows, key=repr))


def tree_signature(tree: Any) -> tuple[Any, ...]:
    return (
        int(tree.N),
        tree.root,
        canonical_node_signature(tree, tree.root),
        normalize_path(tree.get_path()),
        normalize_path(tree.get_ssa_path()),
        stats_dict(tree),
        tree.total_flops(),
        tree.max_size(),
        tree.multiplicity,
        sorted_sliced_inputs(tree),
        sorted_slicing_data(tree),
    )


def check_equal(name: str, native: Any, reference: Any) -> None:
    if native != reference:
        raise AssertionError(
            f"{name} mismatch:\n"
            f"  native:    {native!r}\n"
            f"  reference: {reference!r}"
        )


def check_tree_parity(
    name: str,
    native: ContractionTree,
    reference: Any,
) -> list[str]:
    """Compare all tree fields and return the names actually checked."""
    checked: list[str] = []
    check_equal(f"{name}: N", native.N, reference.N)
    checked.append("N")
    check_equal(f"{name}: root", native.root, reference.root)
    checked.append("root")
    check_equal(
        f"{name}: tree topology",
        canonical_node_signature(native, native.root),
        canonical_node_signature(reference, reference.root),
    )
    checked.append("tree_topology")
    check_equal(
        f"{name}: linear path",
        normalize_path(native.get_path()),
        normalize_path(reference.get_path()),
    )
    checked.append("linear_path")
    check_equal(
        f"{name}: SSA path",
        normalize_path(native.get_ssa_path()),
        normalize_path(reference.get_ssa_path()),
    )
    checked.append("ssa_path")
    check_equal(
        f"{name}: contract_stats",
        stats_dict(native),
        stats_dict(reference),
    )
    checked.append("contract_stats")
    check_equal(
        f"{name}: total_flops",
        native.total_flops(),
        reference.total_flops(),
    )
    checked.append("total_flops")
    check_equal(
        f"{name}: max_size",
        native.max_size(),
        reference.max_size(),
    )
    checked.append("max_size")
    check_equal(
        f"{name}: multiplicity",
        native.multiplicity,
        reference.multiplicity,
    )
    checked.append("multiplicity")
    return checked


def deterministic_best(optimizer: Any) -> dict[str, Any]:
    return {
        key: copy.deepcopy(value)
        for key, value in optimizer.best.items()
        if key not in ("tree", "time")
    }


def check_optimizer_parity(
    name: str,
    native: HyperOptimizer,
    reference: Any,
    native_global_state: Any,
    reference_global_state: Any,
) -> tuple[dict[str, Any], list[str]]:
    checked: list[str] = []

    def check(field: str, native_value: Any, reference_value: Any) -> None:
        check_equal(
            f"{name}: {field}",
            native_value,
            reference_value,
        )
        checked.append(field)

    check("max_repeats", native.max_repeats, reference.max_repeats)
    check("methods", native._methods, reference._methods)
    check("constants", native._constants, reference._constants)
    check("max_time", native.max_time, reference.max_time)
    check("progbar", native.progbar, reference.progbar)
    if native._pool is not None or reference._pool is not None:
        raise AssertionError(f"{name}: unexpected worker pool created")
    checked.append("worker_pool")
    check("nworkers", native._nworkers, 1)
    check("best_score", native.best_score, reference.best_score)
    check(
        "trials_since_best",
        native.trials_since_best,
        reference.trials_since_best,
    )
    check("method_choices", native.method_choices, reference.method_choices)
    check("param_choices", native.param_choices, reference.param_choices)
    check("scores", native.scores, reference.scores)
    check("costs_flops", native.costs_flops, reference.costs_flops)
    check("costs_write", native.costs_write, reference.costs_write)
    check("costs_size", native.costs_size, reference.costs_size)
    check("best", deterministic_best(native), deterministic_best(reference))
    check("trial_count", len(native.times), len(reference.times))
    for index, (native_time, reference_time) in enumerate(
        zip(native.times, reference.times, strict=True)
    ):
        if native_time < 0.0 or reference_time < 0.0:
            raise AssertionError(f"{name}: negative trial time at {index}")
    checked.append("trial_times")

    check(
        "sampler_rng_state",
        native._optimizer.sampler.rng.getstate(),
        reference._optimizer.sampler.rng.getstate(),
    )
    check("global_rng_state", native_global_state, reference_global_state)

    for sort in (None, "method", "combo", "size", "flops", "write", "other"):
        check_equal(
            f"{name}: get_trials(sort={sort!r})",
            native.get_trials(sort=sort),
            reference.get_trials(sort=sort),
        )
    checked.append("get_trials_all_sorts")

    native_has_tree = "tree" in native.best
    reference_has_tree = "tree" in reference.best
    if native_has_tree != reference_has_tree:
        raise AssertionError(
            f"{name}: best tree presence mismatch: "
            f"{native_has_tree!r} != {reference_has_tree!r}"
        )
    checked.append("best_tree_presence")
    if native_has_tree:
        best_tree_checks = check_tree_parity(
            f"{name}: best tree",
            native.tree,
            reference.tree,
        )
        checked.extend(
            f"best_tree.{field}" for field in best_tree_checks
        )
        check(
            "best_linear_path",
            normalize_path(native.path),
            normalize_path(reference.path),
        )
        check(
            "best_ssa_path",
            normalize_path(native.tree.get_ssa_path()),
            normalize_path(reference.tree.get_ssa_path()),
        )

    details = {
        "n_trials": len(native.scores),
        "best_score": native.best_score,
        "best_stats": stats_dict(native.tree),
        "best_flops": native.tree.total_flops(),
        "best_size": native.tree.max_size(),
    }
    return details, checked


@dataclass(frozen=True)
class NetworkSpec:
    name: str
    kind: str
    description: str
    inputs: tuple[tuple[Hashable, ...], ...]
    output: tuple[Hashable, ...]
    size_dict: dict[Hashable, int]
    methods: tuple[str, ...] = ()
    max_repeats: int = 0
    minimize: str = "flops"
    global_seed: int = 0
    optlib_seed: int = 0


@dataclass(frozen=True)
class PreparedWorkload:
    spec: NetworkSpec
    settings: dict[str, Any]
    parity: dict[str, Any]
    native_call: Callable[[], Any]
    reference_call: Callable[[], Any]


def build_mps(
    n_sites: int = 28,
    bond_dim: int = 4,
    phys_dim: int = 2,
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...], dict[str, int]]:
    inputs: list[tuple[str, ...]] = []
    size_dict: dict[str, int] = {}
    for site in range(n_sites):
        legs: list[str] = []
        if site > 0:
            left = f"bond{site}"
            legs.append(left)
            size_dict[left] = bond_dim
        physical = f"phys{site}"
        legs.append(physical)
        size_dict[physical] = phys_dim
        if site < n_sites - 1:
            right = f"bond{site + 1}"
            legs.append(right)
            size_dict[right] = bond_dim
        inputs.append(tuple(legs))
    output = tuple(f"phys{site}" for site in range(n_sites))
    return tuple(inputs), output, size_dict


def build_grid(
    rows: int,
    cols: int,
    edge_dim: int = 2,
    phys_dim: int = 2,
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...], dict[str, int]]:
    inputs: list[tuple[str, ...]] = []
    size_dict: dict[str, int] = {}
    for row in range(rows):
        for col in range(cols):
            legs: list[str] = []
            if row > 0:
                legs.append(f"vert{row - 1}_{col}")
            if row < rows - 1:
                legs.append(f"vert{row}_{col}")
            if col > 0:
                legs.append(f"horiz{row}_{col - 1}")
            if col < cols - 1:
                legs.append(f"horiz{row}_{col}")
            physical = f"phys{row}_{col}"
            legs.append(physical)
            size_dict[physical] = phys_dim
            inputs.append(tuple(legs))

    for row in range(rows - 1):
        for col in range(cols):
            size_dict[f"vert{row}_{col}"] = edge_dim
    for row in range(rows):
        for col in range(cols - 1):
            size_dict[f"horiz{row}_{col}"] = edge_dim

    output = tuple(
        f"phys{row}_{col}"
        for row in range(rows)
        for col in range(cols)
    )
    return tuple(inputs), output, size_dict


def build_hypergrid(
    rows: int = 5,
    cols: int = 5,
    edge_dim: int = 2,
    phys_dim: int = 2,
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...], dict[str, int]]:
    """Grid with 4-tensor hyperedges and repeated diagonal legs."""
    inputs: list[tuple[str, ...]] = []
    size_dict: dict[str, int] = {}
    for row in range(rows):
        for col in range(cols):
            legs: list[str] = []
            if row > 0:
                legs.append(f"vert{row - 1}_{col}")
            if row < rows - 1:
                legs.append(f"vert{row}_{col}")
            if col > 0:
                legs.append(f"horiz{row}_{col - 1}")
            if col < cols - 1:
                legs.append(f"horiz{row}_{col}")
            physical = f"phys{row}_{col}"
            legs.append(physical)
            size_dict[physical] = phys_dim

            if row in (0, rows - 1) and col in (0, cols - 1):
                legs.append("hyper_corners")
            if (row, col) in ((1, 1), (rows - 2, cols - 2)):
                legs.extend(("diag_trace", "diag_trace"))
            if row in (2, 3) and col in (2, 3):
                legs.append("hyper_center")
            inputs.append(tuple(legs))

    for row in range(rows - 1):
        for col in range(cols):
            size_dict[f"vert{row}_{col}"] = edge_dim
    for row in range(rows):
        for col in range(cols - 1):
            size_dict[f"horiz{row}_{col}"] = edge_dim
    size_dict["hyper_corners"] = edge_dim
    size_dict["diag_trace"] = edge_dim
    size_dict["hyper_center"] = 3

    output = tuple(
        f"phys{row}_{col}"
        for row in range(rows)
        for col in range(cols)
    )
    return tuple(inputs), output, size_dict


def make_workloads() -> list[NetworkSpec]:
    mps_inputs, mps_output, mps_sizes = build_mps()
    grid_inputs, grid_output, grid_sizes = build_grid(7, 7)
    greedy_inputs, greedy_output, greedy_sizes = build_grid(8, 8)
    hyper_inputs, hyper_output, hyper_sizes = build_hypergrid()
    optimal_inputs, optimal_output, optimal_sizes = build_grid(3, 4)
    reconf_inputs, reconf_output, reconf_sizes = build_grid(3, 3)

    return [
        NetworkSpec(
            name="greedy_grid_8x8_dim2",
            kind="greedy",
            description=(
                "Single greedy path search, tree construction, and "
                "contract_stats on an open 8x8 grid (edge dim 2, phys dim 2)"
            ),
            inputs=greedy_inputs,
            output=greedy_output,
            size_dict=greedy_sizes,
            global_seed=1729,
        ),
        NetworkSpec(
            name="mps_28_chi4",
            kind="hyper",
            description="MPS with 28 sites, bond dimension 4, physical dim 2",
            inputs=mps_inputs,
            output=mps_output,
            size_dict=mps_sizes,
            methods=("greedy", "random-greedy"),
            max_repeats=32,
            minimize="flops",
            global_seed=12345,
            optlib_seed=20260101,
        ),
        NetworkSpec(
            name="grid_7x7_dim2",
            kind="hyper",
            description="Open 7x7 grid with edge dim 2 and physical dim 2",
            inputs=grid_inputs,
            output=grid_output,
            size_dict=grid_sizes,
            methods=("greedy", "random-greedy"),
            max_repeats=24,
            minimize="flops",
            global_seed=23456,
            optlib_seed=20260102,
        ),
        NetworkSpec(
            name="hypergrid_5x5",
            kind="hyper",
            description=(
                "Open 5x5 grid with two 4-tensor hyperedges (dims 2 and 3) "
                "and repeated trace legs"
            ),
            inputs=hyper_inputs,
            output=hyper_output,
            size_dict=hyper_sizes,
            methods=("greedy", "random-greedy"),
            max_repeats=24,
            minimize="flops",
            global_seed=34567,
            optlib_seed=20260103,
        ),
        NetworkSpec(
            name="grid_3x4_optimal",
            kind="optimal",
            description=(
                "Exact dynamic-programming optimal path, tree construction, "
                "and hardness estimate on an open 3x4 grid"
            ),
            inputs=optimal_inputs,
            output=optimal_output,
            size_dict=optimal_sizes,
            minimize="flops",
        ),
        NetworkSpec(
            name="grid_3x3_greedy_reconfigure",
            kind="reconfigure",
            description=(
                "Fresh greedy tree followed by four non-in-place subtree "
                "reconfiguration iterations seeded by random.Random(7)"
            ),
            inputs=reconf_inputs,
            output=reconf_output,
            size_dict=reconf_sizes,
            minimize="flops",
        ),
        NetworkSpec(
            name="grid_3x3_slice_reconfigure",
            kind="slice-reconfigure",
            description=(
                "Fresh greedy tree followed by interleaved slicing and "
                "subtree reconfiguration to target max size 64, seeded by "
                "random.Random(7)"
            ),
            inputs=reconf_inputs,
            output=reconf_output,
            size_dict=reconf_sizes,
            minimize="flops",
        ),
    ]


def fresh_optimizer_options(spec: NetworkSpec) -> dict[str, Any]:
    return {
        "methods": tuple(spec.methods),
        "minimize": spec.minimize,
        "max_repeats": spec.max_repeats,
        "parallel": False,
        "progbar": False,
        "simulated_annealing_opts": None,
        "slicing_opts": None,
        "slicing_reconf_opts": None,
        "reconf_opts": None,
        "optlib": "random",
        "optlib_opts": {"seed": spec.optlib_seed},
    }


def run_native_optimizer(
    spec: NetworkSpec,
) -> tuple[HyperOptimizer, Any]:
    random.seed(spec.global_seed)
    optimizer = HyperOptimizer(**fresh_optimizer_options(spec))
    optimizer.search(spec.inputs, spec.output, spec.size_dict)
    return optimizer, random.getstate()


def run_reference_optimizer(
    spec: NetworkSpec,
) -> tuple[Any, Any]:
    random.seed(spec.global_seed)
    optimizer = ctg.HyperOptimizer(**fresh_optimizer_options(spec))
    if optimizer._pool is not None:
        raise AssertionError("reference optimizer unexpectedly created a pool")
    optimizer.search(spec.inputs, spec.output, spec.size_dict)
    return optimizer, random.getstate()


def run_native_greedy(spec: NetworkSpec) -> tuple[Any, ContractionTree]:
    random.seed(spec.global_seed)
    ssa_path = optimize_greedy(
        spec.inputs,
        spec.output,
        spec.size_dict,
        costmod=1.0,
        temperature=0.0,
        simplify=True,
        use_ssa=True,
    )
    tree = ContractionTree.from_path(
        spec.inputs,
        spec.output,
        spec.size_dict,
        ssa_path=ssa_path,
    )
    tree.contract_stats()
    return ssa_path, tree


def run_reference_greedy(spec: NetworkSpec) -> tuple[Any, Any]:
    random.seed(spec.global_seed)
    ssa_path = ctg_path_basic.optimize_greedy(
        spec.inputs,
        spec.output,
        spec.size_dict,
        costmod=1.0,
        temperature=0.0,
        simplify=True,
        use_ssa=True,
    )
    tree = ctg.ContractionTree.from_path(
        spec.inputs,
        spec.output,
        spec.size_dict,
        ssa_path=ssa_path,
    )
    tree.contract_stats()
    return ssa_path, tree


def run_native_optimal(spec: NetworkSpec) -> dict[str, Any]:
    hardness = estimate_optimal_hardness(spec.inputs)
    ssa_path = optimize_optimal(
        spec.inputs,
        spec.output,
        spec.size_dict,
        minimize=spec.minimize,
        simplify=True,
        use_ssa=True,
    )
    tree = ContractionTree.from_path(
        spec.inputs,
        spec.output,
        spec.size_dict,
        ssa_path=ssa_path,
    )
    tree.contract_stats()
    return {
        "hardness": hardness,
        "ssa_path": ssa_path,
        "tree": tree,
    }


def run_reference_optimal(spec: NetworkSpec) -> dict[str, Any]:
    hardness = ctg_presets.estimate_optimal_hardness(spec.inputs)
    ssa_path = ctg_path_basic.optimize_optimal(
        spec.inputs,
        spec.output,
        spec.size_dict,
        minimize=spec.minimize,
        simplify=True,
        use_ssa=True,
    )
    tree = ctg.ContractionTree.from_path(
        spec.inputs,
        spec.output,
        spec.size_dict,
        ssa_path=ssa_path,
    )
    tree.contract_stats()
    return {
        "hardness": hardness,
        "ssa_path": ssa_path,
        "tree": tree,
    }


def run_native_reconfiguration(spec: NetworkSpec) -> dict[str, Any]:
    _, tree = run_native_greedy(spec)
    before = tree_signature(tree)
    rng = random.Random(7)
    if spec.kind == "reconfigure":
        result = tree.subtree_reconfigure(
            subtree_size=4,
            maxiter=4,
            seed=rng,
            minimize=spec.minimize,
            inplace=False,
        )
    elif spec.kind == "slice-reconfigure":
        result = tree.slice_and_reconfigure(
            target_size=64,
            step_size=2,
            temperature=0.0,
            max_repeats=4,
            reconf_opts={"seed": rng},
            inplace=False,
        )
    else:
        raise ValueError(f"not a reconfiguration workload: {spec.kind!r}")
    return {
        "initial_tree": tree,
        "result": result,
        "rng_state": rng.getstate(),
        "original_tree_unchanged": tree_signature(tree) == before,
    }


def run_reference_reconfiguration(spec: NetworkSpec) -> dict[str, Any]:
    _, tree = run_reference_greedy(spec)
    before = tree_signature(tree)
    rng = random.Random(7)
    if spec.kind == "reconfigure":
        result = tree.subtree_reconfigure(
            subtree_size=4,
            maxiter=4,
            seed=rng,
            minimize=spec.minimize,
            inplace=False,
        )
    elif spec.kind == "slice-reconfigure":
        result = tree.slice_and_reconfigure(
            target_size=64,
            step_size=2,
            temperature=0.0,
            max_repeats=4,
            reconf_opts={"seed": rng},
            inplace=False,
        )
    else:
        raise ValueError(f"not a reconfiguration workload: {spec.kind!r}")
    return {
        "initial_tree": tree,
        "result": result,
        "rng_state": rng.getstate(),
        "original_tree_unchanged": tree_signature(tree) == before,
    }


def check_optimal_parity(
    name: str,
    native: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    checked: list[str] = []
    check_equal(
        f"{name}: hardness",
        native["hardness"],
        reference["hardness"],
    )
    checked.append("hardness")
    if not native["hardness"] > 250:
        raise AssertionError(
            f"{name}: expected hardness > 250, got {native['hardness']!r}"
        )
    check_equal(
        f"{name}: returned SSA path",
        normalize_path(native["ssa_path"]),
        normalize_path(reference["ssa_path"]),
    )
    checked.append("returned_ssa_path")
    checked.extend(
        check_tree_parity(
            f"{name}: optimal tree",
            native["tree"],
            reference["tree"],
        )
    )
    parity_details = {
        "hardness": native["hardness"],
        "n_nodes": native["tree"].N,
        "stats": stats_dict(native["tree"]),
        "total_flops": native["tree"].total_flops(),
        "max_size": native["tree"].max_size(),
    }
    return parity_details, checked


def check_reconfiguration_parity(
    spec: NetworkSpec,
    native: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    name = spec.name
    checked: list[str] = []
    initial_tree_checks = check_tree_parity(
        f"{name}: initial tree",
        native["initial_tree"],
        reference["initial_tree"],
    )
    checked.extend(
        f"initial_tree.{field}" for field in initial_tree_checks
    )
    check_equal(
        f"{name}: rng state",
        native["rng_state"],
        reference["rng_state"],
    )
    checked.append("rng_state")
    if native["original_tree_unchanged"] is not True:
        raise AssertionError(
            f"{name}: native original tree was mutated by non-inplace call"
        )
    if reference["original_tree_unchanged"] is not True:
        raise AssertionError(
            f"{name}: reference original tree was mutated by non-inplace call"
        )
    checked.append("original_tree_unchanged")

    native_result = native["result"]
    reference_result = reference["result"]
    checked.extend(
        check_tree_parity(
            f"{name}: reconfigured tree",
            native_result,
            reference_result,
        )
    )
    check_equal(
        f"{name}: sorted slicing data",
        sorted_slicing_data(native_result),
        sorted_slicing_data(reference_result),
    )
    checked.append("sorted_slicing_data")
    check_equal(
        f"{name}: sliced inputs",
        sorted_sliced_inputs(native_result),
        sorted_sliced_inputs(reference_result),
    )
    checked.append("sliced_inputs")

    parity_details = {
        "n_nodes": native_result.N,
        "stats": stats_dict(native_result),
        "total_flops": native_result.total_flops(),
        "max_size": native_result.max_size(),
        "multiplicity": native_result.multiplicity,
        "sliced_inputs": list(sorted_sliced_inputs(native_result)),
        "sliced_indices": [
            str(index) for index in native_result.sliced_inds
        ],
    }
    return parity_details, checked


def settings_for_spec(spec: NetworkSpec) -> dict[str, Any]:
    if spec.kind == "greedy":
        return {
            "costmod": 1.0,
            "temperature": 0.0,
            "simplify": True,
            "use_ssa": True,
            "global_seed": spec.global_seed,
        }
    if spec.kind == "hyper":
        return {
            "methods": list(spec.methods),
            "max_repeats": spec.max_repeats,
            "minimize": spec.minimize,
            "optlib": "random",
            "optlib_seed": spec.optlib_seed,
            "global_seed": spec.global_seed,
        }
    if spec.kind == "optimal":
        return {
            "minimize": spec.minimize,
            "simplify": True,
            "use_ssa": True,
        }
    if spec.kind == "reconfigure":
        return {
            "initial_tree": "greedy",
            "subtree_size": 4,
            "maxiter": 4,
            "minimize": spec.minimize,
            "inplace": False,
            "seed": "random.Random(7)",
            "global_seed": spec.global_seed,
        }
    if spec.kind == "slice-reconfigure":
        return {
            "initial_tree": "greedy",
            "target_size": 64,
            "step_size": 2,
            "temperature": 0.0,
            "max_repeats": 4,
            "reconf_opts": {"seed": "random.Random(7)"},
            "inplace": False,
            "global_seed": spec.global_seed,
        }
    raise ValueError(f"unknown workload kind {spec.kind!r}")


def prepare_workload(spec: NetworkSpec) -> PreparedWorkload:
    """Validate parity and return fresh-tree callables without timing."""
    settings = settings_for_spec(spec)

    if spec.kind == "greedy":
        native_call = functools.partial(run_native_greedy, spec)
        reference_call = functools.partial(run_reference_greedy, spec)
        native_ssa, native_tree = native_call()
        reference_ssa, reference_tree = reference_call()
        check_equal(
            f"{spec.name}: returned SSA path",
            normalize_path(native_ssa),
            normalize_path(reference_ssa),
        )
        checked = ["returned_ssa_path"]
        checked.extend(
            check_tree_parity(
                f"{spec.name}: greedy tree",
                native_tree,
                reference_tree,
            )
        )
        parity_details = {
            "n_nodes": native_tree.N,
            "stats": stats_dict(native_tree),
            "total_flops": native_tree.total_flops(),
            "max_size": native_tree.max_size(),
        }
    elif spec.kind == "hyper":
        native_call = functools.partial(run_native_optimizer, spec)
        reference_call = functools.partial(run_reference_optimizer, spec)
        native_opt, native_state = native_call()
        reference_opt, reference_state = reference_call()
        parity_details, checked = check_optimizer_parity(
            spec.name,
            native_opt,
            reference_opt,
            native_state,
            reference_state,
        )
    elif spec.kind == "optimal":
        native_call = functools.partial(run_native_optimal, spec)
        reference_call = functools.partial(run_reference_optimal, spec)
        parity_details, checked = check_optimal_parity(
            spec.name,
            native_call(),
            reference_call(),
        )
    elif spec.kind in ("reconfigure", "slice-reconfigure"):
        native_call = functools.partial(
            run_native_reconfiguration,
            spec,
        )
        reference_call = functools.partial(
            run_reference_reconfiguration,
            spec,
        )
        parity_details, checked = check_reconfiguration_parity(
            spec,
            native_call(),
            reference_call(),
        )
    else:
        raise ValueError(f"unknown workload kind {spec.kind!r}")

    return PreparedWorkload(
        spec=spec,
        settings=settings,
        parity={
            "passed": True,
            "checked": checked,
            **parity_details,
        },
        native_call=native_call,
        reference_call=reference_call,
    )


def summarize_samples(samples: Sequence[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    return {
        "median": statistics.median(samples),
        "p95": percentile(ordered, 0.95),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": statistics.fmean(samples),
        "samples": list(samples),
    }


def percentile(ordered: Sequence[float], fraction: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * fraction
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def time_pair(
    native_call: Callable[[], Any],
    reference_call: Callable[[], Any],
    *,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    for _ in range(warmup):
        native_call()
        reference_call()

    native_samples: list[float] = []
    reference_samples: list[float] = []
    for repeat in range(repeats):
        order = [
            ("native", native_call, native_samples),
            ("reference", reference_call, reference_samples),
        ]
        if repeat % 2:
            order.reverse()
        for _, call, samples in order:
            gc.collect()
            was_enabled = gc.isenabled()
            try:
                if was_enabled:
                    gc.disable()
                start = time.perf_counter()
                call()
                elapsed = time.perf_counter() - start
            finally:
                if was_enabled:
                    gc.enable()
                gc.collect()
            samples.append(elapsed)

    return (
        summarize_samples(native_samples),
        summarize_samples(reference_samples),
    )


def measure_peak_memory(
    call: Callable[[], Any],
    *,
    repeats: int,
) -> int:
    call()
    peaks: list[int] = []
    for _ in range(repeats):
        gc.collect()
        tracemalloc.start()
        try:
            call()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        peaks.append(int(peak))
    return int(statistics.median(peaks))


def measure_workload(
    prepared: PreparedWorkload,
    *,
    warmup: int,
    timing_repeats: int,
    memory_repeats: int,
) -> dict[str, Any]:
    native_timing, reference_timing = time_pair(
        prepared.native_call,
        prepared.reference_call,
        warmup=warmup,
        repeats=timing_repeats,
    )
    native_peak = measure_peak_memory(
        prepared.native_call,
        repeats=memory_repeats,
    )
    reference_peak = measure_peak_memory(
        prepared.reference_call,
        repeats=memory_repeats,
    )

    spec = prepared.spec
    return {
        "name": spec.name,
        "kind": spec.kind,
        "description": spec.description,
        "n_tensors": len(spec.inputs),
        "n_labels": len(spec.size_dict),
        "settings": prepared.settings,
        "parity": dict(prepared.parity),
        "timing_seconds": {
            "native": native_timing,
            "reference": reference_timing,
            "native_over_reference": {
                "median": (
                    native_timing["median"] / reference_timing["median"]
                ),
                "p95": native_timing["p95"] / reference_timing["p95"],
            },
        },
        "peak_memory_bytes": {
            "native": native_peak,
            "reference": reference_peak,
            "native_over_reference": native_peak / reference_peak,
        },
    }


def geometric_mean(values: Sequence[float]) -> float:
    return math.exp(
        sum(math.log(value) for value in values) / len(values)
    )


def format_ratio(value: float) -> str:
    return f"{value:.3f}x"


def measure_budgeted_search(
    spec: NetworkSpec, seconds: float, repeats: int
) -> list[dict[str, Any]]:
    """Compare serial search quality at equal soft deadlines after parity checks."""
    samples = []
    drivers = (("native", HyperOptimizer), ("reference", ctg.HyperOptimizer))
    for repeat in range(repeats):
        options = fresh_optimizer_options(spec)
        options.update(
            max_time=seconds,
            max_repeats=max(4096, math.ceil(16384 * seconds)),
            optlib_opts={"seed": spec.optlib_seed + repeat},
        )
        for name, driver in (drivers[::-1] if repeat % 2 else drivers):
            random.seed(spec.global_seed + repeat)
            optimizer = driver(**copy.deepcopy(options))
            start = time.perf_counter()
            tree = optimizer.search(spec.inputs, spec.output, spec.size_dict)
            elapsed = time.perf_counter() - start
            samples.append(
                {
                    "trial_limit": options["max_repeats"],
                    "backend": name,
                    "repeat": repeat,
                    "elapsed_seconds": elapsed,
                    "trials": len(optimizer.scores),
                    "flops": int(tree.total_flops()),
                    "peak_elements": int(tree.max_size()),
                    "width_log2": float(tree.contraction_width()),
                }
            )
    return samples


def render_markdown(results: dict[str, Any]) -> str:
    n_workloads = len(results["workloads"])
    lines = [
        "# FlagQuantum Planning vs cotengra 0.8.3 Benchmark",
        "",
        f"Generated: {results['generated_at']}",
        "",
        f"Reference backend: {results['environment']['reference_backend']}.",
        "",
        f"Environment: Python {results['environment']['python']}, "
        f"cotengra {results['environment']['cotengra_version']}, "
        f"platform `{results['environment']['platform']}`.",
        "",
        f"Parity gate: all {n_workloads} workloads were reconstructed fresh "
        "and checked field-by-field before any timing or peak-memory "
        "measurement. A parity mismatch exits non-zero and writes no report.",
        "",
        f"Timing: `time.perf_counter`, {results['config']['warmup']} warmup + "
        f"{results['config']['timing_repeats']} measured repeats, alternating "
        "native/reference order, fresh tree and RNG per call, GC paused during "
        "each timed call and collected before/after.",
        "",
        f"Memory: `tracemalloc` peak in a separate pass, "
        f"{results['config']['memory_repeats']} repeats (median), also with "
        "a fresh tree and RNG per call.",
        "",
        "Ratios are `native / cotengra`; values below 1.000 mean native is "
        "faster or uses less memory.",
        "",
        "All parity checks passed: **"
        f"{'yes' if results['summary']['all_parity_passed'] else 'no'}**",
        "",
        "| Workload | Kind | Tensors | Trials | Native median (ms) | "
        "cotengra median (ms) | Median ratio | Native P95 (ms) | "
        "cotengra P95 (ms) | P95 ratio | Native peak (MiB) | "
        "cotengra peak (MiB) | Memory ratio | Parity |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | :---: |",
    ]
    for workload in results["workloads"]:
        timing = workload["timing_seconds"]
        memory = workload["peak_memory_bytes"]
        n_trials = workload["parity"].get("n_trials", "-")
        lines.append(
            "| {name} | {kind} | {tensors} | {trials} | {n_med:.3f} | "
            "{r_med:.3f} | {med_ratio} | {n_p95:.3f} | {r_p95:.3f} | "
            "{p95_ratio} | {n_mem:.3f} | {r_mem:.3f} | {mem_ratio} | "
            "{parity} |".format(
                name=workload["name"],
                kind=workload["kind"],
                tensors=workload["n_tensors"],
                trials=n_trials,
                n_med=timing["native"]["median"] * 1000.0,
                r_med=timing["reference"]["median"] * 1000.0,
                med_ratio=format_ratio(timing["native_over_reference"]["median"]),
                n_p95=timing["native"]["p95"] * 1000.0,
                r_p95=timing["reference"]["p95"] * 1000.0,
                p95_ratio=format_ratio(timing["native_over_reference"]["p95"]),
                n_mem=memory["native"] / (1024 * 1024),
                r_mem=memory["reference"] / (1024 * 1024),
                mem_ratio=format_ratio(memory["native_over_reference"]),
                parity="PASS" if workload["parity"]["passed"] else "FAIL",
            )
        )

    if results.get("budgeted_search"):
        lines.extend(
            [
                "",
                "## Search quality under equal time budgets",
                "",
                f"Each serial search has a soft deadline of {results['config']['search_seconds']} s. "
                "The deadline covers search after sampler setup. Both engines finish the current trial. Medians include any overrun. "
                "Each pair shares the same seeds and the starting engine alternates. "
                "Trial counts and final paths can differ after the fixed-trial parity gate.",
                "",
                "| Workload | Engine | Elapsed ms | Trials | FLOPs | Peak elements | Width (log2) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, samples in results["budgeted_search"].items():
            for engine in ("native", "reference"):
                rows = [row for row in samples if row["backend"] == engine]
                medians = {
                    key: statistics.median(row[key] for row in rows)
                    for key in (
                        "elapsed_seconds",
                        "trials",
                        "flops",
                        "peak_elements",
                        "width_log2",
                    )
                }
                lines.append(
                    f"| {name} | {engine} | {medians['elapsed_seconds'] * 1000:.2f} | "
                    f"{medians['trials']:g} | {medians['flops']:,} | "
                    f"{medians['peak_elements']:,} | {medians['width_log2']:.3f} |"
                )

    summary = results["summary"]
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- Median timing ratio (geometric mean): "
            f"{format_ratio(summary['median_timing_ratio_geomean'])}",
            f"- P95 timing ratio (geometric mean): "
            f"{format_ratio(summary['p95_timing_ratio_geomean'])}",
            f"- Peak memory ratio (geometric mean): "
            f"{format_ratio(summary['peak_memory_ratio_geomean'])}",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-repeats", type=int, default=9)
    parser.add_argument("--memory-repeats", type=int, default=3)
    parser.add_argument(
        "--search-seconds",
        type=float,
        default=0.0,
        help="Soft deadline per hyper search, zero disables the comparison",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path.cwd()
        / "artifacts"
        / "benchmarks"
        / "tensor_network"
        / "planning_vs_cotengra_results.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path.cwd()
        / "artifacts"
        / "benchmarks"
        / "tensor_network"
        / "planning_vs_cotengra_results.md",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not math.isfinite(args.search_seconds) or args.search_seconds < 0:
        raise ValueError("--search-seconds must be finite and non-negative")
    if args.timing_repeats < 1:
        raise ValueError("--timing-repeats must be at least 1")
    if args.memory_repeats < 1:
        raise ValueError("--memory-repeats must be at least 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")

    force_pure_python_reference()
    try:
        prepared_workloads = [
            prepare_workload(spec) for spec in make_workloads()
        ]
    except Exception as error:
        print(
            "Parity validation failed before measurement; no JSON or "
            f"Markdown written: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1

    workloads = [
        measure_workload(
            prepared,
            warmup=args.warmup,
            timing_repeats=args.timing_repeats,
            memory_repeats=args.memory_repeats,
        )
        for prepared in prepared_workloads
    ]

    median_ratios = [
        result["timing_seconds"]["native_over_reference"]["median"]
        for result in workloads
    ]
    p95_ratios = [
        result["timing_seconds"]["native_over_reference"]["p95"]
        for result in workloads
    ]
    memory_ratios = [
        result["peak_memory_bytes"]["native_over_reference"] for result in workloads
    ]

    results = {
        "schema_version": 3,
        "budgeted_search": {
            item.spec.name: measure_budgeted_search(
                item.spec, args.search_seconds, args.timing_repeats
            )
            for item in prepared_workloads
            if args.search_seconds and item.spec.kind == "hyper"
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cotengra_version": ctg.__version__,
            "reference_backend": REFERENCE_BACKEND_DESCRIPTION,
        },
        "config": {
            "search_seconds": args.search_seconds,
            "warmup": args.warmup,
            "timing_repeats": args.timing_repeats,
            "memory_repeats": args.memory_repeats,
        },
        "summary": {
            "all_parity_passed": all(
                workload["parity"]["passed"] for workload in workloads
            ),
            "median_timing_ratio_geomean": geometric_mean(median_ratios),
            "p95_timing_ratio_geomean": geometric_mean(p95_ratios),
            "peak_memory_ratio_geomean": geometric_mean(memory_ratios),
        },
        "workloads": workloads,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            results,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    args.output_md.write_text(render_markdown(results), encoding="utf-8")

    print(render_markdown(results))
    print(f"JSON written to {args.output_json}")
    print(f"Markdown written to {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
