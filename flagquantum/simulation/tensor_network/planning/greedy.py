"""Greedy contraction-path planner derived from cotengra 0.8.3.

Derived from ``cotengra/pathfinders/path_basic.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under
Apache-2.0. Modifications: reduced to the CPU planning surface, adapted to
FlagQuantum's package layout and type annotations, and given explicit seed
handling. See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import bisect
import functools
import heapq
import itertools
import math
import random
from collections.abc import Hashable, Iterator, Mapping, Sequence
from typing import Any

from .cost import (
    compute_contracted,
    compute_flops,
    compute_simplified,
    compute_size,
    is_simplifiable,
)
from .graph import ContractionProblem
from .oe import PathOptimizer as PathOptimizer
from .utils import get_rng

DEFAULT_MAX_NEIGHBORS = 16


def _path_input_count(n_inputs: int | None, upstream_count: int | None) -> int | None:
    if (
        n_inputs is not None
        and upstream_count is not None
        and n_inputs != upstream_count
    ):
        raise ValueError("N and n_inputs disagree")
    return upstream_count if n_inputs is None else n_inputs


def compute_con_cost_flops(
    temp_legs: Any,
    appearances: Any,
    sizes: Any,
    iscore: Any,
    jscore: Any,
) -> Any:
    cost = 1
    for i in range(len(temp_legs) - 1, -1, -1):
        ix, ix_count = temp_legs[i]
        d = sizes[ix]
        cost *= d
        if ix_count == appearances[ix]:
            del temp_legs[i]

    return iscore + jscore + cost


def compute_con_cost_max(
    temp_legs: Any,
    appearances: Any,
    sizes: Any,
    iscore: Any,
    jscore: Any,
) -> Any:
    cost = 1
    for i in range(len(temp_legs) - 1, -1, -1):
        ix, ix_count = temp_legs[i]
        d = sizes[ix]
        cost *= d
        if ix_count == appearances[ix]:
            del temp_legs[i]

    return max((iscore, jscore, cost))


def compute_con_cost_size(
    temp_legs: Any,
    appearances: Any,
    sizes: Any,
    iscore: Any,
    jscore: Any,
) -> Any:
    size = 1
    for i in range(len(temp_legs) - 1, -1, -1):
        ix, ix_count = temp_legs[i]
        if ix_count == appearances[ix]:
            del temp_legs[i]
        else:
            size *= sizes[ix]

    return max((iscore, jscore, size))


def compute_con_cost_write(
    temp_legs: Any,
    appearances: Any,
    sizes: Any,
    iscore: Any,
    jscore: Any,
) -> Any:
    size = 1
    for i in range(len(temp_legs) - 1, -1, -1):
        ix, ix_count = temp_legs[i]
        if ix_count == appearances[ix]:
            del temp_legs[i]
        else:
            size *= sizes[ix]

    return iscore + jscore + size


def compute_con_cost_combo(
    temp_legs: Any,
    appearances: Any,
    sizes: Any,
    iscore: Any,
    jscore: Any,
    factor: Any,
) -> Any:
    cost = 1
    size = 1
    for i in range(len(temp_legs) - 1, -1, -1):
        ix, ix_count = temp_legs[i]
        d = sizes[ix]
        cost *= d
        if ix_count == appearances[ix]:
            del temp_legs[i]
        else:
            size *= d

    return iscore + jscore + (cost + factor * size)


def compute_con_cost_limit(
    temp_legs: Any,
    appearances: Any,
    sizes: Any,
    iscore: Any,
    jscore: Any,
    factor: Any,
) -> Any:
    cost = 1
    size = 1
    for i in range(len(temp_legs) - 1, -1, -1):
        ix, ix_count = temp_legs[i]
        d = sizes[ix]
        cost *= d
        if ix_count == appearances[ix]:
            del temp_legs[i]
        else:
            size *= d

    new_local_score = max(cost, factor * size)
    return iscore + jscore + new_local_score


@functools.lru_cache(128)
def parse_minimize_for_optimal(minimize: Any) -> Any:
    """Parse a cotengra optimal cost objective into its cost function."""
    if minimize == "flops":
        return compute_con_cost_flops
    if minimize == "max":
        return compute_con_cost_max
    if minimize == "size":
        return compute_con_cost_size
    if minimize == "write":
        return compute_con_cost_write

    minimize, *maybe_factor = minimize.split("-")

    if not maybe_factor:
        factor: float = 64
    else:
        (fstr,) = maybe_factor
        if fstr.isdigit():
            factor = int(fstr)
        else:
            factor = float(fstr)

    if minimize == "combo":
        return functools.partial(compute_con_cost_combo, factor=factor)
    if minimize == "limit":
        return functools.partial(compute_con_cost_limit, factor=factor)
    raise ValueError(f"Couldn't parse `minimize` value: {minimize}.")


class GumbelBatchedGenerator:
    """Standard-library Gumbel generator matching cotengra's RNG stream."""

    def __init__(self, seed: int | random.Random | None = None) -> None:
        self.rng: Any = get_rng(seed)

    def __call__(self) -> float:
        return -math.log(-math.log(self.rng.random()))


class ContractionProcessor:
    """Mutable graph used by the reference pure-Python greedy optimizer."""

    __slots__ = (
        "nodes",
        "edges",
        "indmap",
        "appearances",
        "sizes",
        "ssa",
        "ssa_path",
        "track_flops",
        "flops",
        "flops_limit",
    )

    def __init__(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, float],
        track_flops: bool = False,
        flops_limit: float = float("inf"),
        *,
        _accelerated: bool = False,
    ) -> None:
        self.nodes: dict[
            int,
            Sequence[tuple[int, int]],
        ] = {}
        self.edges: dict[int, dict[int, None]] = {}
        self.indmap: dict[Hashable, int] = {}
        self.appearances: list[int] = []
        self.sizes: list[Any] = []
        if _accelerated:
            from ._accelerate import incidence

            dense = []
            for node_index, term in enumerate(inputs):
                indices = [
                    self.indmap.setdefault(label, len(self.indmap))
                    for label in term
                    if size_dict[label] != 1
                ]
                dense.append(indices)
                self.nodes[node_index] = tuple((ix, 1) for ix in sorted(indices))
            self.sizes = [size_dict[label] for label in self.indmap]
            for label_id, row in enumerate(incidence(dense)):
                self.edges[label_id] = dict.fromkeys(row)
                self.appearances.append(len(row))
        else:
            index_counter = 0

            for node_index, term in enumerate(inputs):
                legs: list[tuple[int, int]] = []
                for label in term:
                    dim = size_dict[label]
                    if dim == 1:
                        continue
                    index = self.indmap.get(label)
                    if index is None:
                        index = self.indmap[label] = index_counter
                        self.edges[index] = {node_index: None}
                        self.appearances.append(1)
                        self.sizes.append(dim)
                        index_counter += 1
                    else:
                        self.appearances[index] += 1
                        self.edges[index][node_index] = None
                    legs.append((index, 1))
                legs.sort()
                self.nodes[node_index] = tuple(legs)

        for label in output:
            try:
                self.appearances[self.indmap[label]] += 1
            except KeyError:
                # Size-one output indices never enter the processor.
                continue

        self.ssa = len(self.nodes)
        self.ssa_path: list[tuple[int, ...]] = []
        self.track_flops = track_flops
        self.flops = 0
        self.flops_limit = flops_limit

    def copy(self) -> ContractionProcessor:
        """Return the same lightweight copy used before each random trial."""

        new = ContractionProcessor.__new__(ContractionProcessor)
        new.nodes = self.nodes.copy()
        new.edges = {index: connected.copy() for index, connected in self.edges.items()}
        new.indmap = self.indmap
        new.appearances = self.appearances
        new.sizes = self.sizes
        new.ssa = self.ssa
        new.ssa_path = self.ssa_path.copy()
        new.track_flops = self.track_flops
        new.flops = self.flops
        new.flops_limit = self.flops_limit
        return new

    def neighbors(self, node_index: int) -> Iterator[int]:
        """Yield each neighboring node incident to ``node_index``."""
        for index, _ in self.nodes[node_index]:
            for neighbor in self.edges[index]:
                if neighbor != node_index:
                    yield neighbor

    def neighbors_limit(
        self,
        node_index: int,
        max_neighbors: int,
    ) -> Iterator[int]:
        for index, _ in self.nodes[node_index]:
            connected = self.edges[index]
            if max_neighbors and len(connected) > max_neighbors:
                continue
            for neighbor in connected:
                if neighbor != node_index:
                    yield neighbor

    def print_current_terms(self) -> str:
        return ",".join(
            "".join(str(ix) for ix, c in term) for term in self.nodes.values()
        )

    def remove_ix(self, index: int) -> None:
        for node_index in self.edges.pop(index):
            self.nodes[node_index] = tuple(
                (other, count)
                for other, count in self.nodes[node_index]
                if other != index
            )

    def pop_node(self, node_index: int) -> Sequence[tuple[int, int]]:
        legs = self.nodes.pop(node_index)
        for index, _ in legs:
            try:
                connected = self.edges[index]
                connected.pop(node_index, None)
                if not connected:
                    del self.edges[index]
            except KeyError:
                pass
        return legs

    def add_node(
        self,
        legs: Sequence[tuple[int, int]],
    ) -> int:
        node_index = self.ssa
        self.ssa += 1
        self.nodes[node_index] = legs
        for index, _ in legs:
            self.edges.setdefault(index, {})[node_index] = None
        return node_index

    def check(self) -> None:
        """Check that nodes and edges are mutually consistent."""
        for node, legs in self.nodes.items():
            for index, _ in legs:
                assert node in self.edges[index]
        for index, index_nodes in self.edges.items():
            for node in index_nodes:
                assert index in {other for other, _ in self.nodes[node]}

    def contract_nodes(
        self,
        left: int,
        right: int,
        new_legs: Sequence[tuple[int, int]] | None = None,
    ) -> int:
        left_legs = self.pop_node(left)
        right_legs = self.pop_node(right)

        if self.track_flops:
            self.flops += compute_flops(left_legs, right_legs, self.sizes)

        if new_legs is None:
            new_legs = compute_contracted(left_legs, right_legs, self.appearances)
        parent = self.add_node(new_legs)
        self.ssa_path.append((left, right))
        return parent

    def simplify_batch(self) -> None:
        to_remove = [
            index
            for index, connected in self.edges.items()
            if len(connected) >= len(self.nodes)
        ]
        for index in to_remove:
            self.remove_ix(index)

    def simplify_single_terms(self) -> None:
        for node_index, legs in tuple(self.nodes.items()):
            if is_simplifiable(legs, self.appearances):
                new_legs = compute_simplified(
                    self.pop_node(node_index), self.appearances
                )
                self.add_node(new_legs)
                self.ssa_path.append((node_index,))

    def simplify_scalars(self) -> None:
        scalars: list[int] = []
        smallest: int | None = None
        smallest_ndim: int | None = None
        for node_index, legs in self.nodes.items():
            ndim = len(legs)
            if ndim == 0:
                scalars.append(node_index)
            elif smallest_ndim is None or ndim < smallest_ndim:
                smallest = node_index
                smallest_ndim = ndim

        if scalars:
            if smallest is not None:
                scalars.append(smallest)
            for position in range(len(scalars) - 1):
                parent = self.contract_nodes(scalars[position], scalars[position + 1])
                scalars[position + 1] = parent

    def simplify_hadamard(self) -> None:
        groups: dict[frozenset[int], list[int]] = {}
        hadamards: set[frozenset[int]] = set()
        for node_index, legs in self.nodes.items():
            key = frozenset(index for index, _ in legs)
            if key in groups:
                groups[key].append(node_index)
                hadamards.add(key)
            else:
                groups[key] = [node_index]

        for key in hadamards:
            group = groups[key]
            while len(group) > 1:
                left = group.pop()
                right = group.pop()
                group.append(self.contract_nodes(left, right))

    def simplify(self) -> None:
        self.simplify_batch()
        should_run = True
        while should_run:
            self.simplify_single_terms()
            self.simplify_scalars()
            ssa_before = self.ssa
            self.simplify_hadamard()
            should_run = ssa_before != self.ssa

    def subgraphs(self) -> Any:
        remaining = set(self.nodes)
        groups = []
        while remaining:
            node_index = remaining.pop()
            queue = [node_index]
            group = {node_index}
            while queue:
                node_index = queue.pop()
                for neighbor in self.neighbors(node_index):
                    if neighbor not in group:
                        group.add(neighbor)
                        queue.append(neighbor)

            remaining -= group
            groups.append(sorted(group))

        groups.sort()
        return groups

    def optimize_greedy(
        self,
        costmod: float = 1.0,
        temperature: float = 0.0,
        max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
        seed: int | random.Random | None = None,
    ) -> bool:
        if temperature == 0.0:

            def local_score(size_a: int, size_b: int, size_ab: int) -> float:
                return size_ab / costmod - (size_a + size_b) * costmod

        else:
            gumbel = GumbelBatchedGenerator(seed)

            def local_score(size_a: int, size_b: int, size_ab: int) -> float:
                score = size_ab / costmod - (size_a + size_b) * costmod
                if score > 0:
                    return math.log(score) - temperature * gumbel()
                if score < 0:
                    return -math.log(-score) - temperature * gumbel()
                return -temperature * gumbel()

        node_sizes = {
            node_index: compute_size(legs, self.sizes)
            for node_index, legs in self.nodes.items()
        }
        queue: list[tuple[float, int]] = []
        contractions: dict[
            int,
            tuple[int, int, int, Sequence[tuple[int, int]]],
        ] = {}
        counter = 0

        for connected in self.edges.values():
            if max_neighbors and len(connected) > max_neighbors:
                continue
            for left, right in itertools.combinations(connected, 2):
                left_size = node_sizes[left]
                right_size = node_sizes[right]
                parent_legs = compute_contracted(
                    self.nodes[left],
                    self.nodes[right],
                    self.appearances,
                )
                parent_size = compute_size(parent_legs, self.sizes)
                score = local_score(left_size, right_size, parent_size)
                heapq.heappush(queue, (score, counter))
                contractions[counter] = (
                    left,
                    right,
                    parent_size,
                    parent_legs,
                )
                counter += 1

        while queue:
            _, contraction_id = heapq.heappop(queue)
            left, right, parent_size, queued_legs = contractions.pop(contraction_id)
            if left not in self.nodes or right not in self.nodes:
                continue

            parent = self.contract_nodes(left, right, new_legs=queued_legs)
            if self.track_flops and self.flops >= self.flops_limit:
                return False

            node_sizes[parent] = parent_size
            for neighbor in self.neighbors_limit(parent, max_neighbors):
                neighbor_size = node_sizes[neighbor]
                merged_legs = compute_contracted(
                    queued_legs,
                    self.nodes[neighbor],
                    self.appearances,
                )
                merged_size = compute_size(merged_legs, self.sizes)
                score = local_score(parent_size, neighbor_size, merged_size)
                heapq.heappush(queue, (score, counter))
                contractions[counter] = (
                    parent,
                    neighbor,
                    merged_size,
                    merged_legs,
                )
                counter += 1

            if len(queue) >= 2**14:
                new_queue = []
                for score, queued_id in queue:
                    q_left, q_right, _, _ = contractions[queued_id]
                    if q_left in self.nodes and q_right in self.nodes:
                        new_queue.append((score, queued_id))
                    else:
                        contractions.pop(queued_id, None)
                heapq.heapify(new_queue)
                queue = new_queue

        return True

    def optimize_optimal_connected(
        self,
        where: Any,
        minimize: Any = "flops",
        cost_cap: Any = 2,
        search_outer: Any = False,
    ) -> Any:
        compute_con_cost = parse_minimize_for_optimal(minimize)

        nterms = len(where)
        contractions: list[dict[int, Any]] = [{} for _ in range(nterms + 1)]
        termmap = {}

        for i, node in enumerate(where):
            ilegs = self.nodes[node]
            isubgraph = 1 << i
            termmap[isubgraph] = node
            iscore = 0
            ipath = ()
            contractions[1][isubgraph] = (ilegs, iscore, ipath)

        while not contractions[nterms]:
            for m in range(2, nterms + 1):
                contractions_m = contractions[m]
                for k in range(1, m // 2 + 1):
                    pairs: Any
                    if k != m - k:
                        pairs = itertools.product(
                            contractions[k].items(),
                            contractions[m - k].items(),
                        )
                    else:
                        pairs = itertools.combinations(contractions[k].items(), 2)

                    for (subgraph_i, (ilegs, iscore, ipath)), (
                        subgraph_j,
                        (jlegs, jscore, jpath),
                    ) in pairs:
                        if subgraph_i & subgraph_j:
                            continue

                        ip = 0
                        jp = 0
                        ni = len(ilegs)
                        nj = len(jlegs)
                        new_legs = []
                        skip_because_outer = not search_outer
                        while (ip < ni) and (jp < nj):
                            iix, ic = ilegs[ip]
                            jix, jc = jlegs[jp]
                            if iix < jix:
                                new_legs.append((iix, ic))
                                ip += 1
                            elif iix > jix:
                                new_legs.append((jix, jc))
                                jp += 1
                            else:
                                new_legs.append((iix, ic + jc))
                                ip += 1
                                jp += 1
                                skip_because_outer = False

                        if skip_because_outer:
                            continue

                        new_legs.extend(ilegs[ip:])
                        new_legs.extend(jlegs[jp:])

                        new_score = compute_con_cost(
                            new_legs,
                            self.appearances,
                            self.sizes,
                            iscore,
                            jscore,
                        )

                        if new_score > cost_cap:
                            continue

                        new_subgraph = subgraph_i | subgraph_j
                        current = contractions_m.get(new_subgraph, None)
                        if (current is None) or (new_score < current[1]):
                            new_path = (
                                *ipath,
                                *jpath,
                                (subgraph_i, subgraph_j),
                            )
                            contractions_m[new_subgraph] = (
                                new_legs,
                                new_score,
                                new_path,
                            )

            cost_cap *= 2

        ((_, _, bitpath),) = contractions[nterms].values()
        for subgraph_i, subgraph_j in bitpath:
            i = termmap[subgraph_i]
            j = termmap[subgraph_j]
            k = self.contract_nodes(i, j)
            termmap[subgraph_i | subgraph_j] = k

    def optimize_optimal(
        self,
        minimize: str = "flops",
        cost_cap: float = 2,
        search_outer: bool = False,
    ) -> None:
        for where in self.subgraphs():
            self.optimize_optimal_connected(
                where,
                minimize=minimize,
                cost_cap=cost_cap,
                search_outer=search_outer,
            )

    def optimize_remaining_by_size(self) -> None:
        if len(self.nodes) == 1:
            return
        if len(self.nodes) == 2:
            left, right = self.nodes
            self.contract_nodes(left, right)
            return

        node_sizes = [
            (compute_size(legs, self.sizes), node_index)
            for node_index, legs in self.nodes.items()
        ]
        heapq.heapify(node_sizes)
        while len(node_sizes) > 1:
            _, left = heapq.heappop(node_sizes)
            _, right = heapq.heappop(node_sizes)
            parent = self.contract_nodes(left, right)
            parent_size = compute_size(self.nodes[parent], self.sizes)
            heapq.heappush(node_sizes, (parent_size, parent))


def linear_to_ssa(
    path: Sequence[Sequence[int]],
    n_inputs: int | None = None,
    *,
    N: int | None = None,  # noqa: N803
) -> list[tuple[int, ...]]:
    """Convert recycled linear indices to single-assignment indices."""

    n_inputs = _path_input_count(n_inputs, N)
    if n_inputs is None:
        n_inputs = sum(map(len, path)) - len(path) + 1
    active = list(range(n_inputs))
    ssa = n_inputs
    result: list[tuple[int, ...]] = []
    for contraction in path:
        step = tuple(active.pop(index) for index in sorted(contraction, reverse=True))
        result.append(step)
        active.append(ssa)
        ssa += 1
    return result


def ssa_to_linear(
    ssa_path: Sequence[Sequence[int]],
    n_inputs: int | None = None,
    *,
    N: int | None = None,  # noqa: N803
) -> list[list[int]]:
    """Convert single-assignment indices to recycled linear indices."""

    n_inputs = _path_input_count(n_inputs, N)
    if n_inputs is None:
        n_inputs = sum(map(len, ssa_path)) - len(ssa_path) + 1
    active = list(range(n_inputs))
    path: list[list[int]] = []
    ssa = n_inputs
    for contraction in ssa_path:
        step = [bisect.bisect_left(active, index) for index in contraction]
        step.sort()
        for position in reversed(step):
            active.pop(position)
        active.append(ssa)
        path.append(step)
        ssa += 1
    return path


def edge_path_to_ssa(
    edge_path: Sequence[Hashable],
    inputs: Sequence[Sequence[Hashable]],
) -> tuple[tuple[int, ...], ...]:
    """Convert an edge elimination ordering to an SSA contraction path."""
    n_inputs = len(inputs)
    ind_to_ssas: dict[Hashable, set[int]] = {}
    ssa_to_inds = {}
    for i, term in enumerate(inputs):
        for ix in term:
            ind_to_ssas.setdefault(ix, set()).add(i)
        ssa_to_inds[i] = set(term)

    ssa_path = []
    ssa = n_inputs
    for ix in edge_path:
        scon = ind_to_ssas.pop(ix)
        if len(scon) < 2:
            continue

        new_term = set()
        for s in scon:
            for jx in ssa_to_inds.pop(s):
                jx_ssas = ind_to_ssas.get(jx, None)
                if jx_ssas is not None:
                    jx_ssas.remove(s)
                    jx_ssas.add(ssa)
                    new_term.add(jx)

        ssa_to_inds[ssa] = new_term
        ssa_path.append(tuple(sorted(scon)))
        ssa += 1

    return tuple(ssa_path)


def edge_path_to_linear(
    edge_path: Sequence[Hashable],
    inputs: Sequence[Sequence[Hashable]],
) -> list[list[int]]:
    """Convert an edge elimination ordering to a recycled linear path."""
    ssa_path = edge_path_to_ssa(edge_path, inputs)
    return ssa_to_linear(ssa_path, len(inputs))


def is_ssa_path(path: Any, nterms: Any) -> Any:
    """Check if an explicit path appears to use static single assignment."""
    seen = set()
    for con in reversed(path):
        for i in con:
            if (nterms is not None) and (i >= nterms):
                return True
            seen.add(i)
            if i in seen:
                return False


def optimize_greedy(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, float],
    costmod: float = 1.0,
    temperature: float = 0.0,
    max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
    simplify: bool = True,
    use_ssa: bool = False,
    *,
    _use_rust: bool = True,
    _accelerated: bool = False,
    seed: int | random.Random | None = None,
) -> list[tuple[int, ...]] | list[list[int]]:
    """Find a greedy path with cotengra-compatible tie breaking."""

    processor = ContractionProcessor(
        inputs, output, size_dict, _accelerated=_accelerated
    )
    if simplify:
        processor.simplify()
    suffix = None
    if _use_rust and simplify and costmod == 1.0 and temperature == 0.0:
        from . import _accelerate

        suffix = _accelerate.greedy_path(processor, max_neighbors)
    if suffix is None:
        processor.optimize_greedy(
            costmod=costmod,
            temperature=temperature,
            max_neighbors=max_neighbors,
            seed=seed,
        )
        processor.optimize_remaining_by_size()
    else:
        processor.ssa_path.extend(suffix)
    if use_ssa:
        return processor.ssa_path
    return ssa_to_linear(processor.ssa_path, len(inputs))


def optimize_optimal(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    minimize: str = "flops",
    cost_cap: float = 2,
    search_outer: bool = False,
    simplify: bool = True,
    use_ssa: bool = False,
    *,
    _accelerated: bool = False,
) -> Any:
    """Find an optimal path with cotengra-compatible dynamic programming."""
    processor = ContractionProcessor(
        inputs, output, size_dict, _accelerated=_accelerated
    )
    if simplify:
        processor.simplify()
    processor.optimize_optimal(
        minimize=minimize,
        cost_cap=cost_cap,
        search_outer=search_outer,
    )
    processor.optimize_remaining_by_size()
    if use_ssa:
        return processor.ssa_path
    return ssa_to_linear(processor.ssa_path, len(inputs))


@functools.lru_cache()
def get_optimize_greedy(accel: Any = "auto") -> Any:
    """Resolve native greedy search, respecting explicit Python-only requests."""
    if accel == "auto":
        return optimize_greedy

    if accel is True:
        return functools.partial(optimize_greedy, _accelerated=True)

    if accel is False:
        return functools.partial(optimize_greedy, _use_rust=False)

    raise ValueError(f"Unrecognized value for `accel`: {accel}.")


class GreedyOptimizer(PathOptimizer):
    """Class interface to the greedy optimizer with default options."""

    __slots__ = (
        "costmod",
        "temperature",
        "max_neighbors",
        "simplify",
        "_optimize_fn",
    )

    def __init__(
        self,
        costmod: float = 1.0,
        temperature: float = 0.0,
        max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
        simplify: bool = True,
        accel: bool | str = "auto",
    ) -> None:
        self.costmod = costmod
        self.temperature = temperature
        self.max_neighbors = max_neighbors
        self.simplify = simplify
        self._optimize_fn = get_optimize_greedy(accel)

    def maybe_update_defaults(self, **kwargs: Any) -> Any:
        opts = {
            "costmod": self.costmod,
            "temperature": self.temperature,
            "simplify": self.simplify,
            "max_neighbors": self.max_neighbors,
        }
        opts.update(kwargs)
        return opts

    def ssa_path(self, inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
        return self._optimize_fn(
            inputs,
            output,
            size_dict,
            use_ssa=True,
            **self.maybe_update_defaults(**kwargs),
        )

    def search(self, inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
        from .tree import ContractionTree

        ssa_path = self.ssa_path(inputs, output, size_dict, **kwargs)
        return ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            ssa_path=ssa_path,
        )

    def __call__(
        self,
        inputs: Any,
        output: Any,
        size_dict: Any,
        memory_limit: Any = None,
        **kwargs: Any,
    ) -> Any:
        return self._optimize_fn(
            inputs,
            output,
            size_dict,
            use_ssa=False,
            **self.maybe_update_defaults(**kwargs),
        )


@functools.lru_cache()
def get_optimize_optimal(accel: Any = "auto") -> Any:
    """Resolve an optimal optimizer with pure-Python-only native semantics."""
    if accel == "auto":
        accel = False

    if accel is True:
        return functools.partial(optimize_optimal, _accelerated=True)

    if accel is False:
        return optimize_optimal

    raise ValueError(f"Unrecognized value for `accel`: {accel}.")


class OptimalOptimizer(PathOptimizer):
    """Class interface to the optimal optimizer with default options."""

    __slots__ = (
        "minimize",
        "cost_cap",
        "search_outer",
        "simplify",
        "_optimize_fn",
    )

    def __init__(
        self,
        minimize: str = "flops",
        cost_cap: float = 2,
        search_outer: bool = False,
        simplify: bool = True,
        accel: bool | str = "auto",
    ) -> None:
        self.minimize = minimize
        self.cost_cap = cost_cap
        self.search_outer = search_outer
        self.simplify = simplify
        self._optimize_fn = get_optimize_optimal(accel)

    def maybe_update_defaults(self, **kwargs: Any) -> Any:
        opts = {
            "minimize": self.minimize,
            "cost_cap": self.cost_cap,
            "search_outer": self.search_outer,
            "simplify": self.simplify,
        }
        opts.update(kwargs)
        return opts

    def ssa_path(self, inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
        return self._optimize_fn(
            inputs,
            output,
            size_dict,
            use_ssa=True,
            **self.maybe_update_defaults(**kwargs),
        )

    def search(self, inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
        from .tree import ContractionTree

        ssa_path = self.ssa_path(inputs, output, size_dict, **kwargs)
        return ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            ssa_path=ssa_path,
        )

    def __call__(
        self,
        inputs: Any,
        output: Any,
        size_dict: Any,
        memory_limit: Any = None,
        **kwargs: Any,
    ) -> Any:
        return self._optimize_fn(
            inputs,
            output,
            size_dict,
            use_ssa=False,
            **self.maybe_update_defaults(**kwargs),
        )


@functools.lru_cache(maxsize=1)
def reference_version() -> str:
    """Version whose pure-Python greedy behavior this module mirrors."""

    return "0.8.3"


def greedy_ssa_path(
    problem: ContractionProblem,
    *,
    costmod: float = 1.0,
    temperature: float = 0.0,
    max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
    simplify: bool = True,
    seed: int | random.Random | None = None,
) -> tuple[tuple[int, ...], ...]:
    result = optimize_greedy(
        problem.inputs,
        problem.output,
        problem.size_dict,
        costmod=costmod,
        temperature=temperature,
        max_neighbors=max_neighbors,
        simplify=simplify,
        use_ssa=True,
        seed=seed,
    )
    return tuple(tuple(step) for step in result)
