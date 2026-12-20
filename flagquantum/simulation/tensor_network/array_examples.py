"""Generate normalized NumPy operands for testing and benchmarking.

Derived from ``cotengra/utils.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import collections
import itertools
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from .planning.utils import (
    eq_to_inputs_output,
    get_rng,
    get_symbol,
    inputs_output_to_eq,
)


def make_rand_size_dict_from_inputs(
    inputs: Any, d_min: int = 2, d_max: int = 3, seed: Any = None
) -> Any:
    """Get a random size dictionary for a given set of inputs.

    Parameters
    ----------
    inputs : list[list[str]]
        The input terms.
    d_min : int, optional
        The minimum dimension, by default 2.
    d_max : int, optional
        The maximum dimension, by default 3.
    seed : int, optional
        The random seed, by default None.

    Returns
    -------
    size_dict : dict[str, int]
        The index size dictionary.
    """
    rng = get_rng(seed)

    size_dict = {}
    for term in inputs:
        for ix in term:
            if ix not in size_dict:
                size_dict[ix] = rng.randint(d_min, d_max)
    return size_dict


def make_shapes_from_inputs(inputs: Any, size_dict: Any) -> Any:
    """Make example shapes to match inputs and index sizes.

    Parameters
    ----------
    inputs : list[list[str]]
        The input terms.
    size_dict : dict[str, int]
        The index size dictionary.

    Returns
    -------
    shapes : list[tuple[int]]
        The example shapes.
    """
    return [tuple(size_dict[ix] for ix in term) for term in inputs]


def make_arrays_from_inputs(
    inputs: Any, size_dict: Any, seed: Any = None, dtype: str = "float64"
) -> Any:
    """Make example arrays to match inputs and index sizes.

    Parameters
    ----------
    inputs : list[list[str]]
        The input terms.
    size_dict : dict[str, int]
        The index size dictionary.
    seed : int, optional
        The random seed, by default None.
    dtype : {'float32', 'float64', 'complex64', 'complex128'}, optional
        The dtype of the arrays, by default 'float64'.

    Returns
    -------
    arrays : list[numpy.ndarray]
        The example arrays.
    """
    import numpy as np

    shapes = make_shapes_from_inputs(inputs, size_dict)
    rng = np.random.default_rng(seed)

    arrays = []
    for shape in shapes:
        array = rng.normal(size=shape)

        if dtype == "float32":
            array = array.astype(np.float32)
        elif dtype == "complex64":
            array = (array + 1j * rng.normal(size=shape)).astype(np.complex64)
        elif dtype == "complex128":
            array = array + 1j * rng.normal(size=shape)
        elif dtype != "float64":
            raise ValueError(f"unsupported dtype {dtype}")

        array /= np.linalg.norm(array)

        arrays.append(array)

    return arrays


def make_arrays_from_eq(
    eq: str,
    d_min: int = 2,
    d_max: int = 3,
    seed: Any = None,
    size_dict: Any = None,
    dtype: str = "float64",
) -> Any:
    """Create a set of example arrays to match an einsum equation directly.

    Parameters
    ----------
    eq : str
        The einsum equation.
    d_min : int, optional
        The minimum dimension, by default 2.
    d_max : int, optional
        The maximum dimension, by default 3.
    seed : int, optional
        The random seed, by default None.
    size_dict : dict[str, int], optional
        The index size dictionary. If supplied this is used instead of
        generating a random one.
    dtype : {'float32', 'float64', 'complex64', 'complex128'}, optional
        The dtype of the arrays, by default 'float64'.

    Returns
    -------
    arrays : list[numpy.ndarray]
        The example arrays.
    """
    inputs, _ = eq_to_inputs_output(eq)
    if size_dict is None:
        size_dict = make_rand_size_dict_from_inputs(
            inputs, d_min=d_min, d_max=d_max, seed=seed
        )
    return make_arrays_from_inputs(inputs, size_dict, seed=seed, dtype=dtype)


class Contraction(NamedTuple):
    """An equation paired with its operand shapes and index dimensions."""

    inputs: list[list[str]]
    output: list[str]
    shapes: Sequence[tuple[int, ...]]
    size_dict: dict[str, int]

    @property
    def eq(self) -> str:
        return inputs_output_to_eq(self.inputs, self.output)

    def make_arrays(self, seed: Any = None, dtype: str = "float64") -> Any:
        return make_arrays_from_inputs(
            self.inputs, self.size_dict, seed=seed, dtype=dtype
        )

    def get_hypergraph(self) -> Any:
        from .planning.hypergraph import HyperGraph

        factory: Callable[..., Any] = HyperGraph
        return factory(self.inputs, self.output, self.size_dict)

    def plot(self, **kwargs: Any) -> Any:
        """Draw this contraction as a hypergraph."""
        return self.get_hypergraph().plot(**kwargs)

    def draw(self, **kwargs: Any) -> Any:
        return self.plot(**kwargs)


def rand_equation(
    n: int,
    reg: int,
    n_out: int = 0,
    n_hyper_in: int = 0,
    n_hyper_out: int = 0,
    d_min: int = 2,
    d_max: Any = 3,
    seed: Any = None,
) -> Contraction:
    """A more advanced version of ``opt_einsum.testing.rand_equation`` that
    can also generate both inner and outer hyper-edges. Mostly useful for
    generating test instances covering all edge cases.

    Parameters
    ----------
    n : int
        The number of tensors.
    reg : int
        The average number of indices per tensor if no hyper-edges, i.e.
        total number of inds ``= n * reg // 2``.
    n_out : int, optional
        The number of output indices.
    n_hyper_in : int, optional
        The number of inner hyper-indices.
    n_hyper_out : int, optional
        The number of outer hyper-indices.
    d_min : int, optional
        The minimum dimension size.
    d_max : int, optional
        The maximum dimension size.
    seed : None or int, optional
        Seed for ``np.random`` for repeatibility.

    Returns
    -------
    inputs : list[list[str]]
    output : list[str]
    shapes : list[tuple[int]]
    size_dict : dict[str, int]
    """
    rng = get_rng(seed)

    num_inds = max((n * reg) // 2, n_hyper_out + n_hyper_in + n_out)
    size_dict = {get_symbol(i): rng.randint(d_min, d_max) for i in range(num_inds)}

    inds = iter(size_dict)
    positions = list(range(n))
    inputs: list[list[str]] = [[] for _ in range(n)]
    output: list[str] = []

    for _ in range(n_hyper_out):
        ind = next(inds)
        output.append(ind)
        s = rng.randint(3, n)
        where = rng.sample(positions, s)
        for i in where:
            inputs[i].append(ind)

    for _ in range(n_hyper_in):
        ind = next(inds)
        s = rng.randint(3, n)
        where = rng.sample(positions, s)
        for i in where:
            inputs[i].append(ind)

    for _ in range(n_out):
        ind = next(inds)
        output.append(ind)
        where = rng.sample(positions, 1)
        for i in where:
            inputs[i].append(ind)

    for ind in inds:
        where = rng.sample(positions, 2)
        for i in where:
            inputs[i].append(ind)

    shapes = [tuple(size_dict[ix] for ix in term) for term in inputs]

    rng.shuffle(output)

    return Contraction(inputs, output, shapes, size_dict)


def tree_equation(
    n: int,
    d_min: int = 2,
    d_max: Any = 3,
    n_outer: int = 0,
    seed: Any = None,
) -> Contraction:
    """Create a random contraction equation that corresponds to a tree.

    Parameters
    ----------
    n : int
        The number of tensors.
    d_min : int, optional
        The minimum size of an index.
    d_max : int, optional
        The maximum size of an index.
    n_outer : int, optional
        The number of outer indices.
    """
    rng = get_rng(seed)

    inputs: list[list[str]] = [[]]
    size_dict: dict[str, int] = {}
    for i in range(1, n):
        ix = get_symbol(i - 1)
        size_dict[ix] = rng.randint(d_min, d_max)
        ci = rng.randint(0, len(inputs) - 1)
        inputs[ci].append(ix)
        inputs.append([ix])

    output = rng.sample(list(size_dict), n_outer)
    shapes = [tuple(size_dict[ix] for ix in term) for term in inputs]

    return Contraction(inputs, output, shapes, size_dict)


def networkx_graph_to_equation(
    G: Any,  # noqa: N803 - preserve upstream keyword
    d_min: int = 2,
    d_max: Any = 3,
    seed: Any = None,
) -> Contraction:
    """Turn a networkx graph into a `cotengra` style contraction, randomly
    sampling index sizes for each edge.

    Parameters
    ----------
    G : nx.Graph
        The graph to convert.
    d_min : int, optional
        The minimum size of an index.
    d_max : int, optional
        The maximum size of an index.
    seed : None, int or np.random.Generator, optional
        Seed for repeatibility.

    Returns
    -------
    inputs : list[list[str]]
    output : list[str]
    shapes : list[tuple[int]]
    size_dict : dict[str, int]
    """
    graph = G
    positions = {node: i for i, node in enumerate(graph.nodes)}
    if set(positions) == set(range(len(positions))):
        positions = {node: node for node in positions}
    inputs: list[list[str]] = [[] for _ in range(len(graph.nodes))]
    for i, (na, nb) in enumerate(graph.edges):
        ix = get_symbol(i)
        inputs[positions[na]].append(ix)
        inputs[positions[nb]].append(ix)

    rng = get_rng(seed)
    size_dict = {
        get_symbol(i): rng.randint(d_min, d_max) for i in range(len(graph.edges))
    }

    output: list[str] = []
    shapes = [tuple(size_dict[ix] for ix in term) for term in inputs]

    return Contraction(inputs, output, shapes, size_dict)


def randreg_equation(
    n: int,
    reg: int,
    d_min: int = 2,
    d_max: Any = 3,
    seed: Any = None,
) -> Contraction:
    """Create a random contraction equation that corresponds to a random
    regular graph.

    Parameters
    ----------
    n : int
        The number of terms.
    reg : int
        The degree of the graph.
    d_min : int, optional
        The minimum size of an index.
    d_max : int, optional
        The maximum size of an index.
    seed : None or int, optional
        Seed for ``networkx`` and ``np.random.default_rng`` for repeatibility.

    Returns
    -------
    inputs : list[list[str]]
    output : list[str]
    shapes : list[tuple[int]]
    size_dict : dict[str, int]
    """
    import networkx as nx

    graph = nx.random_regular_graph(reg, n, seed=seed)
    return networkx_graph_to_equation(graph, d_min=d_min, d_max=d_max, seed=seed)


def perverse_equation(
    n: int,
    num_indices: int = 3,
    min_rank: int = 0,
    max_rank: int = 6,
    d_min: int = 2,
    d_max: Any = 3,
    n_outer: int = 2,
    seed: Any = None,
) -> Contraction:
    """Create a weird but valid einsum equation with lots of hyper-edges,
    repeated indices, scalars and repeated terms.

    Parameters
    ----------
    n : int
        The number of tensors.
    num_indices : int, optional
        The number of indices to use.
    min_rank : int, optional
        The minimum rank of a tensor.
    max_rank : int, optional
        The maximum rank of a tensor.
    d_min : int, optional
        The minimum size of an index.
    d_max : int, optional
        The maximum size of an index.
    n_outer : int, optional
        The number of outer indices.
    seed : None or int, optional
        Seed for ``random.Random`` for repeatibility.
    """
    rng = get_rng(seed)
    indices = [get_symbol(i) for i in range(num_indices)]

    size_dict = {ix: rng.randint(d_min, d_max) for ix in indices}

    inputs = []
    shapes = []
    for _ in range(n):
        rank = rng.randint(min_rank, max_rank)
        term = [rng.choice(indices) for _ in range(rank)]
        inputs.append(term)
        shapes.append(tuple(size_dict[ix] for ix in term))

    # can't have more outputs than indices
    n_outer = min(n_outer, num_indices)
    output = rng.sample(indices, n_outer)

    return Contraction(inputs, output, shapes, size_dict)


def rand_tree(
    n: int,
    reg: int,
    n_out: int = 0,
    n_hyper_in: int = 0,
    n_hyper_out: int = 0,
    d_min: int = 2,
    d_max: Any = 3,
    seed: Any = None,
    optimize: Any = "greedy",
) -> Any:
    """Get a random contraction tree (note, not a tree like equation)."""
    from .planning.interface import array_contract_tree

    con = rand_equation(
        n,
        reg,
        n_out=n_out,
        n_hyper_in=n_hyper_in,
        n_hyper_out=n_hyper_out,
        d_min=d_min,
        d_max=d_max,
        seed=seed,
    )

    tree = array_contract_tree(con.inputs, con.output, con.size_dict, optimize=optimize)
    return tree


def lattice_equation(
    dims: Any, cyclic: Any = False, d_min: int = 2, d_max: Any = None, seed: Any = None
) -> Contraction:
    """Create a random contraction equation that corresponds to a lattice.

    Parameters
    ----------
    dims : sequence of int
        The size of each dimension, with the dimensionality being the length
        of the sequence.
    cyclic : bool or sequence of bool, optional
        Whether each dimension is cyclic or not. If a sequence, must be the
        same length as ``dims``.
    d_min : int, optional
        The minimum size of an index.
    d_max : int, optional
        The maximum size of an index. If ``None``, defaults to ``d_min``, i.e.
        all indices are the same size.
    seed : None or int, optional
        Seed for ``random.Random`` for repeatibility.
    """
    if d_max is None:
        d_max = d_min

    ndim = len(dims)
    try:
        cyclics = tuple(cyclic)
    except TypeError:
        cyclics = (cyclic,) * ndim

    if len(cyclics) != ndim:
        raise ValueError("One cyclic flag required per dimension")
    symbol_map: dict[Any, str] = collections.defaultdict(
        map(get_symbol, itertools.count()).__next__
    )

    inputs = []
    for coo_a in itertools.product(*(range(n) for n in dims)):
        term = []
        for s in range(ndim):
            for step in (-1, +1):
                coo_b: Any = list(coo_a)
                coo_b[s] += step
                if cyclics[s]:
                    # wrap-around
                    coo_b[s] %= dims[s]
                elif coo_b[s] < 0 or coo_b[s] >= dims[s]:
                    continue
                coo_b = tuple(coo_b)

                edge = (coo_a, coo_b) if (coo_a < coo_b) else (coo_b, coo_a)
                ix = symbol_map[edge]

                term.append(ix)
        inputs.append(term)

    output: list[str] = []

    rng = get_rng(seed)
    size_dict = {
        # avoid overflow issues by converting back to python int
        ix: int(rng.randint(d_min, d_max))
        for ix in symbol_map.values()
    }

    shapes = tuple(tuple(size_dict[ix] for ix in term) for term in inputs)

    return Contraction(inputs, output, shapes, size_dict)


def save_to_json(inputs: Any, output: Any, size_dict: Any, filename: Any) -> None:
    """Save a contraction to a json file.

    Parameters
    ----------
    inputs : list[list[str]]
        The input terms.
    output : list[str]
        The output term.
    size_dict : dict[str, int]
        The index size dictionary.
    filename : str
        The filename to save to.
    """
    import json

    data = {
        "inputs": tuple(map(tuple, inputs)),
        "output": tuple(output),
        "size_dict": size_dict,
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_from_json(filename: Any) -> Any:
    """Load a contraction from a json file.

    Parameters
    ----------
    filename : str
        The filename to load from.

    Returns
    -------
    inputs : list[list[str]]
        The input terms.
    output : list[str]
        The output term.
    size_dict : dict[str, int]
        The index size dictionary.
    """
    import json

    with open(filename, "r", encoding="utf-8") as f:
        data = json.load(f)

    return (data["inputs"], data["output"], data["size_dict"])
