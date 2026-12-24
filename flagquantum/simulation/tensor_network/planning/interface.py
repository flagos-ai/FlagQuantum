"""Canonical array and einsum contraction planning.

Derived from ``cotengra/interface.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, cast

from .compressed_tree import ContractionTreeCompressed
from .reconfigure import (
    _COMPRESSED_PRESETS,
    _PRESETS_TREE,
    find_path,
    preset_revision,
    preset_to_optimizer,
)
from .tree import ContractionTree
from .utils import (
    canonicalize_inputs,
    find_output_from_inputs,
    is_edge_path,
    parse_einsum_input,
    shapes_inputs_to_size_dict,
)


def can_hash_optimize(cls: type[Any]) -> bool:
    return issubclass(cls, (str, tuple, list))


def identity(x: Any) -> Any:
    return x


def list_hash_prepare(optimize: Any) -> tuple[Any, ...]:
    return tuple(tuple(step) if isinstance(step, list) else step for step in optimize)


def hash_prepare_optimize(optimize: Any) -> Any:
    if isinstance(optimize, (list, tuple)):
        return list_hash_prepare(optimize)
    return identity(optimize)


def hash_contraction(
    inputs: Any, output: Any, size_dict: Any, optimize: Any, **kwargs: Any
) -> tuple[int, int]:
    """Return the transient interface key, separate from persistent plan hashes."""
    key = (
        inputs,
        output,
        tuple(size_dict.items()),
        hash_prepare_optimize(optimize),
        frozenset(kwargs.items()),
    )
    return hash(key), len(inputs)


@lru_cache(16384)
def _cached_path(
    inputs: Any, output: Any, sizes: Any, optimize: Any, revision: int
) -> Any:
    return find_path(inputs, output, dict(sizes), optimize)


def find_tree(
    inputs: Any, output: Any, size_dict: Any, optimize: Any = "auto", **kwargs: Any
) -> ContractionTree:
    """Keep optimizer-provided trees including slicing and compressed state."""
    cls = ContractionTree
    if isinstance(optimize, str):
        if optimize in _PRESETS_TREE:
            tree: ContractionTree = _PRESETS_TREE[optimize](
                inputs, output, size_dict, **kwargs
            )
            return tree
        if optimize in _COMPRESSED_PRESETS:
            cls = ContractionTreeCompressed
        optimize = preset_to_optimizer(optimize)
    if isinstance(optimize, ContractionTree):
        return optimize
    if isinstance(optimize, (list, tuple)):
        if is_edge_path(optimize):
            return cls.from_path(
                inputs, output, size_dict, edge_path=optimize, **kwargs
            )
        return cls.from_path(inputs, output, size_dict, path=optimize, **kwargs)
    if hasattr(optimize, "search"):
        return cast(
            ContractionTree, optimize.search(inputs, output, size_dict, **kwargs)
        )
    return cls.from_path(
        inputs, output, size_dict, path=optimize(inputs, output, size_dict, **kwargs)
    )


def normalize_input(
    inputs: Any,
    output: Any = None,
    size_dict: Any = None,
    shapes: Any = None,
    optimize: Any = None,
    canonicalize: bool = True,
) -> Any:
    """Parse a contraction definition, optionally canonicalizing the indices
    (mapping them into symbols beginning with ``'a', 'b', 'c', ...``),
    computing the output if not specified, and computing the ``size_dict`` from

    """
    if canonicalize:
        inputs, output, size_dict, optimize = canonicalize_inputs(
            inputs,
            output,
            shapes=shapes,
            size_dict=size_dict,
            optimize=optimize,
        )
    elif output is None:
        # didn't canonicalize or specify output
        output = find_output_from_inputs(inputs)

    if size_dict is None:
        if shapes is None:
            raise ValueError("Either `size_dict` or `shapes` must be given.")
        else:
            # didn't canonicalize and only shapes given
            size_dict = shapes_inputs_to_size_dict(shapes, inputs)

    return inputs, output, size_dict, optimize


def array_contract_path(
    inputs: Any,
    output: Any = None,
    size_dict: Any = None,
    shapes: Any = None,
    optimize: Any = "auto",
    canonicalize: bool = True,
    cache: bool = True,
) -> Any:
    """Find only the contraction path for the specific contraction, with fast
    dispatch of ``optimize``, which can be a preset, path, tree, cotengra
    optimizer or opt_einsum optimizer. The raw path is a more compact
    representation of the core tree structure but contains less information on
    its own, for example sliced indices are not included.

    Parameters
    ----------
    inputs : Sequence[Sequence[Hashable]]
        The inputs terms.
    output : Sequence[Hashable], optional
        The output term.
    size_dict : dict[Hashable, int], optional
        The size of each index, if given, ``shapes`` is ignored.
    shapes : Sequence[tuple[int]], optional
        The shape of each input array. Needed if ``size_dict`` not supplied.
    optimize : str, path_like, PathOptimizer, or ContractionTree
        The optimization strategy to use. This can be:

        - A string preset, e.g. ``'auto'``, ``'greedy'``, ``'optimal'``.
        - A ``PathOptimizer`` instance.
        - An explicit path, e.g. ``[(0, 1), (2, 3), ...]``.
        - An explicit ``ContractionTree`` instance.

    canonicalize : bool, optional
        If ``True``, canonicalize the inputs and output so that the indices
        are relabelled ``'a', 'b', 'c', ...``, etc. in the order they appear.
    cache : bool, optional
        If ``True``, cache the path for the contraction, so that if the same
        pathfinding is performed multiple times the overhead is negated. Only
        for hashable ``optimize`` objects.

    Returns
    -------
    path : tuple[tuple[int]]
        The contraction path, whose interpretation is thus: the input tensors
        are assumed to be stored in a list, i.e. indexed by ``range(N)``. Each
        contraction in the path is a set of indices, the tensors at these
        locations should be *popped* from the list and then the result of the
        contraction *appended*.
    """
    inputs, output, size_dict, optimize = normalize_input(
        inputs, output, size_dict, shapes, optimize, canonicalize
    )

    if cache and can_hash_optimize(type(optimize)):
        optimize = hash_prepare_optimize(optimize)
        return _cached_path(
            tuple(map(tuple, inputs)),
            tuple(output),
            tuple(size_dict.items()),
            optimize,
            preset_revision(),
        )
    return find_path(inputs, output, size_dict, optimize)


def array_contract_tree(
    inputs: Any,
    output: Any = None,
    size_dict: Any = None,
    shapes: Any = None,
    optimize: Any = "auto",
    canonicalize: bool = True,
    sort_contraction_indices: bool = False,
) -> ContractionTree:
    """Get the ``ContractionTree`` for the tensor contraction specified by
    ``inputs``, ``output`` and ``size_dict``, with optimization strategy given
    by ``optimize``. The tree can be used to inspect and also perform the
    contraction.

    Parameters
    ----------
    inputs : Sequence[Sequence[Hashable]]
        The inputs terms.
    output : Sequence[Hashable], optional
        The output term.
    size_dict : dict[Hashable, int], optional
        The size of each index, if given, ``shapes`` is ignored.
    shapes : Sequence[tuple[int]], optional
        The shape of each input array. Needed if ``size_dict`` not supplied.
    optimize : str, path_like, PathOptimizer, or ContractionTree
        The optimization strategy to use. This can be:

        - A string preset, e.g. ``'auto'``, ``'greedy'``, ``'optimal'``.
        - A ``PathOptimizer`` instance.
        - An explicit path, e.g. ``[(0, 1), (2, 3), ...]``.
        - An explicit ``ContractionTree`` instance.

    canonicalize : bool, optional
        If ``True``, canonicalize the inputs and output so that the indices
        are relabelled ``'a', 'b', 'c', ...``, etc. in the order they appear.
    sort_contraction_indices : bool, optional
        If ``True``, call ``tree.sort_contraction_indices()``.

    Returns
    -------
    ContractionTree

    See Also
    --------
    array_contract, array_contract_expression, einsum_tree
    """
    inputs, output, size_dict, optimize = normalize_input(
        inputs, output, size_dict, shapes, optimize, canonicalize
    )

    nterms = len(inputs)
    if nterms == 1:
        # there is no path
        optimize = ()
    elif nterms <= 2:
        # TODO: maybe don't prempt here due to single term simplifications?
        # only a single possible path
        optimize = ((0, 1),)

    tree = find_tree(inputs, output, size_dict, optimize)

    if sort_contraction_indices and nterms > 1:
        tree.sort_contraction_indices()

    return tree


def einsum_tree(
    *args: Any,
    optimize: Any = "auto",
    canonicalize: bool = False,
    sort_contraction_indices: bool = False,
) -> ContractionTree:
    """Get the `ContractionTree` for the einsum equation ``eq`` and
    optimization strategy ``optimize``. The tree can be used to inspect and
    also perform the contraction.

    Parameters
    ----------
    eq : str
        The equation to use for contraction, for example ``'ab,bc->ac'``.
    shapes : Sequence[tuple[int]]
        The shape of each input array.
    optimize : str, path_like, PathOptimizer, or ContractionTree
        The optimization strategy to use. This can be:

        - A string preset, e.g. ``'auto'``, ``'greedy'``, ``'optimal'``.
        - A ``PathOptimizer`` instance.
        - An explicit path, e.g. ``[(0, 1), (2, 3), ...]``.
        - An explicit ``ContractionTree`` instance.

    canonicalize : bool, optional
        If ``True``, canonicalize the inputs and output so that the indices
        are relabelled ``'a', 'b', 'c', ...``, etc. in the order they appear.
    sort_contraction_indices : bool, optional
        If ``True``, call ``tree.sort_contraction_indices()``.

    Returns
    -------
    ContractionTree

    See Also
    --------
    einsum, einsum_expression, array_contract_tree
    """
    # construct the individual terms and find explicit output
    inputs, output, shapes = parse_einsum_input(args, shapes=True, tuples=True)
    return array_contract_tree(
        inputs,
        output,
        shapes=shapes,
        optimize=optimize,
        canonicalize=canonicalize,
        sort_contraction_indices=sort_contraction_indices,
    )
