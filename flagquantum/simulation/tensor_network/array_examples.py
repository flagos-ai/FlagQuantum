"""Generate normalized NumPy operands for testing and benchmarking.

Derived from ``cotengra/utils.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from typing import Any

from .planning.utils import eq_to_inputs_output, get_rng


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
