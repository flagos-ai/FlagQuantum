"""Array contraction, reusable expressions and ncon with native planning.

Derived from ``cotengra/interface.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
from typing import Any

import autoray as ar

from .array_contractor import get_default_implementation
from .planning.interface import array_contract_tree, normalize_input
from .planning.reconfigure import preset_revision
from .planning.utils import (
    inputs_output_to_eq,
    parse_einsum_input,
    shapes_inputs_to_size_dict,
)


class Variadic:
    """Wrapper to make non-variadic (i.e. with signature ``f(arrays)``)
    function variadic (i.e. with signature ``f(*arrays)``).
    """

    __slots__ = ("fn", "kwargs")

    def __init__(self, fn: Any, **kwargs: Any) -> None:
        self.fn = fn
        self.kwargs = kwargs

    def __call__(self, *arrays: Any, **kwargs: Any) -> Any:
        return self.fn(arrays, **self.kwargs, **kwargs)


class Via:
    """Wrapper that applies one function to the input arrays and another to
    the output array. For example, moving the tensors from CPU to GPU and back.
    """

    __slots__ = ("convert_in", "convert_out", "fn")

    def __init__(self, fn: Any, convert_in: Any, convert_out: Any) -> None:
        self.fn = fn
        self.convert_in = convert_in
        self.convert_out = convert_out

    def __call__(self, *arrays: Any, **kwargs: Any) -> Any:
        converted = map(self.convert_in, arrays)
        out = self.fn(*converted, **kwargs)
        return self.convert_out(out)


class WithBackend:
    """Wrapper to make any autoray written function take a ``backend`` kwarg,
    by simply using `autoray.backend_like`.
    """

    __slots__ = ("fn",)

    def __init__(self, fn: Any) -> None:
        self.fn = fn

    def __call__(self, *args: Any, backend: Any = None, **kwargs: Any) -> Any:
        if backend is None:
            return self.fn(*args, **kwargs)
        with ar.backend_like(backend):
            return self.fn(*args, **kwargs)


def _array_contract_expression_with_constants(
    inputs: Any,
    output: Any,
    size_dict: Any,
    constants: Any,
    optimize: Any = "auto",
    implementation: Any = None,
    prefer_einsum: bool = False,
    autojit: bool = False,
    via: Any = None,
    sort_contraction_indices: bool = False,
    cache: bool = True,
    strip_exponent: bool = False,
    check_zero: bool = False,
) -> Any:
    if any(i not in range(len(inputs)) for i in constants):
        raise ValueError("Invalid constant operand index")
    # make a lazy variable for each non-constant input
    lazy_variables = []
    # and another list of all inputs, including constant arrays
    lazy_variables_and_constants: list[Any] = []

    for i in range(len(inputs)):
        if i in constants:
            constant = constants[i]
            if via is not None:
                constant = via[0](constant)
            lazy_variables_and_constants.append(constant)
        else:
            term = tuple(inputs[i])
            shape = tuple(size_dict[ix] for ix in term)
            # want to generate function as if it were written with autoray
            v = ar.lazy.Variable(shape, backend="autoray.numpy")
            lazy_variables.append(v)
            lazy_variables_and_constants.append(v)

    # get the full expression, without constants
    full_expr = array_contract_expression(
        inputs,
        output,
        size_dict,
        optimize=optimize,
        constants=None,
        canonicalize=False,
        strip_exponent=strip_exponent,
        check_zero=check_zero,
        implementation=implementation,
        # wait to jit until after constants are folded
        autojit=False,
        prefer_einsum=prefer_einsum,
        sort_contraction_indices=sort_contraction_indices,
        cache=cache,
    )

    # Exponent stripping returns two values. Bind the fixed arguments
    # directly for this case, retaining zero checks at execution time.
    fn: Any
    if not lazy_variables:
        result = full_expr(*lazy_variables_and_constants)

        def fixed(*, backend: Any = None) -> Any:
            return result

        fn = fixed
    elif strip_exponent:
        positions = tuple(i for i in range(len(inputs)) if i not in constants)

        def bound(*arrays: Any, backend: Any = None) -> Any:
            operands = lazy_variables_and_constants.copy()
            for pos, x in zip(positions, arrays, strict=True):
                operands[pos] = x
            return full_expr(*operands, backend=backend)

        fn = ar.autojit(bound) if autojit else bound
    else:
        traced = full_expr(*lazy_variables_and_constants)
        folded = traced.get_function(lazy_variables, fold_constants=True)
        fn = ar.autojit(folded) if autojit else WithBackend(folded)

    if via is not None:
        fn = Via(fn, *via)

    return fn


def _wrap_strip_exponent_final(fn: Any) -> Any:
    @functools.wraps(fn)
    def fn_stripped(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs), 0.0

    return fn_stripped


def _build_expression(
    inputs: Any,
    output: Any = None,
    size_dict: Any = None,
    optimize: Any = "auto",
    strip_exponent: Any = False,
    check_zero: bool = False,
    implementation: Any = None,
    prefer_einsum: bool = False,
    autojit: bool = False,
    via: Any = None,
    sort_contraction_indices: bool = False,
) -> Any:
    if len(inputs) == 1:
        # no need to construct a tree
        term = tuple(inputs[0])
        output = tuple(output)

        if term == output:
            # 'contraction' is a no-op

            def fn(*arrays: Any, backend: Any = None) -> Any:
                # this is surprisingly complicated 'to do nothing', since we
                # have to respect potential backend conversion
                x = arrays[0]
                if backend is None:
                    # haven't requested a specific backend, just return
                    return x
                if backend == ar.infer_backend(x):
                    # requested backend is the same as the input, just return
                    return x
                # requested backend is different, convert
                return ar.do("array", arrays[0], like=backend)

        elif len(term) == len(output):
            # 'contraction' is just a transposition
            perm = tuple(map(term.index, output))

            def fn(*arrays: Any, backend: Any = None) -> Any:
                return ar.do("transpose", arrays[0], perm, like=backend)

        else:
            # contraction involves traces / reductions
            eq = inputs_output_to_eq(inputs, output)

            def fn(*arrays: Any, backend: Any = None) -> Any:
                return ar.do("einsum", eq, arrays[0], like=backend)

        if strip_exponent:
            fn = _wrap_strip_exponent_final(fn)

    else:
        # get the contraction tree
        tree = array_contract_tree(
            inputs,
            output,
            size_dict,
            optimize=optimize,
            sort_contraction_indices=sort_contraction_indices,
            canonicalize=False,
        )

        if not tree.sliced_inds:
            # can extract pure sliced contraction function, forget tree
            fn = tree.get_contractor(
                strip_exponent=strip_exponent,
                check_zero=check_zero,
                autojit=autojit,
                prefer_einsum=prefer_einsum,
                implementation=implementation,
            )
        else:
            # can't extract pure sliced contraction function yet...
            fn = Variadic(
                tree.contract,
                strip_exponent=strip_exponent,
                check_zero=check_zero,
                autojit=autojit,
                prefer_einsum=prefer_einsum,
                implementation=implementation,
            )

    if via is not None:
        fn = Via(fn, *via)

    return fn


@functools.lru_cache(4096)
def _cached_expression(
    inputs: Any, output: Any, sizes: Any, optimize: Any, options: Any, revision: int
) -> Any:
    return _build_expression(
        inputs, output, dict(sizes), optimize=optimize, **dict(options)
    )


def array_contract_expression(
    inputs: Any,
    output: Any = None,
    size_dict: Any = None,
    shapes: Any = None,
    optimize: Any = "auto",
    constants: Any = None,
    canonicalize: bool = True,
    cache: bool = True,
    **kwargs: Any,
) -> Any:
    """Get a callable 'expression' that will contract tensors with indices and
    shapes described by ``inputs`` and ``size_dict`` to ``output``. The
    ``optimize`` kwarg can be a path, optimizer or also a contraction tree. In
    the latter case sliced indices for example will be used if present. The
    same is true if ``optimize`` is an optimizer that can directly produce
    ``ContractionTree`` instances (i.e. has a ``.search()`` method).

    Parameters
    ----------
    inputs : Sequence[Sequence[Hashable]]
        The inputs terms.
    output : Sequence[Hashable]
        The output term.
    size_dict : dict[Hashable, int]
        The size of each index.
    optimize : str, path_like, PathOptimizer, or ContractionTree
        The optimization strategy to use. This can be:

        - A string preset, e.g. ``'auto'``, ``'greedy'``, ``'optimal'``.
        - A ``PathOptimizer`` instance.
        - An explicit path, e.g. ``[(0, 1), (2, 3), ...]``.
        - An explicit ``ContractionTree`` instance.

        If the optimizer provides sliced indices they will be used.
    constants : dict[int, array_like], optional
        A mapping of constant input positions to constant arrays. If given, the
        final expression will take only the remaining non-constant tensors as
        inputs. Note this is a different format to the ``constants`` kwarg of
        :func:`einsum_expression` since it also provides the constant arrays.
    implementation : str or tuple[callable, callable], optional
        What library to use to actually perform the contractions. Options are:

        - None: select automatically.
        - "autoray": dispatch with autoray, using the ``tensordot`` and
          ``einsum`` implementation of the backend.
        - "cotengra": use the ``tensordot`` and ``einsum`` implementation
          of FlagQuantum, which is based on batch matrix multiplication. This
          is faster for some backends like numpy, and also enables libraries
          which don't yet provide ``tensordot`` and ``einsum`` to be used.
        - "cuquantum": use the cuquantum library to perform the whole
          contraction (not just individual contractions).
        - tuple[callable, callable]: manually supply the ``tensordot`` and
          ``einsum`` implementations to use.

    autojit : bool, optional
        If ``True``, use :func:`autoray.autojit` to compile the contraction
        function.
    via : tuple[callable, callable], optional
        If given, the first function will be applied to the input arrays and
        the second to the output array. For example, moving the tensors from
        CPU to GPU and back.
    sort_contraction_indices : bool, optional
        If ``True``, call ``tree.sort_contraction_indices()`` before
        constructing the contraction function.
    cache : bool, optional
        If ``True``, cache the contraction expression. This negates the
        overhead of pathfinding and building the expression when
        a contraction is performed multiple times. Only for hashable
        ``optimize`` objects.

    Returns
    -------
    expr : callable
        A callable, signature ``expr(*arrays)`` that will contract ``arrays``
        with shapes ``shapes``.

    See Also
    --------
    einsum_expression, array_contract, array_contract_tree
    """
    inputs, output, size_dict, optimize = normalize_input(
        inputs, output, size_dict, shapes, optimize, canonicalize
    )

    if constants is not None:
        # handle constants specially with autoray
        return _array_contract_expression_with_constants(
            inputs,
            output,
            size_dict,
            constants,
            optimize=optimize,
            cache=cache,
            **kwargs,
        )

    if kwargs.get("implementation") is None:
        kwargs["implementation"] = get_default_implementation()
    if cache and isinstance(optimize, (str, tuple, list)):
        if isinstance(optimize, (tuple, list)):
            optimize = tuple(tuple(x) if isinstance(x, list) else x for x in optimize)
        key = (
            tuple(map(tuple, inputs)),
            tuple(output),
            tuple(size_dict.items()),
            optimize,
            tuple(sorted(kwargs.items())),
            preset_revision(),
        )
        try:
            hash(key)
        except TypeError:
            import warnings

            warnings.warn(
                "Expression caching disabled for unhashable arguments", stacklevel=2
            )
        else:
            return _cached_expression(*key)
    return _build_expression(inputs, output, size_dict, optimize=optimize, **kwargs)


def array_contract(
    arrays: Any,
    inputs: Any,
    output: Any = None,
    optimize: Any = "auto",
    strip_exponent: Any = False,
    check_zero: bool = False,
    cache_expression: bool = True,
    backend: Any = None,
    **kwargs: Any,
) -> Any:
    """Perform the tensor contraction specified by ``inputs``, ``output`` and
    ``size_dict``, using strategy given by ``optimize``. By default the path
    finding and expression building is cached, so that if the a matching
    contraction is performed multiple times the overhead is negated.

    Parameters
    ----------
    arrays : Sequence[array_like]
        The arrays to contract.
    inputs : Sequence[Sequence[Hashable]]
        The inputs terms.
    output : Sequence[Hashable]
        The output term.
    optimize : str, path_like, PathOptimizer, or ContractionTree
        The optimization strategy to use. This can be:

        - A string preset, e.g. ``'auto'``, ``'greedy'``, ``'optimal'``.
        - A ``PathOptimizer`` instance.
        - An explicit path, e.g. ``[(0, 1), (2, 3), ...]``.
        - An explicit ``ContractionTree`` instance.

        If the optimizer provides sliced indices they will be used.
    strip_exponent : bool, optional
        If ``True``, eagerly strip the exponent (in log10) from intermediate
        tensors to control numerical problems from leaving the range of the
        datatype. This method then returns the scaled 'mantissa' output array
        and the exponent separately.
    check_zero : bool, optional
        If ``True``, when ``strip_exponent=True``, explicitly check for
        zero-valued intermediates that would otherwise produce ``nan``, and
        return a zero mantissa with exponent ``0.0`` if one is found.
    cache_expression : bool, optional
        If ``True``, cache the expression used to contract the arrays. This
        negates the overhead of pathfinding and building the expression when
        a contraction is performed multiple times. Only for hashable
        ``optimize`` objects.
    backend : str, optional
        If given, the explicit backend to use for the contraction, by default
        the backend is dispatched automatically.
    kwargs
        Passed to :func:`array_contract_expression`.

    Returns
    -------
    array_like or (array_like, scalar)
        The result of the contraction. If ``strip_exponent`` is ``True``, the
        result is a tuple of the output array mantissae and the exponent
        (in log10).

    See Also
    --------
    array_contract_expression, array_contract_tree, einsum
    """
    shapes = tuple(map(ar.shape, arrays))
    expr = array_contract_expression(
        inputs,
        output,
        shapes=shapes,
        optimize=optimize,
        strip_exponent=strip_exponent,
        check_zero=check_zero,
        cache=cache_expression,
        **kwargs,
    )
    return expr(*arrays, backend=backend)


def einsum_expression(
    *args: Any,
    optimize: Any = "auto",
    constants: Any = None,
    cache: bool = True,
    **kwargs: Any,
) -> Any:
    """Get a callable 'expression' that will contract tensors with shapes
    ``shapes`` according to equation ``eq``. The ``optimize`` kwarg can be a
    path, optimizer or also a contraction tree. In the latter case sliced
    indices for example will be used if present. The same is true if
    ``optimize`` is an optimizer that can directly produce ``ContractionTree``
    instances (i.e. has a ``.search()`` method).

    Parameters
    ----------
    eq : str
        The equation to use for contraction, for example ``'ab,bc->ac'``.
        The output will be automatically computed if not supplied, but Ellipses
        (`'...'`) are not supported.
    shapes : Sequence[tuple[int]]
        The shapes of the tensors to contract, or the constant tensor itself
        if marked as constant in ``constants``.
    optimize : str, path_like, PathOptimizer, or ContractionTree
        The optimization strategy to use. This can be:

        - A string preset, e.g. ``'auto'``, ``'greedy'``, ``'optimal'``.
        - A ``PathOptimizer`` instance.
        - An explicit path, e.g. ``[(0, 1), (2, 3), ...]``.
        - An explicit ``ContractionTree`` instance.

        If the optimizer provides sliced indices they will be used.
    constants : Sequence of int, optional
        The indices of tensors to treat as constant, the final expression will
        take the remaining non-constant tensors as inputs. Note this is a
        different format to the ``constants`` kwarg of
        :func:`array_contract_expression` since the actual constant arrays are
        inserted into ``shapes``.
    implementation : str or tuple[callable, callable], optional
        What library to use to actually perform the contractions. Options
        are:

        - None: select automatically.
        - "autoray": dispatch with autoray, using the ``tensordot`` and
          ``einsum`` implementation of the backend.
        - "cotengra": use the ``tensordot`` and ``einsum`` implementation of
          FlagQuantum, which is based on batch matrix multiplication. This is
          faster for some backends like numpy, and also enables libraries which
          don't yet provide ``tensordot`` and ``einsum`` to be used.
        - "cuquantum": use the cuquantum library to perform the whole
          contraction (not just individual contractions).
        - tuple[callable, callable]: manually supply the ``tensordot`` and
          ``einsum`` implementations to use.

    autojit : bool, optional
        If ``True``, use :func:`autoray.autojit` to compile the contraction
        function.
    via : tuple[callable, callable], optional
        If given, the first function will be applied to the input arrays and
        the second to the output array. For example, moving the tensors from
        CPU to GPU and back.
    sort_contraction_indices : bool, optional
        If ``True``, call ``tree.sort_contraction_indices()`` before
        constructing the contraction function.
    cache : bool, optional
        If ``True``, cache the contraction expression. This negates the
        overhead of pathfinding and building the expression when
        a contraction is performed multiple times. Only for hashable
        ``optimize`` objects.

    Returns
    -------
    expr : callable
        A callable, signature ``expr(*arrays)`` that will contract ``arrays``
        with shapes matching ``shapes``.

    See Also
    --------
    einsum, einsum_tree, array_contract_expression
    """
    # construct the individual terms and find explicit output
    inputs, output, shapes = parse_einsum_input(
        args,
        shapes=True,
        tuples=True,
        constants=constants,
    )

    if constants is not None:
        # shapes includes the constant arrays
        term_shapes = []
        if any(i not in range(len(inputs)) for i in constants):
            raise ValueError("Invalid constant operand index")
        parsed_constants = {}
        for i, s in enumerate(shapes):
            if i in constants:
                # extract the array and turn into a shape
                parsed_constants[i] = s
                s = ar.shape(s)
            term_shapes.append(s)
        size_dict = shapes_inputs_to_size_dict(term_shapes, inputs)
    else:
        parsed_constants = None
        size_dict = shapes_inputs_to_size_dict(shapes, inputs)

    return array_contract_expression(
        inputs,
        output,
        size_dict,
        optimize=optimize,
        constants=parsed_constants,
        cache=cache,
        **kwargs,
    )


def einsum(
    *args: Any,
    optimize: Any = "auto",
    strip_exponent: Any = False,
    cache_expression: bool = True,
    backend: Any = None,
    **kwargs: Any,
) -> Any:
    """Perform an einsum contraction, using native planning, using strategy given by
    ``optimize``. By default the path finding and expression building is
    cached, so that if a matching contraction is performed multiple times the
    overhead is negated.

    Parameters
    ----------
    eq : str
        The equation to use for contraction, for example ``'ab,bc->ac'``.
    arrays : Sequence[array_like]
        The arrays to contract.
    optimize : str, path_like, PathOptimizer, or ContractionTree
        The optimization strategy to use. This can be:

        - A string preset, e.g. ``'auto'``, ``'greedy'``, ``'optimal'``.
        - A ``PathOptimizer`` instance.
        - An explicit path, e.g. ``[(0, 1), (2, 3), ...]``.
        - An explicit ``ContractionTree`` instance.

        If the optimizer provides sliced indices they will be used.
    strip_exponent : bool, optional
        If ``True``, eagerly strip the exponent (in log10) from intermediate
        tensors to control numerical problems from leaving the range of the
        datatype. This method then returns the scaled 'mantissa' output array
        and the exponent separately.
    cache_expression : bool, optional
        If ``True``, cache the expression used to contract the arrays. This
        negates the overhead of pathfinding and building the expression when
        a contraction is performed multiple times. Only for hashable
        ``optimize`` objects.
    backend : str, optional
        If given, the explicit backend to use for the contraction, by default
        the backend is dispatched automatically.
    kwargs
        Passed to :func:`array_contract_expression`.

    Returns
    -------
    array_like or (array_like, scalar)
        The result of the contraction. If ``strip_exponent`` is ``True``, the
        result is a tuple of the output array mantissae and the exponent
        (in log10).

    See Also
    --------
    einsum_expression, einsum_tree, array_contract
    """
    inputs, output, arrays = parse_einsum_input(
        args,
        shapes=False,
        tuples=True,
    )
    return array_contract(
        arrays,
        inputs,
        output,
        optimize=optimize,
        strip_exponent=strip_exponent,
        cache_expression=cache_expression,
        backend=backend,
        **kwargs,
    )


def ncon(arrays: Any, indices: Any, **kwargs: Any) -> Any:
    """Perform a contraction specified by the `ncon` style indices, using
    native planning. This is very similar to `array_contract`, but the indices
    should be intergers, with negative integers specifying outputs. The
    output order is determined by the order of the negative integers, like
    ``[-1, -2, -3, ...]``.

    See paper https://arxiv.org/abs/1402.0939 and python implementation
    https://github.com/mhauru/ncon.

    The contraction order is found as with other array routines, and does
    *not* default to contracting in the order given by the indices.

    Parameters
    ----------
    arrays : Sequence[array_like]
        The arrays to contract.
    indices : Sequence[Sequence[int]]
        The indices to contract, with negative integers specifying outputs.
    kwargs : dict
        Supplied to `array_contract`.

    Returns
    -------
    array_like or (array_like, scalar)
        The result of the contraction. If ``strip_exponent`` is ``True``, the
        result is a tuple of the output array mantissae and the exponent
        (in log10).
    """
    inputs = []
    negative: set[int] = set()

    # we just need to put negative integers in the output
    for ixs in indices:
        for ix in ixs:
            if isinstance(ix, int) and ix < 0:
                negative.add(ix)
        inputs.append(tuple(ixs))

    # and sort them like [-1, -2, ...]
    output = sorted(negative, reverse=True)

    return array_contract(
        arrays,
        inputs,
        output,
        **kwargs,
    )


# Public compatibility names for the equation-based interface.
contract = einsum
contract_expression = einsum_expression
