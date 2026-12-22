"""Compile a contraction tree into backend-dispatched pairwise operations.

Derived from ``cotengra/contract.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

from autoray import get_lib_fn, infer_backend_multi

from .array_ops import einsum, tensordot

DEFAULT_IMPLEMENTATION: Any = "auto"
_override: ContextVar[Any] = ContextVar("implementation", default=None)


def set_default_implementation(impl: Any) -> None:
    global DEFAULT_IMPLEMENTATION
    DEFAULT_IMPLEMENTATION = impl


def get_default_implementation() -> Any:
    impl = _override.get()
    return DEFAULT_IMPLEMENTATION if impl is None else impl


@contextlib.contextmanager
def default_implementation(impl: Any) -> Iterator[None]:
    """Override backend dispatch only within the calling context."""
    token = _override.set(impl)
    try:
        yield
    finally:
        _override.reset(token)


def extract_contractions(
    tree: Any,
    order: Any = None,
    prefer_einsum: bool = False,
) -> Any:
    """Extract just the information needed to perform the contraction.

    Parameters
    ----------
    order : str or callable, optional
        Supplied to :meth:`ContractionTree.traverse`.
    prefer_einsum : bool, optional
        Prefer to use ``einsum`` for pairwise contractions, even if
        ``tensordot`` can perform the contraction.

    Returns
    -------
    contractions : tuple
        A tuple of tuples, each containing the information needed to
        perform a pairwise contraction. Each tuple contains:

        - ``p``: the parent node,
        - ``left``: the left child node,
        - ``r``: the right child node,
        - ``tdot``: whether to use ``tensordot`` or ``einsum``,
        - ``arg``: the argument to pass to ``tensordot`` or ``einsum`` i.e.
           ``axes`` or ``eq``,
        - ``perm``: the permutation required after the contraction, if any
          (only applies to tensordot).

        If both ``left`` and ``r`` are ``None``, the the operation is a single
        term simplification performed with ``einsum``.
    """
    if tree.N == 1:
        # trivial 'contraction', single input maps directly to output
        # possibly with reductions/transpose, setting left but not r flags this
        pi = 1
        li = 0
        ri = None
        tdot = False
        arg = tree.get_eq_sliced()
        perm = None
        return [(pi, li, ri, tdot, arg, perm)]

    contractions = []

    # for compactness we convert nodes to ssa indices
    ssas = {leaf: i for i, leaf in enumerate(tree.gen_leaves())}
    ssa = len(ssas)

    # pairwise contractions
    for p, left, r in tree.traverse(order=order):
        li = ssas.pop(left)
        ri = ssas.pop(r)
        pi = ssas[p] = ssa
        ssa += 1

        if prefer_einsum or not tree.get_can_dot(p):
            tdot = False
            arg = tree.get_einsum_eq(p)
            perm = None
        else:
            tdot = True
            arg = tree.get_tensordot_axes(p)
            perm = tree.get_tensordot_perm(p)

        contractions.append((pi, li, ri, tdot, arg, perm))

    if tree.preprocessing:
        # inplace single term simplifications
        # n.b. these are populated lazily when the other information is
        # computed above, so we do it after
        pre_contractions = (
            (i, None, None, False, eq, None) for i, eq in tree.preprocessing.items()
        )
        return (*pre_contractions, *contractions)

    return tuple(contractions)


class Contractor:
    """Default FlagQuantum network contractor.

    Parameters
    ----------
    contractions : tuple[tuple]
        The sequence of contractions to perform. Each contraction should be a
        tuple containing:

        - ``p``: the parent node,
        - ``left``: the left child node,
        - ``r``: the right child node,
        - ``tdot``: whether to use ``tensordot`` or ``einsum``,
        - ``arg``: the argument to pass to ``tensordot`` or ``einsum`` i.e.
          ``axes`` or ``eq``,
        - ``perm``: the permutation required after the contraction, if any
          (only applies to tensordot).

        e.g. built by calling ``extract_contractions(tree)``.

    strip_exponent : bool, optional
        If ``True``, eagerly strip the exponent (in log10) from
        intermediate tensors to control numerical problems from leaving the
        range of the datatype. This method then returns the scaled
        'mantissa' output array and the exponent separately.
    check_zero : bool, optional
        If ``True``, when ``strip_exponent=True``, explicitly check for
        zero-valued intermediates that would otherwise produce ``nan``,
        and return a zero mantissa with exponent ``0.0`` if one is found.
    backend : str, optional
        What library to use for ``tensordot``, ``einsum`` and
        ``transpose``, it will be automatically inferred from the input
        arrays if not given.
    progbar : bool, optional
        Whether to show a progress bar.
    """

    __slots__ = (
        "__weakref__",
        "backend",
        "check_zero",
        "contractions",
        "implementation",
        "progbar",
        "strip_exponent",
    )

    def __init__(
        self,
        contractions: Any,
        strip_exponent: Any = False,
        check_zero: bool = False,
        implementation: Any = "auto",
        backend: Any = None,
        progbar: bool = False,
    ) -> None:
        self.contractions = contractions
        self.strip_exponent = strip_exponent
        self.check_zero = check_zero
        self.implementation = implementation
        self.backend = backend
        self.progbar = progbar

    def __call__(self, *arrays: Any, **kwargs: Any) -> Any:
        """Contract ``arrays`` using operations listed in ``contractions``.

        Parameters
        ----------
        arrays : sequence of array-like
            The arrays to contract.
        kwargs : dict
            Override the default settings for this contraction only.

        Returns
        -------
        output : array
            The contracted output, it will be scaled if ``strip_exponent==True``.
        exponent : float
            The exponent of the output in base 10, returned only if
            ``strip_exponent==True``.
        """
        backend = kwargs.pop("backend", self.backend)
        progbar = kwargs.pop("progbar", self.progbar)
        check_zero = kwargs.pop("check_zero", self.check_zero)
        strip_exponent = kwargs.pop("strip_exponent", self.strip_exponent)
        implementation = kwargs.pop("implementation", self.implementation)
        if kwargs:
            raise TypeError(f"Unknown keyword arguments: {kwargs}.")

        if not arrays:
            raise ValueError("Expected at least one operand")
        if backend is None:
            backend = infer_backend_multi(*arrays)
        # Older autoray releases share one namespace cache entry for all
        # string backend names. Resolve operations by backend and function
        # so a preceding NumPy call cannot redirect a tensor with gradients.

        if implementation == "auto":
            if backend == "numpy":
                # by default only replace numpy's einsum/tensordot
                implementation = "native"
            else:
                implementation = "autoray"

        if implementation in ("cotengra", "native"):
            _einsum, _tensordot = einsum, tensordot
        elif implementation == "pytblis":
            import pytblis

            _einsum = pytblis.einsum
            _tensordot = pytblis.tensordot
        elif implementation == "autoray":
            try:
                _einsum = get_lib_fn(backend, "einsum")
            except ImportError:
                # use local (matmul) implementation
                _einsum = einsum

            try:
                _tensordot = get_lib_fn(backend, "tensordot")
            except ImportError:
                # use local (matmul) implementation
                _tensordot = tensordot
        else:
            # manually supplied
            _einsum, _tensordot = implementation

        # temporary storage for intermediates
        count = len(arrays)
        temps = dict(enumerate(arrays))

        exponent = 0.0 if (strip_exponent is not False) else None
        is_zero = False

        if progbar:
            import tqdm

            contractions: Any = tqdm.tqdm(self.contractions, total=count - 1)
        else:
            contractions = self.contractions

        for pi, li, ri, tdot, arg, perm in contractions:
            if ri is None:
                if li is None:
                    # single term simplification, perform inplace with einsum
                    temps[pi] = _einsum(arg, temps[pi])
                    continue
                else:
                    # trivial 'contraction', single input maps directly to
                    # output, possibly with reductions/transpose via einsum
                    p_array = _einsum(arg, temps[li])
                    if strip_exponent:
                        return p_array, 0.0
                    return p_array

            # get input arrays for this contraction
            l_array = temps.pop(li)
            r_array = temps.pop(ri)

            if tdot:
                # tensordot requires equal contracted dimensions, even
                # when the original equation permits broadcasting.
                for a_axis, b_axis in zip(*arg, strict=True):
                    da, db = l_array.shape[a_axis], r_array.shape[b_axis]
                    if da != db and 1 in (da, db):
                        if da == 1:
                            dims = list(l_array.shape)
                            dims[a_axis] = db
                            l_array = get_lib_fn(backend, "broadcast_to")(
                                l_array, tuple(dims)
                            )
                        else:
                            dims = list(r_array.shape)
                            dims[b_axis] = da
                            r_array = get_lib_fn(backend, "broadcast_to")(
                                r_array, tuple(dims)
                            )
                p_array = _tensordot(l_array, r_array, arg)
                if perm:
                    p_array = get_lib_fn(backend, "transpose")(p_array, perm)
            else:
                p_array = _einsum(arg, l_array, r_array)

            if exponent is not None:
                factor = get_lib_fn(backend, "max")(get_lib_fn(backend, "abs")(p_array))

                if check_zero and float(factor) == 0.0:
                    # exact zero, skip scaling
                    # XXX: to produce a compatible output just keep contracting
                    is_zero = True
                else:
                    exponent = exponent + get_lib_fn(backend, "log10")(factor)

                    if backend == "tensorflow":
                        factor = get_lib_fn(backend, "astype")(factor, p_array.dtype)
                        # TODO: currently special case tensorflow, autoray
                        # needs fix for autojit and astype to use generally

                    p_array = p_array / factor

            # insert the new intermediate array
            temps[pi] = p_array

        if exponent is not None:
            if is_zero:
                return p_array, 0.0
            return p_array, exponent

        return p_array


class CuQuantumContractor:
    def __init__(
        self,
        tree: Any,
        handle_slicing: Any = False,
        autotune: Any = False,
        **kwargs: Any,
    ) -> None:
        if kwargs.pop("strip_exponent", None):
            raise ValueError("strip_exponent=True not supported with cuQuantum")

        if tree.has_preprocessing():
            raise ValueError("Preprocessing not supported with cuQuantum yet.")

        if kwargs.pop("progbar", None):
            import warnings

            warnings.warn("Progress bar not supported with cuQuantum yet.")

        if handle_slicing:
            self.eq = tree.get_eq()
            self.shapes = tree.get_shapes()
        else:
            self.eq = tree.get_eq_sliced()
            self.shapes = tree.get_shapes_sliced()

        if tree.is_complete():
            kwargs.setdefault("optimize", {})
            kwargs["optimize"].setdefault("path", tree.get_path())

            if handle_slicing and tree.sliced_inds:
                kwargs["optimize"].setdefault(
                    "slicing",
                    [(ix, tree.size_dict[ix] - 1) for ix in tree.sliced_inds],
                )

        self.kwargs = kwargs
        self.autotune = 3 if autotune is True else autotune
        self.handle = None
        self.network: Any = None

    def setup(self, *arrays: Any) -> None:
        import cuquantum

        if hasattr(cuquantum, "bindings"):
            # cuquantum-python >= 25.03
            from cuquantum.tensornet import Network
        else:
            # for cuquantum < 25.03
            from cuquantum import Network

        self.network = Network(
            self.eq,
            *arrays,
        )
        self.network.contract_path(**self.kwargs)
        if self.autotune:
            self.network.autotune(iterations=self.autotune)

    def __call__(
        self,
        *arrays: Any,
        check_zero: bool = False,
        backend: Any = None,
        progbar: bool = False,
    ) -> Any:
        # can't handle these yet
        assert not check_zero
        assert not progbar
        assert backend is None

        if self.network is None:
            self.setup(*arrays)
        else:
            self.network.reset_operands(*arrays)

        return self.network.contract()

    def __del__(self) -> None:
        if getattr(self, "network", None) is not None:
            self.network.free()


def make_contractor(
    tree: Any,
    order: Any = None,
    prefer_einsum: bool = False,
    strip_exponent: Any = False,
    check_zero: bool = False,
    implementation: Any = None,
    autojit: bool = False,
    progbar: bool = False,
) -> Any:
    """Get a reusable function which performs the contraction corresponding
    to ``tree``. The various options provide defaults that can also be overrode
    when calling the standard contractor.

    Parameters
    ----------
    tree : ContractionTree
        The contraction tree.
    order : str or callable, optional
        Supplied to :meth:`ContractionTree.traverse`, the order in which
        to perform the pairwise contractions given by the tree.
    prefer_einsum : bool, optional
        Prefer to use ``einsum`` for pairwise contractions, even if
        ``tensordot`` can perform the contraction.
    strip_exponent : bool, optional
        If ``True``, the function will strip the exponent from the output
        array and return it separately.
    check_zero : bool, optional
        If ``True``, when ``strip_exponent=True``, explicitly check for
        zero-valued intermediates that would otherwise produce ``nan``,
        and return a zero mantissa with exponent ``0.0`` if one is found.
    implementation : str or tuple[callable, callable], optional
        What library to use to actually perform the contractions. Options are

        - "auto": select from the array backend
        - "autoray": dispatch with autoray, using the ``tensordot`` and
          ``einsum`` implementation of the backend
        - "cotengra": use the native ``tensordot`` and ``einsum`` implementation, which is based on batch matrix multiplication. This is
          faster for some backends like numpy, and also enables libraries
          which don't yet provide ``tensordot`` and ``einsum`` to be used.
        - "cuquantum": use the cuquantum library to perform the whole
          contraction (not just individual contractions).
        - tuple[callable, callable]: manually supply the ``tensordot`` and
          ``einsum`` implementations to use.

    autojit : bool, optional
        If ``True``, use :func:`autoray.autojit` to compile the contraction
        function.
    progbar : bool, optional
            Whether to show progress through the contraction by default.

    Returns
    -------
    fn : callable
        The contraction function, with signature ``fn(*arrays)``.
    """
    if implementation is None:
        implementation = get_default_implementation()

    if implementation == "cuquantum":
        fn: Any = CuQuantumContractor(
            tree,
            strip_exponent=strip_exponent,
            progbar=progbar,
        )
    else:
        fn = Contractor(
            contractions=extract_contractions(tree, order, prefer_einsum),
            strip_exponent=strip_exponent,
            check_zero=check_zero,
            implementation=implementation,
            progbar=progbar,
        )
        if autojit:
            from autoray import autojit as _autojit

            fn = _autojit(fn)

    return fn
