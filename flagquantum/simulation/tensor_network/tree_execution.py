"""Execute, slice, reduce and benchmark array contractions on demand.

Derived from ``cotengra/core.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
from collections.abc import Iterator
from math import prod
from typing import Any


def is_exactly_zero(x: Any) -> bool:
    """Check whether every element of array ``x`` is exactly zero."""
    from autoray import do

    return float(do("max", do("abs", x))) == 0.0


class AdderWithMaybeExponentStripped:
    """Object that adds two arrays, or tuples of (array, exponent) together in
    a stable and branchless way. It also internally caches the backend on the
    first call.
    """

    __slots__ = ("backend", "check_zero", "namespace", "need_to_cast")

    def __init__(self, check_zero: Any = False) -> None:
        self.backend: Any = None
        self.namespace: Any = None
        self.need_to_cast = False
        self.check_zero = check_zero

    def __call__(self, x: Any, y: Any) -> Any:
        xistup = isinstance(x, tuple)
        yistup = isinstance(y, tuple)
        if not (xistup or yistup):
            # simple sum without exponent
            return x + y

        if xistup:
            xm, xe = x
        else:
            xm = x
            xe = 0.0

        if yistup:
            ym, ye = y
        else:
            ym = y
            ye = 0.0

        if self.backend is None:
            from autoray import get_namespace, infer_backend

            self.backend = infer_backend(xm)
            self.namespace = get_namespace(self.backend)
            self.need_to_cast = self.backend == "tensorflow"

        if self.check_zero:
            # exact zeros have exponent 0.0, which shouldn't set the scale
            if is_exactly_zero(xm):
                return (ym, ye)
            if is_exactly_zero(ym):
                return (xm, xe)

        # perform branchless for jit etc.
        e = max(xe, ye)

        if self.need_to_cast:
            xcoeff = self.namespace.astype(10.0 ** (xe - e), xm.dtype)
            ycoeff = self.namespace.astype(10.0 ** (ye - e), ym.dtype)
            m = xm * xcoeff + ym * ycoeff
        else:
            m = xm * 10 ** (xe - e) + ym * 10 ** (ye - e)

        return (m, e)


class TreeExecution:
    """Tensor operations, with lazy backend and compiler imports."""

    def get_contractor(
        self,
        order: Any = None,
        prefer_einsum: bool = False,
        strip_exponent: Any = False,
        check_zero: bool = False,
        implementation: Any = None,
        autojit: Any = False,
        progbar: bool = False,
    ) -> Any:
        """Get a reusable function which performs the contraction corresponding
        to this tree, cached.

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
            If ``True``, the function will eagerly strip the exponent (in
            log10) from intermediate tensors to control numerical problems from
            leaving the range of the datatype. This method then returns the
            scaled 'mantissa' output array and the exponent separately.
        check_zero : bool, optional
            If ``True``, when ``strip_exponent=True``, explicitly check for
            zero-valued intermediates that would otherwise produce ``nan``,
            and return a zero mantissa with exponent ``0.0`` if one is found.
        implementation : str or tuple[callable, callable], optional
            What library to use to actually perform the contractions. Options
            are:

            - None: choose automatically.
            - "autoray": dispatch with autoray, using the ``tensordot`` and
              ``einsum`` implementation of the backend.
            - "cotengra": use the ``tensordot`` and ``einsum`` implementation
              of FlagQuantum, which is based on batch matrix multiplication. This
              is faster for some backends like numpy, and also enables
              libraries which don't yet provide ``tensordot`` and ``einsum`` to
              be used.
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
        tree: Any = self
        from .array_contractor import get_default_implementation, make_contractor

        if implementation is None:
            implementation = get_default_implementation()
        key = (
            autojit,
            order,
            prefer_einsum,
            strip_exponent,
            check_zero,
            implementation,
            progbar,
        )
        try:
            fn = tree.contraction_cores[key]
        except KeyError:
            fn = tree.contraction_cores[key] = make_contractor(
                tree=self,
                order=order,
                prefer_einsum=prefer_einsum,
                strip_exponent=strip_exponent,
                check_zero=check_zero,
                implementation=implementation,
                autojit=autojit,
                progbar=progbar,
            )

        return fn

    def contract_core(
        self,
        arrays: Any,
        order: Any = None,
        prefer_einsum: bool = False,
        strip_exponent: Any = False,
        check_zero: bool = False,
        backend: Any = None,
        implementation: Any = None,
        autojit: Any = "auto",
        progbar: bool = False,
    ) -> Any:
        """Contract ``arrays`` with this tree. The order of the axes and
        output is assumed to be that of ``tree.inputs`` and ``tree.output``,
        but with sliced indices removed. This functon contracts the core tree
        and thus if indices have been sliced the arrays supplied need to be
        sliced as well.

        Parameters
        ----------
        arrays : sequence of array
            The arrays to contract.
        order : str or callable, optional
            Supplied to :meth:`ContractionTree.traverse`.
        prefer_einsum : bool, optional
            Prefer to use ``einsum`` for pairwise contractions, even if
            ``tensordot`` can perform the contraction.
        backend : str, optional
            What library to use for ``einsum`` and ``transpose``, will be
            automatically inferred from the arrays if not given.
        autojit : "auto" or bool, optional
            Whether to use ``autoray.autojit`` to jit compile the expression.
            If "auto", then choose based on the backend.
        progbar : bool, optional
            Show progress through the contraction.
        """
        if autojit == "auto":
            # choose for the user
            autojit = backend == "jax"

        fn = self.get_contractor(
            order=order,
            prefer_einsum=prefer_einsum,
            strip_exponent=strip_exponent is not False,
            implementation=implementation,
            autojit=autojit,
            check_zero=check_zero,
            progbar=progbar,
        )
        return fn(*arrays, backend=backend)

    def slice_key(self, i: int, strides: Any = None) -> dict[Any, int]:
        """Get the combination of sliced index values for overall slice ``i``.

        Parameters
        ----------
        i : int
            The overall slice index.

        Returns
        -------
        key : dict[str, int]
            The value each sliced index takes for slice ``i``.
        """
        tree: Any = self
        if strides is None:
            strides = tree._slice_strides()

        key = {}
        for (ind, info), stride in zip(tree.sliced_inds.items(), strides, strict=True):
            if info.project is None:
                key[ind] = i // stride
                i %= stride
            else:
                # size is 1 and i doesn't change
                key[ind] = info.project

        return key

    def slice_arrays(self, arrays: Any, i: int) -> Any:
        """Take ``arrays`` and slice the relevant inputs according to
        ``tree.sliced_inds`` and the dynary representation of ``i``.
        """
        tree: Any = self
        temp_arrays = list(arrays)

        # e.g. {'a': 2, 'd': 7, 'z': 0}
        locations = self.slice_key(i)

        for c in tree.sliced_inputs:
            # the indexing object, e.g. [:, :, 7, :, 2, :, :, 0]
            selector = tuple(
                (0 if ix in locations and dim == 1 else locations.get(ix, slice(None)))
                for ix, dim in zip(tree.inputs[c], temp_arrays[c].shape, strict=True)
            )
            # re-insert the sliced array
            temp_arrays[c] = temp_arrays[c][selector]

        return temp_arrays

    def contract_slice(self, arrays: Any, i: int, **kwargs: Any) -> Any:
        """Get slices ``i`` of ``arrays`` and then contract them."""
        return self.contract_core(self.slice_arrays(arrays, i), **kwargs)

    def gather_slices(
        self,
        slices: Any,
        backend: Any = None,
        check_zero: bool = False,
        progbar: bool = False,
    ) -> Any:
        """Gather all the output contracted slices into a single full result.
        If none of the sliced indices appear in the output, then this is a
        simple sum - otherwise the slices need to be partially summed and
        partially stacked. If ``check_zero=True`` and the slices have
        stripped exponents, exactly zero slices are ignored when choosing
        the overall exponent.
        """
        tree: Any = self
        if progbar:
            import tqdm

            slices = tqdm.tqdm(slices, total=tree.multiplicity)

        output_pos = {
            ix: i for i, ix in enumerate(tree.output) if ix in tree.sliced_inds
        }

        add_maybe_exponent_stripped = AdderWithMaybeExponentStripped(
            check_zero=check_zero
        )

        if not output_pos:
            # we can just sum everything
            result = functools.reduce(add_maybe_exponent_stripped, slices)
            if check_zero and isinstance(result, tuple) and is_exactly_zero(result[0]):
                # slices cancelled exactly
                return result[0], 0.0
            return result

        # first we sum over non-output sliced indices
        chunks: dict[Any, Any] = {}
        for i, s in enumerate(slices):
            key_slice = self.slice_key(i)
            key = tuple(key_slice[ix] for ix in output_pos)
            try:
                chunks[key] = add_maybe_exponent_stripped(chunks[key], s)
            except KeyError:
                chunks[key] = s

        if isinstance(next(iter(chunks.values())), tuple):
            # have stripped exponents, need to scale to largest
            if check_zero:
                # exact zeros shouldn't set the scale, so give them emax
                zeros = {k for k, (m, _) in chunks.items() if is_exactly_zero(m)}
                emax = max(
                    (e for k, (_, e) in chunks.items() if k not in zeros),
                    default=0.0,
                )
                for k in zeros:
                    chunks[k] = (chunks[k][0], emax)
            else:
                emax = max(v[1] for v in chunks.values())
            chunks = {k: mi * 10 ** (ei - emax) for k, (mi, ei) in chunks.items()}
        else:
            emax = None

        # then we stack these summed chunks over output sliced indices
        def recursively_stack_chunks(loc: Any, remaining: Any) -> Any:
            if not remaining:
                return chunks[loc]
            arrays = [
                recursively_stack_chunks(loc + (d,), remaining[1:])
                for d in tree.sliced_inds[remaining[0]].sliced_range
            ]
            axes = output_pos[remaining[0]] - len(loc)
            from autoray import do

            return do("stack", arrays, axes, like=backend)

        result = recursively_stack_chunks((), tuple(output_pos))

        if emax is not None:
            # strip_exponent was True, return the exponent separately
            return result, emax

        return result

    def gen_output_chunks(
        self,
        arrays: Any,
        with_key: bool = False,
        progbar: bool = False,
        **contract_opts: Any,
    ) -> Iterator[Any]:
        """Generate each output chunk of the contraction - i.e. take care of
        summing internally sliced indices only first. This assumes that the
        ``sliced_inds`` are sorted by whether they appear in the output or not
        (the default order). Useful for performing some kind of reduction over
        the final tensor object like  ``fn(x).sum()`` without constructing the
        entire thing.

        Parameters
        ----------
        arrays : sequence of array
            The arrays to contract.
        with_key : bool, optional
            Whether to yield the output index configuration key along with the
            chunk.
        progbar : bool, optional
            Show progress through the contraction chunks.

        Yields
        ------
        chunk : array
            A chunk of the contracted result.
        key : dict[str, int]
            The value each sliced output index takes for this chunk.
        """
        tree: Any = self
        # consecutive slices of size ``stepsize`` all belong to the same output
        # block because the sliced indices are sorted output first
        stepsize = prod(si.size for si in tree.sliced_inds.values() if si.inner)

        if progbar:
            import tqdm

            it: Any = tqdm.trange(tree.nslices // stepsize)
        else:
            it = range(tree.nslices // stepsize)

        add = AdderWithMaybeExponentStripped(
            check_zero=contract_opts.get("check_zero", False)
        )
        for o in it:
            chunk = self.contract_slice(arrays, o * stepsize, **contract_opts)

            if with_key:
                output_key = {
                    ix: x
                    for ix, x in self.slice_key(o * stepsize).items()
                    if ix in tree.output
                }

            for j in range(1, stepsize):
                i = o * stepsize + j
                chunk = add(chunk, self.contract_slice(arrays, i, **contract_opts))

            if with_key:
                yield chunk, output_key
            else:
                yield chunk

    def contract(
        self,
        arrays: Any,
        order: Any = None,
        prefer_einsum: bool = False,
        strip_exponent: Any = False,
        check_zero: bool = False,
        backend: Any = None,
        implementation: Any = None,
        autojit: Any = "auto",
        progbar: bool = False,
    ) -> Any:
        """Contract ``arrays`` with this tree. This function takes *unsliced*
        arrays and handles the slicing, contractions and gathering. The order
        of the axes and output is assumed to match that of ``tree.inputs`` and
        ``tree.output``.

        Parameters
        ----------
        arrays : sequence of array
            The arrays to contract.
        order : str or callable, optional
            Supplied to :meth:`ContractionTree.traverse`.
        prefer_einsum : bool, optional
            Prefer to use ``einsum`` for pairwise contractions, even if
            ``tensordot`` can perform the contraction.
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
        autojit : bool, optional
            Whether to use the 'autojit' feature of `autoray` to compile the
            contraction expression.
        progbar : bool, optional
            Whether to show a progress bar.

        Returns
        -------
        output : array
            The contracted output, it will be scaled if
            ``strip_exponent==True``.
        exponent : float
            The exponent of the output in base 10, returned only if
            ``strip_exponent==True``.

        See Also
        --------
        contract_core, contract_slice, slice_arrays, gather_slices
        """
        tree: Any = self
        if not tree.sliced_inds:
            return self.contract_core(
                arrays,
                order=order,
                prefer_einsum=prefer_einsum,
                strip_exponent=strip_exponent,
                check_zero=check_zero,
                backend=backend,
                implementation=implementation,
                autojit=autojit,
                progbar=progbar,
            )

        slices = (
            self.contract_slice(
                arrays,
                i,
                order=order,
                prefer_einsum=prefer_einsum,
                strip_exponent=strip_exponent,
                check_zero=check_zero,
                backend=backend,
                implementation=implementation,
                autojit=autojit,
            )
            for i in range(tree.multiplicity)
        )

        return self.gather_slices(
            slices, backend=backend, check_zero=check_zero, progbar=progbar
        )

    def contract_mpi(
        self, arrays: Any, comm: Any = None, root: Any = None, **kwargs: Any
    ) -> Any:
        """Contract the slices of this tree and sum them in parallel -
        *assuming* we are already running under MPI.

        Parameters
        ----------
        arrays : sequence of array
            The input (unsliced arrays)
        comm : None or mpi4py communicator
            Defaults to ``mpi4py.MPI.COMM_WORLD`` if not given.
        root : None or int, optional
            If ``root=None``, an ``Allreduce`` will be performed such that
            every process has the resulting tensor, else if an integer e.g.
            ``root=0``, the result will be exclusively gathered to that
            process using ``Reduce``, with every other process returning
            ``None``.
        kwargs
            Supplied to :meth:`ContractionTree.contract_slice`.
        """
        tree: Any = self
        from autoray import do

        if not set(tree.sliced_inds).isdisjoint(set(tree.output)):
            raise NotImplementedError(
                "Sliced and output indices overlap - currently only a simple "
                "sum of result slices is supported currently."
            )

        if comm is None:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD

        if tree.multiplicity < comm.size:
            raise ValueError(
                f"Need to have more slices than MPI processes, but have "
                f"{tree.multiplicity} and {comm.size} respectively."
            )

        # round robin compute each slice, eagerly summing
        result_i = None
        for i in range(comm.rank, tree.multiplicity, comm.size):
            # note: fortran ordering is needed for the MPI reduce
            x = do("asfortranarray", self.contract_slice(arrays, i, **kwargs))
            if result_i is None:
                result_i = x
            else:
                result_i += x

        if root is None:
            # everyone gets the summed result
            result = do("empty_like", result_i)
            comm.Allreduce(result_i, result)
            return result

        # else we only sum reduce the result to process ``root``
        if comm.rank == root:
            result = do("empty_like", result_i)
        else:
            result = None
        comm.Reduce(result_i, result, root=root)
        return result

    def benchmark(
        self,
        dtype: str = "float64",
        max_time: float = 60,
        min_reps: int = 3,
        max_reps: int = 100,
        warmup: Any = True,
        **contract_opts: Any,
    ) -> Any:
        """Benchmark the contraction of this tree.

        Parameters
        ----------
        dtype : {"float32", "float64", "complex64", "complex128"}
            The datatype to use.
        max_time : float, optional
            The maximum time to spend benchmarking in seconds.
        min_reps : int, optional
            The minimum number of repetitions to perform, regardless of time.
        max_reps : int, optional
            The maximum number of repetitions to perform, regardless of time.
        warmup : bool or int, optional
            Whether to perform a warmup run before the benchmark. If an int,
            the number of warmup runs to perform.
        contract_opts
            Supplied to :meth:`ContractionTree.contract_slice`.

        Returns
        -------
        dict
            A dictionary of benchmarking results. The keys are:

            - "time_per_slice" : float
                The average time to contract a single slice.
            - "est_time_total" : float
                The estimated total time to contract all slices.
            - "est_gigaflops" : float
                The estimated gigaflops of the contraction.

        See Also
        --------
        contract_slice
        """
        tree: Any = self
        import time

        from .array_examples import make_arrays_from_inputs

        arrays = make_arrays_from_inputs(tree.inputs, tree.size_dict, dtype=dtype)

        for i in range(int(warmup)):
            self.contract_slice(arrays, i % tree.nslices, **contract_opts)

        t0 = time.perf_counter()
        ti = t0
        i = 0
        while (ti - t0 < max_time) or (i < min_reps):
            self.contract_slice(arrays, i % tree.nslices, **contract_opts)
            ti = time.perf_counter()
            i += 1
            if i >= max_reps:
                break

        time_per_slice = (ti - t0) / i
        est_time_total = time_per_slice * tree.nslices
        est_gigaflops = tree.total_flops(dtype=dtype) / (1e9 * est_time_total)

        return {
            "time_per_slice": time_per_slice,
            "est_time_total": est_time_total,
            "est_gigaflops": est_gigaflops,
        }
