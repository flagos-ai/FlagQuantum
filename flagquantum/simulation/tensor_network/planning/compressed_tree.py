"""Surface-ordered contraction trees for compressed optimization.

Derived from ``cotengra/core.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any

from .cost import get_score_fn
from .greedy import linear_to_ssa
from .tree import ContractionTree


class ContractionTreeCompressed(ContractionTree):
    """A contraction tree for compressed contractions. Currently the only
    difference is that this defaults to the 'surface' traversal ordering.
    """

    def get_contractor(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "Compressed trees estimate costs and order only. Use an exact tree for dense array contraction."
        )

    def set_state_from(self, other: Any) -> None:
        copy_state: Callable[..., None] = super().set_state_from
        copy_state(other)
        set_order: Callable[..., None] = self.set_surface_order_from_path
        set_order(other.get_ssa_path())

    @classmethod
    def from_path(
        cls,
        inputs: Any,
        output: Any,
        size_dict: Any,
        *,
        path: Any = None,
        ssa_path: Any = None,
        autocomplete: Any = "auto",
        check: Any = False,
        **kwargs: Any,
    ) -> ContractionTreeCompressed:
        """Create a (completed) ``ContractionTreeCompressed`` from the usual
        inputs plus a standard contraction path or 'ssa_path' - you need to
        supply one. This also set the default 'surface' traversal ordering to
        be the initial path.
        """
        if int(path is None) + int(ssa_path is None) != 1:
            raise ValueError(
                "Exactly one of ``path`` or ``ssa_path`` must be supplied."
            )

        if path is not None:
            ssa_path = linear_to_ssa(path)

        result = super().from_path(
            inputs,
            output,
            size_dict,
            ssa_path=ssa_path,
            autocomplete=False,
            check=check,
            **kwargs,
        )

        tree = result
        tree.set_surface_order_from_path(ssa_path)

        if (len(tree.children) < tree.N - 1) and autocomplete:
            if autocomplete == "auto":
                # warn that we are completing
                warnings.warn(
                    "Path was not complete - contracting all remaining. "
                    "You can silence this warning with `autocomplete=True`."
                    "Or produce an incomplete tree with `autocomplete=False`."
                )

            tree.autocomplete(optimize="greedy-compressed")

        return result

    def get_default_order(self) -> str:
        return "surface_order"

    def get_default_objective(self) -> Any:
        if self._default_objective is None:
            self._default_objective = get_score_fn("peak-compressed")
        return self._default_objective

    total_flops: Callable[..., float] = ContractionTree.total_flops_compressed
    total_write: Callable[..., float] = ContractionTree.total_write_compressed
    combo_cost: Callable[..., float] = ContractionTree.combo_cost_compressed
    total_cost: Callable[..., float] = ContractionTree.total_cost_compressed
    max_size: Callable[..., float] = ContractionTree.max_size_compressed
    peak_size: Callable[..., float] = ContractionTree.peak_size_compressed
    contraction_cost: Callable[..., float] = ContractionTree.contraction_cost_compressed
    contraction_width: Callable[..., float] = (
        ContractionTree.contraction_width_compressed
    )

    total_flops_exact = ContractionTree.total_flops
    total_write_exact = ContractionTree.total_write
    combo_cost_exact = ContractionTree.combo_cost
    total_cost_exact = ContractionTree.total_cost
    max_size_exact = ContractionTree.max_size
    peak_size_exact = ContractionTree.peak_size

    def simulated_anneal(
        self,
        minimize: Any = None,
        tfinal: Any = 0.0001,
        tstart: Any = 0.01,
        tsteps: Any = 50,
        numiter: Any = 50,
        seed: Any = None,
        inplace: Any = False,
        progbar: Any = False,
        **kwargs: Any,
    ) -> Any:
        """Perform simulated annealing refinement of this *compressed*
        contraction tree.
        """
        from .windowed import WindowedOptimizer

        tree: Any = self
        if minimize is None:
            minimize = tree.get_default_objective()
        elif isinstance(minimize, str):
            from .cost import get_score_fn

            minimize = get_score_fn(
                minimize if "-compressed" in minimize else minimize + "-compressed"
            )

        wo = WindowedOptimizer(
            tree.inputs,
            tree.output,
            tree.size_dict,
            minimize=minimize,
            ssa_path=tree.get_ssa_path(),
            seed=seed,
        )

        wo.simulated_anneal(
            tfinal=tfinal,
            tstart=tstart,
            tsteps=tsteps,
            numiter=numiter,
            progbar=progbar,
            **kwargs,
        )
        ssa_path = wo.get_ssa_path()

        rtree = tree.__class__.from_path(
            tree.inputs,
            tree.output,
            tree.size_dict,
            ssa_path=ssa_path,
            objective=minimize,
        )

        if inplace:
            tree.set_state_from(rtree)
            rtree = tree

        rtree.reset_contraction_indices()
        return rtree

    simulated_anneal_ = functools.partialmethod(simulated_anneal, inplace=True)
