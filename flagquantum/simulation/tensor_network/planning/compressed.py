"""Simulate early and late bond compression during tree traversal.

Derived from ``cotengra/core.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
import math
from typing import Any

from .compressed_cost import CompressedStatsTracker


class CompressionStats:
    """Compressed cost estimates available on exact and compressed trees."""

    def get_default_chi(self) -> int:
        tree: Any = self
        chi = getattr(tree.get_default_objective(), "chi", "auto")
        return int(max(tree.size_dict.values()) ** 2 if chi == "auto" else chi)

    def get_default_compress_late(self) -> bool:
        tree: Any = self
        return bool(getattr(tree.get_default_objective(), "compress_late", False))

    def compressed_contract_stats(
        self,
        chi: int | None = None,
        order: Any = "surface_order",
        compress_late: bool | None = None,
    ) -> CompressedStatsTracker:
        if chi is None:
            chi = self.get_default_chi()

        if compress_late is None:
            compress_late = self.get_default_compress_late()

        tree: Any = self
        hg = tree.get_hypergraph(accel="auto")

        # conversion between tree nodes <-> hypergraph nodes during contraction
        tree_map = dict(zip(tree.gen_leaves(), range(hg.get_num_nodes()), strict=True))

        tracker = CompressedStatsTracker(hg, chi)

        for p, left, r in tree.traverse(order):
            li = tree_map[left]
            ri = tree_map[r]

            tracker.update_pre_step()

            if compress_late:
                tracker.update_pre_compress(hg, li, ri)
                # compress just before we contract tensors
                hg.compress(chi=chi, edges=hg.get_node(li))
                hg.compress(chi=chi, edges=hg.get_node(ri))
                tracker.update_post_compress(hg, li, ri)

            tracker.update_pre_contract(hg, li, ri)
            pi = tree_map[p] = hg.contract(li, ri)
            tracker.update_post_contract(hg, pi)

            if not compress_late:
                # compress as soon as we can after contracting tensors
                tracker.update_pre_compress(hg, pi)
                hg.compress(chi=chi, edges=hg.get_node(pi))
                tracker.update_post_compress(hg, pi)

            tracker.update_post_step()

        return tracker

    def total_flops_compressed(
        self,
        chi: int | None = None,
        order: Any = "surface_order",
        compress_late: bool | None = None,
        dtype: Any = None,
        log: float | None = None,
    ) -> float:
        """Estimate the total flops for a compressed contraction of this tree
        with maximum bond size ``chi``. This includes basic estimates of the
        ops to perform contractions, QRs and SVDs.
        """
        if dtype is not None:
            raise ValueError(
                "Can only estimate cost in terms of " "number of abstract scalar ops."
            )

        flops: float = self.compressed_contract_stats(
            chi=chi,
            order=order,
            compress_late=compress_late,
        ).flops

        if log is not None:
            flops = math.log(flops, log)

        return flops

    contraction_cost_compressed = total_flops_compressed

    def total_write_compressed(
        self,
        chi: int | None = None,
        order: Any = "surface_order",
        compress_late: bool | None = None,
        log: float | None = None,
    ) -> float:
        """Compute the total size of all intermediate tensors when a
        compressed contraction is performed with maximum bond size ``chi``,
        ordered by ``order``. This is relevant maybe for time complexity and
        e.g. autodiff space complexity (since every intermediate is kept).
        """
        write: float = self.compressed_contract_stats(
            chi=chi,
            order=order,
            compress_late=compress_late,
        ).write

        if log is not None:
            write = math.log(write, log)

        return write

    def combo_cost_compressed(
        self,
        chi: int | None = None,
        order: Any = "surface_order",
        compress_late: bool | None = None,
        factor: Any = None,
        log: float | None = None,
    ) -> float:
        if factor is None:
            tree: Any = self
            factor = tree.get_default_combo_factor()

        stats = self.compressed_contract_stats(chi, order, compress_late)
        combo: float = stats.flops + factor * stats.write
        return math.log(combo, log) if log is not None else combo

    total_cost_compressed = combo_cost_compressed

    def max_size_compressed(
        self,
        chi: int | None = None,
        order: Any = "surface_order",
        compress_late: bool | None = None,
        log: float | None = None,
    ) -> float:
        """Compute the maximum sized tensor produced when a compressed
        contraction is performed with maximum bond size ``chi``, ordered by
        ``order``. This is close to the ideal space complexity if only
        tensors that are being directly operated on are kept in memory.
        """
        size: float = self.compressed_contract_stats(
            chi=chi,
            order=order,
            compress_late=compress_late,
        ).max_size

        if log is not None:
            size = math.log(size, log)

        return size

    def peak_size_compressed(
        self,
        chi: int | None = None,
        order: Any = "surface_order",
        compress_late: bool | None = None,
        accel: Any = "auto",
        log: float | None = None,
    ) -> float:
        """Compute the peak size of combined intermediate tensors when a
        compressed contraction is performed with maximum bond size ``chi``,
        ordered by ``order``. This is the practical space complexity if one is
        not swapping intermediates in and out of memory.
        """
        peak: float = self.compressed_contract_stats(
            chi=chi,
            order=order,
            compress_late=compress_late,
        ).peak_size

        if log is not None:
            peak = math.log(peak, log)

        return peak

    def contraction_width_compressed(
        self,
        chi: int | None = None,
        order: Any = "surface_order",
        compress_late: bool | None = None,
        log: float | None = 2,
    ) -> float:
        """Compute log2 of the maximum sized tensor produced when a compressed
        contraction is performed with maximum bond size ``chi``, ordered by
        ``order``.
        """
        return self.max_size_compressed(chi, order, compress_late, log=log)

    def compressed_reconfigure(
        self,
        minimize: Any = None,
        order_only: Any = False,
        max_nodes: Any = "auto",
        max_time: Any = None,
        local_score: Any = None,
        exploration_power: Any = 0,
        best_score: Any = None,
        progbar: Any = False,
        inplace: Any = False,
    ) -> Any:
        """Reconfigure this tree according to ``peak_size_compressed``.

        Parameters
        ----------
        chi : int
            The maximum bond dimension to consider.
        order_only : bool, optional
            Whether to only consider the ordering of the current tree
            contractions, or all possible contractions, starting with the
            current.
        max_nodes : int, optional
            Set the maximum number of contraction steps to consider.
        max_time : float, optional
            Set the maximum time to spend on the search.
        local_score : callable, optional
            A function that assigns a score to a potential contraction, with a
            lower score giving more priority to explore that contraction
            earlier. It should have signature::

                local_score(step, new_score, dsize, new_size)

            where ``step`` is the number of steps so far, ``new_score`` is the
            score of the contraction so far, ``dsize`` is the change in memory
            by the current step, and ``new_size`` is the new memory size after
            contraction.
        exploration_power : float, optional
            If not ``0.0``, the inverse power to which the step is raised in
            the default local score function. Higher values favor exploring
            more promising branches early on - at the cost of increased memory.
            Ignored if ``local_score`` is supplied.
        best_score : float, optional
            Manually specify an upper bound for best score found so far.
        progbar : bool, optional
            If ``True``, display a progress bar.
        inplace : bool, optional
            Whether to perform the reconfiguration inplace on this tree.

        Returns
        -------
        ContractionTree
        """
        from .branchbound import (
            CompressedExhaustive,
        )

        tree: Any = self
        if minimize is None:
            minimize = tree.get_default_objective()
        elif isinstance(minimize, str):
            from .cost import get_score_fn

            minimize = get_score_fn(
                minimize if "-compressed" in minimize else minimize + "-compressed"
            )

        if max_nodes == "auto":
            if max_time is None:
                max_nodes = max(10_000, tree.N**2)
            else:
                max_nodes = float("inf")

        opt = CompressedExhaustive(
            minimize=minimize,
            local_score=local_score,
            max_nodes=max_nodes,
            max_time=max_time,
            exploration_power=exploration_power,
            best_score=best_score,
            progbar=progbar,
        )
        opt.setup(tree.inputs, tree.output, tree.size_dict)
        opt.explore_path(tree.get_path_surface(), restrict=order_only)

        opt.run(tree.inputs, tree.output, tree.size_dict)
        ssa_path = opt.ssa_path
        if ssa_path is None:
            # A bounded search may finish before a complete candidate survives.
            return tree if inplace else tree.copy()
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

    compressed_reconfigure_ = functools.partialmethod(
        compressed_reconfigure, inplace=True
    )

    def windowed_reconfigure(
        self,
        minimize: Any = None,
        order_only: Any = False,
        window_size: Any = 20,
        max_iterations: Any = 100,
        max_window_tries: Any = 1000,
        score_temperature: Any = 0.0,
        queue_temperature: Any = 1.0,
        scorer: Any = None,
        queue_scorer: Any = None,
        seed: Any = None,
        inplace: Any = False,
        progbar: Any = False,
        **kwargs: Any,
    ) -> Any:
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

        wo.refine(
            window_size=window_size,
            max_iterations=max_iterations,
            order_only=order_only,
            max_window_tries=max_window_tries,
            score_temperature=score_temperature,
            queue_temperature=queue_temperature,
            scorer=scorer,
            queue_scorer=queue_scorer,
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

    windowed_reconfigure_ = functools.partialmethod(windowed_reconfigure, inplace=True)
