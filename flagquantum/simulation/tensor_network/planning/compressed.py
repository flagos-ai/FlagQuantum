"""Simulate early and late bond compression during tree traversal.

Derived from ``cotengra/core.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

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
