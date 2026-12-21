"""Cost tracking and objectives for compressed contractions.

Derived from ``cotengra/scoring.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import math
from typing import Any

from .cost import DEFAULT_COMBO_FACTOR, Objective


class CompressedStatsTracker:
    __slots__ = (
        "chi",
        "flops",
        "max_size",
        "peak_size",
        "write",
        "total_size",
        "total_size_post_contract",
        "contracted_size",
        "size_change",
        "flops_change",
    )

    def __init__(self, hg: Any, chi: int | str) -> None:
        if chi == "auto":
            self.chi = max(hg.size_dict.values()) ** 2
        else:
            self.chi = chi

        # local params -> don't depend on history
        self.total_size = 0
        self.total_size_post_contract = 0
        self.contracted_size = 0
        self.size_change = 0
        self.flops_change = 0

        # global params -> depend on history
        self.flops = 0
        self.max_size = 0

        # initial tensors contribute to size
        for i in hg.nodes:
            sz_i = hg.node_size(i)
            self.max_size = max(self.max_size, sz_i)
            self.total_size += sz_i

        self.write = self.peak_size = self.total_size

    def copy(self) -> CompressedStatsTracker:
        new = object.__new__(self.__class__)
        for attr in self.__slots__:
            setattr(new, attr, getattr(self, attr))
        return new

    def update_pre_step(self) -> None:
        self.size_change = 0
        self.flops_change = 0

    def update_pre_compress(self, hg: Any, *nodes: Any) -> None:
        # subtract tensors size and also their neighbors size (since both will
        # change with compression)
        self.size_change -= hg.neighborhood_size(nodes)
        self.flops_change += hg.neighborhood_compress_cost(self.chi, nodes)

    def update_post_compress(self, hg: Any, *nodes: Any) -> None:
        # add new tensors size and also its neighbors (since these will have
        # changed with compression)
        self.size_change += hg.neighborhood_size(nodes)

    def update_pre_contract(self, hg: Any, i: Any, j: Any) -> None:
        # remove pair of tensors from size
        self.size_change -= hg.node_size(i) + hg.node_size(j)
        # add flops of just the contraction
        self.flops_change += hg.contract_pair_cost(i, j)

    def update_post_contract(self, hg: Any, ij: Any) -> None:
        self.contracted_size = hg.node_size(ij)
        self.size_change += self.contracted_size

        # compute here before potential compressions:
        # the peak total size of concurrent intermediates
        self.total_size_post_contract = self.total_size + self.size_change

    def update_post_step(self) -> None:
        self.max_size = max(self.max_size, self.contracted_size)
        self.peak_size = max(self.peak_size, self.total_size_post_contract)
        self.total_size += self.size_change
        self.flops += self.flops_change
        self.write += self.contracted_size

    def update_score(self, other: CompressedStatsTracker) -> None:
        self.flops = other.flops + self.flops_change
        self.write = other.write + self.contracted_size
        self.max_size = max(other.max_size, self.contracted_size)
        self.peak_size = max(other.peak_size, self.total_size_post_contract)

        if self.max_size > self.peak_size:
            raise RuntimeError(f"max_size={self.max_size} > peak_size={self.peak_size}")

    @property
    def combo_score(self) -> float:
        return math.log2(self.flops + DEFAULT_COMBO_FACTOR * self.write + 1)

    @property
    def score(self) -> float:
        raise NotImplementedError

    def describe(self, join: str = " ") -> str:
        flops_log = math.log10(max(1, self.flops))
        combo_log = math.log10(
            max(
                1,
                self.flops + getattr(self, "factor", DEFAULT_COMBO_FACTOR) * self.write,
            )
        )
        size_log = math.log2(max(1, self.max_size))
        peak_log = math.log2(max(1, self.peak_size))
        return join.join(
            (
                f"F={flops_log:.2f}",
                f"C={combo_log:.2f}",
                f"S={size_log:.2f}",
                f"P={peak_log:.2f}",
            )
        )

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}({self.describe(join=', ')})>"


class CompressedStatsTrackerSize(CompressedStatsTracker):
    __slots__ = CompressedStatsTracker.__slots__ + ("secondary_weight",)

    def __init__(self, hg: Any, chi: int | str, secondary_weight: float = 1e-3) -> None:
        self.secondary_weight = secondary_weight
        super().__init__(hg, chi)

    @property
    def score(self) -> float:
        return (
            math.log2(self.max_size) + math.log2(self.flops + 1) * self.secondary_weight
        )


class CompressedStatsTrackerPeak(CompressedStatsTracker):
    __slots__ = CompressedStatsTracker.__slots__ + ("secondary_weight",)

    def __init__(self, hg: Any, chi: int | str, secondary_weight: float = 1e-3) -> None:
        self.secondary_weight = secondary_weight
        super().__init__(hg, chi)

    @property
    def score(self) -> float:
        return (
            math.log2(self.peak_size)
            + math.log2(self.flops + 1) * self.secondary_weight
        )


class CompressedStatsTrackerWrite(CompressedStatsTracker):
    __slots__ = CompressedStatsTracker.__slots__ + ("secondary_weight",)

    def __init__(self, hg: Any, chi: int | str, secondary_weight: float = 1e-3) -> None:
        self.secondary_weight = secondary_weight
        super().__init__(hg, chi)

    @property
    def score(self) -> float:
        return math.log2(self.write) + math.log2(self.flops + 1) * self.secondary_weight


class CompressedStatsTrackerFlops(CompressedStatsTracker):
    __slots__ = CompressedStatsTracker.__slots__ + ("secondary_weight",)

    def __init__(self, hg: Any, chi: int | str, secondary_weight: float = 1e-3) -> None:
        self.secondary_weight = secondary_weight
        super().__init__(hg, chi)

    @property
    def score(self) -> float:
        return (
            math.log10(self.flops + 1)
            + math.log10(self.peak_size) * self.secondary_weight
        )


class CompressedStatsTrackerCombo(CompressedStatsTracker):
    __slots__ = CompressedStatsTracker.__slots__ + ("factor",)

    def __init__(
        self, hg: Any, chi: int | str, factor: float = DEFAULT_COMBO_FACTOR
    ) -> None:
        self.factor = factor
        super().__init__(hg, chi)

    @property
    def score(self) -> float:
        return math.log2(self.flops + self.factor * self.write + 1)


class CompressedObjective(Objective):
    """Mixin for objectives that score based on a compressed contraction."""

    def __init__(self, chi: int | str = "auto", compress_late: bool = False) -> None:
        self.chi = chi
        self.compress_late = compress_late
        super().__init__()

    def get_compressed_stats_tracker(self, hg: Any) -> CompressedStatsTracker:
        """Return a tracker for compressed contraction stats.

        Parameters
        ----------
        hg : Hypergraph
            The hypergraph to track stats for.

        Returns
        -------
        CompressedStatsTracker
            The tracker.
        """
        raise NotImplementedError

    def compute_compressed_stats(self, trial: Any) -> CompressedStatsTracker:
        tree = trial["tree"]
        if self.chi == "auto":
            chi = max(tree.size_dict.values()) ** 2
        else:
            chi = self.chi

        result: CompressedStatsTracker = tree.compressed_contract_stats(
            chi,
            compress_late=self.compress_late,
        )
        return result


class CompressedSizeObjective(CompressedObjective):
    """Objective that scores based on the maximum size intermediate tensor
    during a compressed contraction with maximum bond dimension ``chi``.

    Parameters
    ----------
    chi : int, optional
        Maximum bond dimension to use for the compressed contraction. Default
        is ``"auto"``, which will use the square of the maximum size of any
        input tensor dimension.
    compress_late : bool, optional
        Whether to compress the neighboring tensors just after (early) or just
        before (late) contracting tensors. Default is False, i.e. early.
    secondary_weight : float, optional
        Weighting factor for secondary objectives (flops and write).
        Default is 1e-3.
    """

    __slots__ = ("chi", "compress_late", "secondary_weight")

    def __init__(
        self,
        chi: int | str = "auto",
        compress_late: bool = False,
        secondary_weight: float = 1e-3,
    ) -> None:
        self.secondary_weight = secondary_weight
        super().__init__(chi=chi, compress_late=compress_late)

    def get_compressed_stats_tracker(self, hg: Any) -> CompressedStatsTracker:
        return CompressedStatsTrackerSize(
            hg, self.chi, secondary_weight=self.secondary_weight
        )

    def __call__(self, trial: Any) -> float:
        stats = self.compute_compressed_stats(trial)
        cr = (
            math.log2(stats.max_size)
            + self.secondary_weight * math.log2(stats.flops)
            + self.secondary_weight * math.log2(stats.write)
        )

        # overwrite stats with compressed versions
        trial["size"] = stats.max_size
        trial["flops"] = stats.flops
        trial["write"] = stats.write
        return cr


class CompressedPeakObjective(CompressedObjective):
    """Objective that scores based on the peak total concurrent size of
    intermediate tensors during a compressed contraction with maximum bond
    dimension ``chi``.

    Parameters
    ----------
    chi : int, optional
        Maximum bond dimension to use for the compressed contraction. Default
        is ``"auto"``, which will use the square of the maximum size of any
        input tensor dimension.
    compress_late : bool, optional
        Whether to compress the neighboring tensors just after (early) or just
        before (late) contracting tensors. Default is False, i.e. early.
    secondary_weight : float, optional
        Weighting factor for secondary objectives (flops and write).
        Default is 1e-3.
    """

    __slots__ = ("chi", "compress_late", "secondary_weight")

    def __init__(
        self,
        chi: int | str = "auto",
        compress_late: bool = False,
        secondary_weight: float = 1e-3,
    ) -> None:
        self.secondary_weight = secondary_weight
        super().__init__(chi=chi, compress_late=compress_late)

    def get_compressed_stats_tracker(self, hg: Any) -> CompressedStatsTracker:
        return CompressedStatsTrackerPeak(
            hg, chi=self.chi, secondary_weight=self.secondary_weight
        )

    def __call__(self, trial: Any) -> float:
        stats = self.compute_compressed_stats(trial)
        cr = (
            math.log2(stats.peak_size)
            + self.secondary_weight * math.log2(stats.flops)
            + self.secondary_weight * math.log2(stats.write)
        )

        # overwrite stats with compressed versions
        trial["size"] = stats.peak_size
        trial["flops"] = stats.flops
        trial["write"] = stats.write
        return cr


class CompressedWriteObjective(CompressedObjective):
    """Objective that scores based on the total cumulative size of
    intermediate tensors during a compressed contraction with maximum bond
    dimension ``chi``.

    Parameters
    ----------
    chi : int, optional
        Maximum bond dimension to use for the compressed contraction. Default
        is ``"auto"``, which will use the square of the maximum size of any
        input tensor dimension.
    compress_late : bool, optional
        Whether to compress the neighboring tensors just after (early) or just
        before (late) contracting tensors. Default is False, i.e. early.
    secondary_weight : float, optional
        Weighting factor for secondary objectives (flops and peak size).
        Default is 1e-3.
    """

    __slots__ = ("chi", "compress_late", "secondary_weight")

    def __init__(
        self,
        chi: int | str = "auto",
        compress_late: bool = False,
        secondary_weight: float = 1e-3,
    ) -> None:
        self.secondary_weight = secondary_weight
        super().__init__(chi=chi, compress_late=compress_late)

    def get_compressed_stats_tracker(self, hg: Any) -> CompressedStatsTracker:
        return CompressedStatsTrackerWrite(
            hg, chi=self.chi, secondary_weight=self.secondary_weight
        )

    def __call__(self, trial: Any) -> float:
        stats = self.compute_compressed_stats(trial)
        cr = (
            math.log2(stats.write)
            + self.secondary_weight * math.log2(stats.flops)
            + self.secondary_weight * math.log2(stats.peak_size)
        )

        # overwrite stats with compressed versions
        trial["size"] = stats.write
        trial["flops"] = stats.flops
        trial["write"] = stats.write
        return cr


class CompressedFlopsObjective(CompressedObjective):
    """Objective that scores based on the total contraction flops
    intermediate tensors during a compressed contraction with maximum bond
    dimension ``chi``.

    Parameters
    ----------
    chi : int, optional
        Maximum bond dimension to use for the compressed contraction. Default
        is ``"auto"``, which will use the square of the maximum size of any
        input tensor dimension.
    compress_late : bool, optional
        Whether to compress the neighboring tensors just after (early) or just
        before (late) contracting tensors. Default is False, i.e. early.
    secondary_weight : float, optional
        Weighting factor for secondary objectives (write and peak size).
        Default is 1e-3.
    """

    __slots__ = ("chi", "compress_late", "secondary_weight")

    def __init__(
        self,
        chi: int | str = "auto",
        compress_late: bool = False,
        secondary_weight: float = 1e-3,
    ) -> None:
        self.secondary_weight = secondary_weight
        super().__init__(chi=chi, compress_late=compress_late)

    def get_compressed_stats_tracker(self, hg: Any) -> CompressedStatsTracker:
        return CompressedStatsTrackerFlops(
            hg, chi=self.chi, secondary_weight=self.secondary_weight
        )

    def __call__(self, trial: Any) -> float:
        stats = self.compute_compressed_stats(trial)
        cr = (
            math.log2(stats.flops)
            + self.secondary_weight * math.log2(stats.write)
            + self.secondary_weight * math.log2(stats.peak_size)
        )

        # overwrite stats with compressed versions
        trial["size"] = stats.max_size
        trial["flops"] = stats.flops
        trial["write"] = stats.write
        return cr


class CompressedComboObjective(CompressedObjective):
    __slots__ = ("chi", "compress_late", "factor")

    def __init__(
        self,
        chi: int | str = "auto",
        compress_late: bool = False,
        factor: float = DEFAULT_COMBO_FACTOR,
    ) -> None:
        self.factor = factor
        super().__init__(chi=chi, compress_late=compress_late)

    def get_compressed_stats_tracker(self, hg: Any) -> CompressedStatsTracker:
        return CompressedStatsTrackerCombo(hg, chi=self.chi, factor=self.factor)

    def __call__(self, trial: Any) -> float:
        stats = self.compute_compressed_stats(trial)

        flops = stats.flops
        write = stats.write

        cr = math.log2(flops + self.factor * write)

        # overwrite stats with compressed versions
        trial["size"] = stats.max_size
        trial["flops"] = flops
        trial["write"] = write
        return cr


def compressed_objective(name: str) -> CompressedObjective:
    import re

    match = re.fullmatch(
        r"(max|size|peak|flops|write|combo)-compressed(?:[-:](\d*))?", name
    )
    if not match:
        raise ValueError(f"No score function '{name}' found.")
    which, param = match.groups()
    factories: dict[str, type[CompressedObjective]] = {
        "max": CompressedSizeObjective,
        "size": CompressedSizeObjective,
        "peak": CompressedPeakObjective,
        "write": CompressedWriteObjective,
        "flops": CompressedFlopsObjective,
        "combo": CompressedComboObjective,
    }
    return factories[which](chi=int(param) if param else "auto")
