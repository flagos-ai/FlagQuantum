"""Contraction-leg arithmetic and cost accounting.

Derived from ``cotengra/pathfinders/path_basic.py``,
``cotengra/slicer.py``, ``cotengra/scoring.py``, and ``cotengra/utils.py`` in
cotengra 0.8.3, Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed
under Apache-2.0. Modifications: reduced to FlagQuantum's planning types,
adapted to its package layout and type annotations, and split into focused
arithmetic, cost-accounting, and slice-objective helpers. See
``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import collections
import functools
import math
import re
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any, Protocol

DEFAULT_COMBO_FACTOR = 64
DEFAULT_SECONDARY_WEIGHT = 1e-3


class MaxCounter:
    """Track the maximum of a multiset under insertions and removals."""

    __slots__ = ("_counts", "_maximum")

    def __init__(self, values: Iterable[int] | None = None) -> None:
        self._counts = collections.Counter(values)
        self._maximum = -float("inf") if values is None else max(self._counts)

    def copy(self) -> MaxCounter:
        new = object.__new__(MaxCounter)
        new._maximum = self._maximum
        new._counts = self._counts.copy()
        return new

    def add(self, value: int) -> None:
        self._counts[value] += 1
        self._maximum = max(self._maximum, value)

    def discard(self, value: int) -> None:
        count = self._counts[value]
        if count <= 1:
            del self._counts[value]
            if value == self._maximum:
                try:
                    self._maximum = max(self._counts)
                except ValueError:
                    self._maximum = -float("inf")
        else:
            self._counts[value] = count - 1

    def max(self) -> int | float:
        return self._maximum


def is_simplifiable(
    legs: Sequence[tuple[int, int]],
    appearances: Sequence[int],
) -> bool:
    """Check for a repeated or single-term reduced index."""

    previous = None
    for index, count in legs:
        if index == previous or count == appearances[index]:
            return True
        previous = index
    return False


def compute_simplified(
    legs: Sequence[tuple[int, int]],
    appearances: Sequence[int],
) -> list[tuple[int, int]]:
    """Apply diagonal and trace/reduction simplifications to one term."""

    if not legs:
        return []

    new_legs: list[tuple[int, int]] = []
    current_index, current_count = legs[0]
    for index, count in legs[1:]:
        if index == current_index:
            current_count += count
        else:
            if current_count != appearances[current_index]:
                new_legs.append((current_index, current_count))
            current_index, current_count = index, count

    if current_count != appearances[current_index]:
        new_legs.append((current_index, current_count))
    return new_legs


def compute_contracted(
    left_legs: Sequence[tuple[int, int]],
    right_legs: Sequence[tuple[int, int]],
    appearances: Sequence[int],
) -> list[tuple[int, int]]:
    """Compute the effective output legs of a pairwise contraction."""

    left_pos = 0
    right_pos = 0
    left_len = len(left_legs)
    right_len = len(right_legs)
    new_legs: list[tuple[int, int]] = []

    while True:
        if left_pos == left_len:
            new_legs.extend(right_legs[right_pos:])
            break
        if right_pos == right_len:
            new_legs.extend(left_legs[left_pos:])
            break

        left_index, left_count = left_legs[left_pos]
        right_index, right_count = right_legs[right_pos]
        if left_index < right_index:
            new_legs.append((left_index, left_count))
            left_pos += 1
        elif left_index > right_index:
            new_legs.append((right_index, right_count))
            right_pos += 1
        else:
            joined_count = left_count + right_count
            if joined_count != appearances[left_index]:
                new_legs.append((left_index, joined_count))
            left_pos += 1
            right_pos += 1

    return new_legs


def compute_size(
    legs: Sequence[tuple[int, int]],
    sizes: Sequence[int],
) -> int:
    size = 1
    for index, _ in legs:
        size *= sizes[index]
    return size


def compute_flops(
    left_legs: Sequence[tuple[int, int]],
    right_legs: Sequence[tuple[int, int]],
    sizes: Sequence[int],
) -> int:
    seen = set()
    flops = 1
    for index, _ in left_legs:
        seen.add(index)
        flops *= sizes[index]
    for index, _ in right_legs:
        if index not in seen:
            flops *= sizes[index]
    return flops


def compute_size_by_dict(
    labels: Iterable[Hashable],
    size_dict: Mapping[Hashable, int],
) -> int:
    size = 1
    for label in labels:
        size *= size_dict[label]
    return size


class ContractionCosts:
    """Incrementally updated costs for slicing one contraction tree."""

    __slots__ = (
        "size_dict",
        "contractions",
        "nslices",
        "original_flops",
        "_flops",
        "_sizes",
        "_flop_reductions",
        "_write_reductions",
        "_where",
    )

    def __init__(
        self,
        contractions: Iterable[tuple[set[Hashable], set[Hashable], int, int]],
        size_dict: Mapping[Hashable, int],
        nslices: int = 1,
        original_flops: int | None = None,
    ) -> None:
        self.size_dict = dict(size_dict)
        self.contractions = list(contractions)
        self._flops = 0
        self._sizes = MaxCounter()
        self._flop_reductions: collections.defaultdict[Hashable, int] = (
            collections.defaultdict(lambda: 0)
        )
        self._write_reductions: collections.defaultdict[Hashable, int] = (
            collections.defaultdict(lambda: 0)
        )
        self._where: collections.defaultdict[Hashable, set[int]] = (
            collections.defaultdict(set)
        )

        for position, contraction in enumerate(self.contractions):
            involved, legs, size, flops = contraction
            self._flops += flops
            self._sizes.add(size)
            for index in involved:
                dim = self.size_dict[index]
                self._flop_reductions[index] += flops - flops // dim
                self._where[index].add(position)
                if index in legs:
                    self._write_reductions[index] += size - size // dim

        self.nslices = nslices
        self.original_flops = self._flops if original_flops is None else original_flops

    @classmethod
    def from_contraction_tree(
        cls, contraction_tree: Any, **kwargs: Any
    ) -> ContractionCosts:
        """Compute costs from the internal nodes of a native tree."""
        return cls(
            contraction_tree.contraction_cost_rows(),
            contraction_tree.size_dict,
            **kwargs,
        )

    @classmethod
    def from_info(cls, info: Any, **kwargs: Any) -> ContractionCosts:
        """Compute costs from opt_einsum PathInfo metadata only."""
        from .tree import ContractionTree

        return cls.from_contraction_tree(ContractionTree.from_info(info), **kwargs)

    def __repr__(self) -> str:
        return (
            f"<ContractionCosts(flops={self.total_flops:.3e}, size={self.size:.3e}, "
            f"nslices={self.nslices:.3e}, overhead={self.overhead:.3f})>"
        )

    @property
    def flops(self) -> int:
        return self._flops

    @property
    def size(self) -> int | float:
        return self._sizes.max()

    @property
    def total_flops(self) -> int:
        return self.nslices * self._flops

    @property
    def overhead(self) -> float:
        return self.total_flops / self.original_flops

    @property
    def flop_reductions(self) -> Mapping[Hashable, int]:
        return self._flop_reductions

    @property
    def write_reductions(self) -> Mapping[Hashable, int]:
        return self._write_reductions

    def copy(self) -> ContractionCosts:
        new = object.__new__(ContractionCosts)
        new.size_dict = self.size_dict.copy()
        new.contractions = self.contractions.copy()
        new.nslices = self.nslices
        new.original_flops = self.original_flops
        new._flops = self._flops
        new._sizes = self._sizes.copy()
        new._flop_reductions = self._flop_reductions.copy()
        new._write_reductions = self._write_reductions.copy()
        new._where = self._where.copy()
        return new

    def remove(self, index: Hashable, inplace: bool = False) -> ContractionCosts:
        costs = self if inplace else self.copy()
        dim = costs.size_dict[index]
        costs.nslices *= dim

        for position in costs._where.pop(index):
            old_involved, old_legs, old_size, old_flops = costs.contractions[position]
            new_flops = old_flops // dim
            costs._flops += new_flops - old_flops
            new_involved = old_involved.copy()
            new_involved.discard(index)

            for other_index in new_involved:
                other_dim = costs.size_dict[other_index]
                old_reduction = old_flops - old_flops // other_dim
                new_reduction = old_reduction // dim
                costs._flop_reductions[other_index] += new_reduction - old_reduction

            if index in old_legs:
                new_size = old_size // dim
                costs._sizes.discard(old_size)
                costs._sizes.add(new_size)
                new_legs = old_legs.copy()
                new_legs.discard(index)

                for other_index in new_legs:
                    other_dim = costs.size_dict[other_index]
                    old_reduction = old_size - old_size // other_dim
                    new_reduction = old_reduction // dim
                    costs._write_reductions[other_index] -= (
                        old_reduction - new_reduction
                    )
            else:
                new_size = old_size
                new_legs = old_legs

            costs.contractions[position] = (
                new_involved,
                new_legs,
                new_size,
                new_flops,
            )

        del costs.size_dict[index]
        del costs._flop_reductions[index]
        del costs._write_reductions[index]
        return costs

    def to_dict(self) -> dict[str, int | float]:
        return {
            "flops": self.flops,
            "size": self.size,
            "nslices": self.nslices,
            "total_flops": self.total_flops,
            "overhead": self.overhead,
        }


class _SliceObjective:
    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        raise NotImplementedError


class _FlopsObjective(_SliceObjective):
    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        return math.log(
            costs._flop_reductions[index]
            + costs._write_reductions[index] * DEFAULT_SECONDARY_WEIGHT
            + 1
        )


class _WriteObjective(_SliceObjective):
    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        return math.log(
            costs._flop_reductions[index] * DEFAULT_SECONDARY_WEIGHT
            + costs._write_reductions[index]
            + 1
        )


class _SizeObjective(_SliceObjective):
    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        return math.log(
            costs._flop_reductions[index] * DEFAULT_SECONDARY_WEIGHT
            + costs._write_reductions[index]
            + 1
        )


class _ComboObjective(_SliceObjective):
    def __init__(self, factor: int | float) -> None:
        self.factor = factor

    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        return math.log(
            costs._flop_reductions[index]
            + costs._write_reductions[index] * self.factor
            + 1
        )


class _LimitObjective(_SliceObjective):
    def __init__(self, factor: int | float) -> None:
        self.factor = factor

    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        # cotengra's LimitObjective uses the same slice-index heuristic as
        # ComboObjective; its different cost semantics apply during path
        # optimization, which is outside the greedy slicing surface.
        return math.log(
            costs._flop_reductions[index]
            + costs._write_reductions[index] * self.factor
            + 1
        )


_SLICE_OBJECTIVE_RE = re.compile(r"(flops|size|write|combo|limit)([-:](\d*\.?\d*))?")


def get_slice_objective(minimize: str | Any) -> Any:
    """Resolve the slicing score function used by cotengra 0.8.3."""

    if not isinstance(minimize, str):
        if callable(minimize):
            return minimize
        raise TypeError("minimize must be a valid string or callable.")

    match = _SLICE_OBJECTIVE_RE.fullmatch(minimize)
    if match is None:
        raise ValueError(f"No score function '{minimize}' found.")

    which, _, param = match.groups()
    if which == "flops":
        return _FlopsObjective()
    if which == "write":
        return _WriteObjective()
    if which == "size":
        return _SizeObjective()

    if not param:
        factor: int | float = DEFAULT_COMBO_FACTOR
    elif param.isdigit():
        factor = int(param)
    else:
        factor = float(param)

    if which == "combo":
        return _ComboObjective(factor)
    if which == "limit":
        return _LimitObjective(factor)

    raise ValueError(f"No score function '{minimize}' found.")


class Objective:
    """Base mixin for cotengra-compatible trial objectives."""

    __slots__ = ()

    def __call__(self, trial: dict[str, Any]) -> float:
        raise NotImplementedError

    def __repr__(self) -> str:
        params = {key: getattr(self, key) for key in getattr(self, "__slots__", ())}
        return (
            f"{self.__class__.__name__}("
            + ", ".join(f"{key}={value}" for key, value in params.items())
            + ")"
        )

    def __hash__(self) -> int:
        return hash(repr(self))


def ensure_basic_quantities_are_computed(
    trial: dict[str, Any],
) -> None:
    if not all(quantity in trial for quantity in ("flops", "write", "size")):
        stats = trial["tree"].contract_stats()
        if isinstance(stats, Mapping):
            flops = stats["flops"]
            write = stats["write"]
            size = stats["size"]
        else:
            flops = stats.flops
            write = stats.write
            size = stats.size

        if "flops" not in trial:
            trial["flops"] = flops
        if "write" not in trial:
            trial["write"] = write
        if "size" not in trial:
            trial["size"] = size


class _NodeCosts(Protocol):
    def get_flops(self, node: int) -> int: ...
    def get_size(self, node: int) -> int: ...


class ExactObjective(Objective):
    """Mixin for scoring complete contraction-tree trials."""

    __slots__ = ()

    def cost_local_tree_node(
        self,
        tree: _NodeCosts,
        node: int,
    ) -> int | float:
        raise NotImplementedError

    def score_local(self, **kwargs: Any) -> float:
        raise NotImplementedError

    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        raise NotImplementedError

    def get_dynamic_programming_minimize(self) -> str:
        raise NotImplementedError


class FlopsObjective(ExactObjective):
    """Score a trial by flops with small write and size tie-breakers."""

    __slots__ = ("secondary_weight",)

    def __init__(self, secondary_weight: float = DEFAULT_SECONDARY_WEIGHT) -> None:
        self.secondary_weight = secondary_weight

    def cost_local_tree_node(self, tree: _NodeCosts, node: int) -> int:
        return tree.get_flops(node)

    def score_local(self, **kwargs: Any) -> float:
        flops = kwargs["flops"]
        try:
            flops = sum(flops)
        except TypeError:
            pass
        return math.log2(flops)

    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        return math.log(
            costs._flop_reductions[index]
            + costs._write_reductions[index] * self.secondary_weight
            + 1
        )

    def get_dynamic_programming_minimize(self) -> str:
        return "flops"

    def __call__(self, trial: dict[str, Any]) -> float:
        ensure_basic_quantities_are_computed(trial)
        return (
            math.log2(trial["flops"])
            + self.secondary_weight * math.log2(trial["write"])
            + self.secondary_weight * math.log2(trial["size"])
        )


class WriteObjective(ExactObjective):
    """Score a trial by total write with small flops and size tie-breakers."""

    __slots__ = ("secondary_weight",)

    def __init__(self, secondary_weight: float = DEFAULT_SECONDARY_WEIGHT) -> None:
        self.secondary_weight = secondary_weight

    def cost_local_tree_node(self, tree: _NodeCosts, node: int) -> int:
        return tree.get_size(node)

    def score_local(self, **kwargs: Any) -> float:
        size = kwargs["size"]
        try:
            size = sum(size)
        except TypeError:
            pass
        return math.log2(size)

    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        return math.log(
            costs._flop_reductions[index] * self.secondary_weight
            + costs._write_reductions[index]
            + 1
        )

    def get_dynamic_programming_minimize(self) -> str:
        return "write"

    def __call__(self, trial: dict[str, Any]) -> float:
        ensure_basic_quantities_are_computed(trial)
        return (
            self.secondary_weight * math.log2(trial["flops"])
            + math.log2(trial["write"])
            + self.secondary_weight * math.log2(trial["size"])
        )


class SizeObjective(ExactObjective):
    """Score a trial by maximum intermediate size."""

    __slots__ = ("secondary_weight",)

    def __init__(self, secondary_weight: float = DEFAULT_SECONDARY_WEIGHT) -> None:
        self.secondary_weight = secondary_weight

    def cost_local_tree_node(self, tree: _NodeCosts, node: int) -> int:
        return tree.get_size(node)

    def score_local(self, **kwargs: Any) -> float:
        size = kwargs["size"]
        try:
            size = max(size)
        except TypeError:
            pass
        return math.log2(size)

    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        return math.log(
            costs._flop_reductions[index] * self.secondary_weight
            + costs._write_reductions[index]
            + 1
        )

    def get_dynamic_programming_minimize(self) -> str:
        return "size"

    def __call__(self, trial: dict[str, Any]) -> float:
        ensure_basic_quantities_are_computed(trial)
        return (
            self.secondary_weight * math.log2(trial["flops"])
            + self.secondary_weight * math.log2(trial["write"])
            + math.log2(trial["size"])
        )


class ComboObjective(ExactObjective):
    """Score a trial by ``log2(flops + factor * write)``."""

    __slots__ = ("factor",)

    def __init__(
        self,
        factor: int | float = DEFAULT_COMBO_FACTOR,
    ) -> None:
        self.factor = factor

    def cost_local_tree_node(self, tree: _NodeCosts, node: int) -> int | float:
        return tree.get_flops(node) + self.factor * tree.get_size(node)

    def score_local(self, **kwargs: Any) -> float:
        flops = kwargs["flops"]
        try:
            flops = sum(flops)
        except TypeError:
            flops = ()
        try:
            flops = sum(flops)
        except TypeError:
            pass
        size = kwargs["size"]
        try:
            size = sum(size)
        except TypeError:
            pass
        return math.log2(flops + self.factor * size)

    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        return math.log(
            costs._flop_reductions[index]
            + costs._write_reductions[index] * self.factor
            + 1
        )

    def get_dynamic_programming_minimize(self) -> str:
        return f"combo-{self.factor}"

    def __call__(self, trial: dict[str, Any]) -> float:
        ensure_basic_quantities_are_computed(trial)
        return math.log2(trial["flops"] + self.factor * trial["write"])


class LimitObjective(ExactObjective):
    """Score a trial by per-node ``max(flops, factor * write)`` costs."""

    def __init__(
        self,
        factor: int | float = DEFAULT_COMBO_FACTOR,
    ) -> None:
        self.factor = factor

    def cost_local_tree_node(self, tree: _NodeCosts, node: int) -> int | float:
        return max(
            tree.get_flops(node),
            self.factor * tree.get_size(node),
        )

    def score_local(self, **kwargs: Any) -> float:
        flops = kwargs["flops"]
        size = kwargs["size"]
        try:
            return math.log2(
                sum(
                    max(flop, self.factor * write)
                    for flop, write in zip(flops, size, strict=False)
                )
            )
        except TypeError:
            return math.log2(max(flops, self.factor * size))

    def score_slice_index(
        self,
        costs: ContractionCosts,
        index: Hashable,
    ) -> float:
        return math.log(
            costs._flop_reductions[index]
            + costs._write_reductions[index] * self.factor
            + 1
        )

    def get_dynamic_programming_minimize(self) -> str:
        return f"limit-{self.factor}"

    def __call__(self, trial: dict[str, Any]) -> float:
        tree = trial["tree"]
        return math.log2(tree.combo_cost(factor=self.factor, combine=max))


score_matcher = re.compile(
    r"(flops|size|write|combo|limit|(?:flops|size|max|peak|write|combo)-compressed)"
    r"([-:](\d*\.?\d*))?"
)


def parse_minimize(minimize: str) -> tuple[str, str | None]:
    match = score_matcher.fullmatch(minimize)
    if match is None:
        raise ValueError(f"No score function '{minimize}' found.")
    return match[1], match[3]


@functools.lru_cache(maxsize=128)
def _get_score_fn_str_cached(minimize: str) -> Objective:
    which, param = parse_minimize(minimize)
    if which.endswith("-compressed"):
        from .compressed_cost import compressed_objective

        return compressed_objective(minimize)
    if which == "flops":
        return FlopsObjective()
    if which == "write":
        return WriteObjective()
    if which == "size":
        return SizeObjective()

    if not param:
        factor: int | float = DEFAULT_COMBO_FACTOR
    elif param.isdigit():
        factor = int(param)
    else:
        factor = float(param)

    if which == "combo":
        return ComboObjective(factor=factor)
    if which == "limit":
        return LimitObjective(factor=factor)

    raise ValueError(f"No score function '{minimize}' found.")


def get_score_fn(minimize: str | Any) -> Any:
    """Resolve cotengra-compatible exact and compressed trial objectives."""

    if isinstance(minimize, str):
        return _get_score_fn_str_cached(minimize)
    if callable(minimize):
        return minimize
    raise TypeError("minimize must be a valid string or callable.")
