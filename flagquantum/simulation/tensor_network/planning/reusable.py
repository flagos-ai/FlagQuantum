"""Reusable native optimizers for label-only contraction problems.

Derived from ``cotengra/reusable.py``, ``cotengra/hyperoptimizers/hyper.py``
and ``cotengra/pathfinders/path_basic.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: locked JSON records, label rebinding, per-thread optimizer state
and optimizer-specific cleanup. See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from threading import local
from typing import Any, ClassVar, Literal

from .cache import _digest, _json, _PlanCache
from .compressed_tree import ContractionTreeCompressed
from .cost import Objective, get_score_fn
from .graph import ContractionProblem
from .greedy import DEFAULT_MAX_NEIGHBORS, PathOptimizer
from .hashing import hash_contraction, options_hash, sortedtuple
from .hyper import HyperCompressedOptimizer, HyperOptimizer
from .multi import ContractionTreeMulti
from .multi_cost import MultiObjectiveUniform
from .multi_optimizer import HyperMultiOptimizer
from .parallel import copy_search_options, get_n_workers
from .search import RandomGreedyOptimizer
from .tree import ContractionTree

Overwrite = bool | Literal["improved"]
Inputs = Sequence[Sequence[Hashable]]
Sizes = Mapping[Hashable, int]


def _validate(overwrite: Overwrite) -> None:
    if type(overwrite) is not bool and overwrite != "improved":
        raise ValueError("overwrite must be False, True or 'improved'")


class ReusableOptimizer(PathOptimizer):
    """Keep path records independent of runtime tree objects and worker state."""

    optimizer: Callable[..., Any]
    tree_type: type[ContractionTree] = ContractionTree
    defaults: ClassVar[dict[str, Any]] = {}
    relevant: tuple[tuple[str, Any], ...] = ()
    family: str

    def __init__(
        self,
        *,
        directory: str | Path | bool | None = None,
        cache_only: bool = False,
        overwrite: Overwrite = False,
        hash_method: str = "native",
        directory_split: bool | Literal["auto"] = "auto",
        **options: Any,
    ) -> None:
        _validate(overwrite)
        if cache_only and overwrite:
            raise ValueError("cache_only and overwrite are mutually exclusive")
        if hash_method not in ("native", "a", "b"):
            raise ValueError(f"Unknown hash method: {hash_method}")
        self._hash_method = hash_method
        self._supplied = dict(options)
        self._options = deepcopy(self.defaults)
        self._options.update(copy_search_options(options))
        self._local = local()
        self.cache_only = cache_only
        self.overwrite = overwrite
        if directory is True:
            directory = Path("ctg_cache") / (
                "opts" + self.auto_hash_path_relevant_opts()
            )
        elif directory is False:
            directory = None
        if directory_split == "auto":
            directory_split = not (
                directory is not None and any(Path(directory).glob("?" * 64 + ".json"))
            )
        if type(directory_split) is not bool:
            raise ValueError("directory_split must be True, False or 'auto'")
        self.directory_split = directory_split
        self._key_options = dict(self._options)
        pool = self._key_options.get("parallel")
        if hasattr(pool, "submit"):
            self._key_options["parallel"] = {
                "executor": f"{type(pool).__module__}.{type(pool).__qualname__}",
                "workers": get_n_workers(pool),
            }
        if isinstance(self._key_options.get("minimize"), Objective):
            self._key_options["minimize"] = repr(self._options["minimize"])
        owner = _digest(_json((self.family, hash_method, self._key_options)))
        self._cache = _PlanCache(directory, split=directory_split, owner=owner)

    @property
    def last_opt(self) -> Any:
        return getattr(self._local, "optimizer", None)

    @property
    def cache_hit(self) -> bool:
        return bool(getattr(self._local, "hit", False))

    @property
    def minimize(self) -> Any:
        return getattr(
            self.last_opt, "minimize", self._options.get("minimize", "flops")
        )

    def auto_hash_path_relevant_opts(self) -> str:
        return options_hash(self._supplied, self.relevant)

    def _geometry(
        self, problem: ContractionProblem
    ) -> tuple[Any, tuple[Hashable, ...]]:
        inputs, output, sizes = problem.cotengra_args()
        labels = tuple(dict.fromkeys(ix for term in inputs for ix in term))
        if self._hash_method == "native":
            # Keep the existing native v1 keys, including output order.
            ids = {ix: i for i, ix in enumerate(labels)}
            return (
                self.family,
                [[ids[ix] for ix in term] for term in inputs],
                [ids[ix] for ix in output],
                [sizes[ix] for ix in labels],
                self._key_options,
            ), labels
        digest = hash_contraction(inputs, output, sizes, self._hash_method)
        labels = sortedtuple(labels)
        if self._hash_method == "b":
            # Preserve the mapping from edge incidence to dimensions, which
            # the public upstream hash alone does not distinguish.
            incidence: dict[Hashable, list[int]] = {ix: [] for ix in labels}
            for i, term in enumerate((output, *inputs), -1):
                for ix in term:
                    incidence[ix].append(i)
            labels = tuple(sorted(labels, key=lambda ix: (incidence[ix], sizes[ix])))
        return (
            self.family,
            self._hash_method,
            digest,
            [sizes[ix] for ix in labels],
            self._key_options,
        ), labels

    def hash_query(
        self, inputs: Inputs, output: Sequence[Hashable], size_dict: Sizes
    ) -> tuple[str | tuple[str, str], bool]:
        problem = ContractionProblem(inputs, output, size_dict)
        identity, _ = self._geometry(problem)
        digest = (
            _digest(_json(identity)) if self._hash_method == "native" else identity[2]
        )
        return (
            (digest[:2], digest[2:]) if self.directory_split else digest
        ), not self._cache.contains(identity)

    def _access(
        self,
        problem: ContractionProblem,
        overwrite: Overwrite,
        supplied: ContractionTree | None = None,
    ) -> ContractionTree:
        identity, labels = self._geometry(problem)
        ids = {ix: i for i, ix in enumerate(labels)}

        def create() -> dict[str, Any]:
            tree = supplied
            if tree is None:
                opt = self.optimizer(**copy_search_options(self._options))
                tree = opt.search(*problem.cotengra_args())
                self._local.optimizer = opt
            assert tree is not None
            if self.tree_type is ContractionTreeCompressed and tree.sliced_inds:
                raise ValueError("Cannot store sliced compressed trees")
            return dict(
                path=tree.get_path(),
                cuts=[ids[ix] for ix in tree.sliced_inds],
                projects=[si.project for si in tree.sliced_inds.values()],
            )

        def restore(record: dict[str, Any]) -> ContractionTree:
            cuts = record["cuts"]
            if self.tree_type is ContractionTreeMulti:
                return ContractionTreeMulti.from_path(
                    *problem.cotengra_args(),
                    path=tuple(map(tuple, record["path"])),
                    autocomplete=False,
                    objective=self.minimize,
                    sliced_inds=[labels[i] for i in cuts],
                )
            tree = self.tree_type.from_path(
                *problem.cotengra_args(),
                path=tuple(map(tuple, record["path"])),
                autocomplete=False,
                objective=get_score_fn(self.minimize),
            )
            for i, project in zip(
                cuts, record.get("projects", [None] * len(cuts)), strict=True
            ):
                tree.remove_ind_(labels[i], project=project)
            return tree

        def score(tree: ContractionTree) -> float:
            return float(tree.get_score())

        result, self._local.hit = self._cache.get(
            identity,
            create,
            restore,
            cache_only=self.cache_only and supplied is None,
            overwrite=overwrite is True,
            score=score if overwrite == "improved" else None,
        )
        return result

    def update_from_tree(
        self, tree: ContractionTree, overwrite: Overwrite = "improved"
    ) -> None:
        _validate(overwrite)
        if not tree.is_complete():
            raise ValueError("Cannot cache an incomplete tree")
        self._access(
            ContractionProblem(tree.inputs, tree.output, tree.size_dict),
            overwrite,
            tree,
        )

    def cleanup(self) -> None:
        self._cache.cleanup()
        self._local = local()

    def search(
        self, inputs: Inputs, output: Sequence[Hashable], size_dict: Sizes
    ) -> ContractionTree:
        return self._access(
            ContractionProblem(inputs, output, size_dict), self.overwrite
        )

    def __call__(
        self,
        inputs: Inputs,
        output: Sequence[Hashable],
        size_dict: Sizes,
        memory_limit: Any = None,
    ) -> tuple[tuple[int, int], ...]:
        return self.search(inputs, output, size_dict).get_path()


class ReusableHyperOptimizer(ReusableOptimizer):
    """Reuse hyper search across structurally identical calls."""

    family = "native-hyper-v1"
    optimizer: Callable[..., Any] = HyperOptimizer
    defaults: ClassVar[dict[str, Any]] = dict(
        methods=["greedy"],
        optlib="random",
        parallel=False,
        simulated_annealing_opts=None,
        slicing_opts=None,
        slicing_reconf_opts=None,
        reconf_opts=None,
    )
    relevant = (
        ("methods", None),
        ("minimize", "flops"),
        ("max_repeats", 128),
        ("max_time", None),
        ("slicing_opts", None),
        ("slicing_reconf_opts", None),
        ("simulated_annealing_opts", None),
        ("reconf_opts", None),
        ("compressed", False),
        ("multicontraction", False),
    )


class ReusableRandomGreedyOptimizer(ReusableOptimizer):
    """Cache the best path from each independent random-greedy search."""

    family = "native-random-greedy-v1"
    optimizer = RandomGreedyOptimizer
    relevant = (
        ("max_repeats", 32),
        ("costmod", (0.1, 4.0)),
        ("temperature", (0.001, 1.0)),
        ("simplify", True),
        ("max_neighbors", DEFAULT_MAX_NEIGHBORS),
    )


class ReusableHyperCompressedOptimizer(ReusableHyperOptimizer):
    """Retain the surface order and bond cap across compressed searches."""

    family = "native-compressed-v1"
    optimizer = HyperCompressedOptimizer
    tree_type = ContractionTreeCompressed
    defaults: ClassVar[dict[str, Any]] = dict(optlib="random", parallel=False)

    def __init__(
        self,
        chi: int | None = None,
        methods: Any = None,
        minimize: Any = "peak-compressed",
        **options: Any,
    ) -> None:
        if chi is not None and not callable(minimize):
            minimize += f"-{chi}"
        for key in ("slicing_opts", "slicing_reconf_opts", "simulated_annealing_opts"):
            if options.get(key) is not None:
                raise ValueError(f"Cannot use {key} with compressed contraction.")
        super().__init__(methods=methods, minimize=minimize, **options)


class ReusableHyperMultiOptimizer(ReusableOptimizer):
    """Cache multi-configuration paths without persisting tensors."""

    family = "native-multi-v1"
    tree_type = ContractionTreeMulti
    optimizer = HyperMultiOptimizer
    relevant = ReusableHyperOptimizer.relevant + (
        ("varmults", ()),
        ("numconfigs", None),
    )

    def __init__(
        self,
        varmults: Any = (),
        numconfigs: int | None = None,
        *,
        minimize: Any = None,
        **kwargs: Any,
    ) -> None:
        if minimize is None:
            minimize = MultiObjectiveUniform(1 if numconfigs is None else numconfigs)
        super().__init__(
            varmults=tuple(varmults), numconfigs=numconfigs, minimize=minimize, **kwargs
        )

    def _geometry(
        self, problem: ContractionProblem
    ) -> tuple[Any, tuple[Hashable, ...]]:
        identity, labels = super()._geometry(problem)
        positions = {ix: i for i, ix in enumerate(labels)}
        variables = tuple(positions[ix] for ix in self._options["varmults"])
        return (*identity, variables), labels
