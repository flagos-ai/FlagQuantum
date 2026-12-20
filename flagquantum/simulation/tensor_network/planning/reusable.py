"""Reusable native HyperOptimizer for label-only contraction problems."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from .cache import _PlanCache
from .cost import get_score_fn
from .graph import ContractionProblem
from .hyper import HyperOptimizer
from .tree import ContractionTree


class ReusableHyperOptimizer:
    """Reuse path and slice positions across structurally identical calls."""

    def __init__(
        self,
        *,
        directory: str | Path | None = None,
        cache_only: bool = False,
        overwrite: bool | Literal["improved"] = False,
        **options: Any,
    ) -> None:
        if type(overwrite) is not bool and overwrite != "improved":
            raise ValueError("overwrite must be False, True or 'improved'")
        if cache_only and overwrite:
            raise ValueError("cache_only and overwrite are mutually exclusive")
        self._cache = _PlanCache(directory)
        self._options: dict[str, Any] = dict(
            methods=["greedy"],
            optlib="random",
            parallel=False,
            simulated_annealing_opts=None,
            slicing_opts=None,
            slicing_reconf_opts=None,
            reconf_opts=None,
        )
        self._options.update(deepcopy(options))
        self.cache_only = cache_only
        self.overwrite = overwrite
        self.cache_hit = False

    def search(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
    ) -> ContractionTree:
        problem = ContractionProblem(inputs, output, size_dict)
        labels = tuple(dict.fromkeys(ix for term in problem.inputs for ix in term))
        ids = {ix: i for i, ix in enumerate(labels)}
        identity = (
            "native-hyper-v1",
            [[ids[ix] for ix in term] for term in problem.inputs],
            [ids[ix] for ix in problem.output],
            [problem.size_dict[ix] for ix in labels],
            self._options,
        )

        def create() -> dict[str, Any]:
            tree = HyperOptimizer(**deepcopy(self._options)).search(
                *problem.cotengra_args()
            )
            path: Callable[[], Any] = tree.get_path
            return dict(path=path(), cuts=[ids[ix] for ix in tree.sliced_inds])

        def restore(record: dict[str, Any]) -> ContractionTree:
            make: Callable[..., ContractionTree] = ContractionTree.from_path
            tree = make(
                *problem.cotengra_args(),
                path=tuple(map(tuple, record["path"])),
                autocomplete=False,
                objective=get_score_fn(self._options.get("minimize", "flops")),
            )
            remove: Callable[[Hashable], Any] = tree.remove_ind_
            for i in record["cuts"]:
                remove(labels[i])
            return tree

        def score(tree: ContractionTree) -> float:
            evaluate: Callable[[], float] = tree.get_score
            return evaluate()

        tree, self.cache_hit = self._cache.get(
            identity,
            create,
            restore,
            cache_only=self.cache_only,
            overwrite=self.overwrite is True,
            score=score if self.overwrite == "improved" else None,
        )
        return tree

    def __call__(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
    ) -> tuple[tuple[int, int], ...]:
        path: Callable[[], tuple[tuple[int, int], ...]] = self.search(
            inputs, output, size_dict
        ).get_path
        return path()
