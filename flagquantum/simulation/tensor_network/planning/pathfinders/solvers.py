"""Line graph optimizers for optional FlowCutter and QuickBB executables.

Derived from ``cotengra/pathfinders/path_flowcutter.py`` and
``cotengra/pathfinders/path_quickbb.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: bounded retries, concurrent pipe draining and order validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..greedy import PathOptimizer
from ..hypergraph import LineGraph
from ..registry import register_hyper_function
from ..tree import ContractionTree
from ..treedecomp import td_str_to_tree_decomposition, td_to_eo
from ..utils import get_rng


def _run(args: list[str], timeout: float, file: Any = None) -> tuple[str, str]:
    with subprocess.Popen(
        args, stdin=file, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # FlowCutter writes its incumbent in the termination handler.
            proc.terminate()
            try:
                out, err = proc.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = proc.communicate()
        if proc.returncode > 0 and not out.strip():
            raise RuntimeError(
                f"{args[0]} exited with {proc.returncode}: {err.strip()}"
            )
        return out, err


def _retry(attempt: Callable[[float], object], seconds: float) -> None:
    for index in range(3):
        try:
            attempt(seconds)
            return
        except StopIteration as exc:
            if index == 2:
                raise RuntimeError(
                    "Solver produced no ordering in three attempts"
                ) from exc
            seconds *= 1.5
            warnings.warn(
                f"No solver result, retrying with {seconds:g} seconds", stacklevel=2
            )


class _LineOptimizer(PathOptimizer, ABC):
    lg: Any
    edge_path: list[Any]

    @abstractmethod
    def build_tree(
        self, inputs: Any, output: Any, size_dict: Any, memory_limit: Any = None
    ) -> ContractionTree:
        """Run the solver and translate its ordering into a contraction tree."""

    def _graph(self, inputs: Any, output: Any) -> None:
        factory: Callable[..., LineGraph] = LineGraph
        self.lg = factory([set(term) for term in inputs], output)

    def _edges(self, ordering: list[int]) -> list[Any]:
        if sorted(ordering) != list(range(1, len(self.lg.nodes) + 1)):
            raise ValueError("Expected a permutation of the line graph vertices")
        return [self.lg.nodes[i - 1] for i in ordering]

    def _tree(self, inputs: Any, output: Any, size_dict: Any) -> ContractionTree:
        from_path: Callable[..., ContractionTree] = ContractionTree.from_path
        self.tree = from_path(inputs, output, size_dict, edge_path=self.edge_path)
        return self.tree

    def __call__(
        self, inputs: Any, output: Any, size_dict: Any, memory_limit: Any = None
    ) -> Any:
        tree: Any = self.build_tree(inputs, output, size_dict)
        return tree.get_path()


class FlowCutterOptimizer(_LineOptimizer):
    def __init__(
        self,
        max_time: float = 10,
        seed: Any = None,
        executable: str = "flow_cutter_pace17",
    ) -> None:
        self.max_time = max_time
        self.rng = get_rng(seed)
        self.executable = executable

    def run_flowcutter(self, file: Any, max_time: float | None = None) -> None:
        file.seek(0)
        args = [self.executable, "-s", str(self.rng.randint(0, 2**32 - 1))]
        self.out, self.err = _run(
            args, self.max_time if max_time is None else max_time, file
        )
        headers = list(re.finditer(r"(?m)^s td (\d+) (\d+)", self.out))
        if not headers:
            raise StopIteration
        self.treewidth = int(headers[-1][2])

    def compute_edge_path(self, lg: Any) -> None:
        self.lg = lg
        td = td_str_to_tree_decomposition(self.out[self.out.rfind("s td ") :])
        self.edge_path = self._edges(td_to_eo(td).ordering)

    def build_tree(
        self, inputs: Any, output: Any, size_dict: Any, memory_limit: Any = None
    ) -> ContractionTree:
        self._graph(inputs, output)
        with tempfile.TemporaryFile() as file:
            file.write(self.lg.to_gr_str().encode())
            _retry(lambda seconds: self.run_flowcutter(file, seconds), self.max_time)
        self.compute_edge_path(self.lg)
        return self._tree(inputs, output, size_dict)


class QuickBBOptimizer(_LineOptimizer):
    def __init__(
        self, max_time: float = 10, executable: str = "quickbb_64", seed: Any = None
    ) -> None:
        self.max_time = max_time
        self.executable = executable

    def run_quickbb(
        self, fname: str, outfile: str, statfile: str, max_time: float | None = None
    ) -> list[Any]:
        seconds = self.max_time if max_time is None else max_time
        args = [
            self.executable,
            "--min-fill-ordering",
            "--time",
            str(seconds),
            "--outfile",
            outfile,
            "--statfile",
            statfile,
            "--cnffile",
            fname,
        ]
        self.out, self.err = _run(args, seconds + 0.1)
        match = re.search(r"Treewidth=\s*(\d+)", self.out)
        self.treewidth: int | str = int(match[1]) if match else "n/a"
        self.qbb_path = next(
            line for line in reversed(self.out.splitlines()) if re.match(r"^\d", line)
        )
        self.ordering = self.qbb_path.split()
        self.edge_path = self._edges(list(map(int, self.ordering)))
        return self.edge_path

    def build_tree(
        self, inputs: Any, output: Any, size_dict: Any, memory_limit: Any = None
    ) -> ContractionTree:
        self._graph(inputs, output)
        with tempfile.TemporaryDirectory() as directory:
            graph, out, stats = (
                Path(directory) / name
                for name in ("graph.cnf", "result.out", "stats.out")
            )
            graph.write_text(self.lg.to_cnf_str(), encoding="utf-8")
            out.touch()
            stats.touch()
            _retry(
                lambda seconds: self.run_quickbb(
                    str(graph), str(out), str(stats), seconds
                ),
                self.max_time,
            )
            self.statfile = stats.read_text(encoding="utf-8")
            self.outfile = out.read_text(encoding="utf-8")
        return self._tree(inputs, output, size_dict)


def trial_flowcutter(
    inputs: Any, output: Any, size_dict: Any, **kwargs: Any
) -> ContractionTree:
    return FlowCutterOptimizer(**kwargs).build_tree(inputs, output, size_dict)


def trial_quickbb(
    inputs: Any, output: Any, size_dict: Any, **kwargs: Any
) -> ContractionTree:
    return QuickBBOptimizer(**kwargs).build_tree(inputs, output, size_dict)


for name, trial in (("flowcutter", trial_flowcutter), ("quickbb", trial_quickbb)):
    register_hyper_function(
        name, trial, {"max_time": {"type": "FLOAT_EXP", "min": 2.0, "max": 60.0}}
    )


def optimize_quickbb(
    inputs: Any,
    output: Any,
    size_dict: Any,
    memory_limit: Any = None,
    max_time: Any = 60,
    seed: Any = None,
) -> Any:
    opt = QuickBBOptimizer(max_time=max_time, seed=seed)
    return opt(inputs, output, size_dict)


def optimize_flowcutter(
    inputs: Any,
    output: Any,
    size_dict: Any,
    memory_limit: Any = None,
    max_time: Any = 10,
    seed: Any = None,
) -> Any:
    opt = FlowCutterOptimizer(max_time=max_time, seed=seed)
    return opt(inputs, output, size_dict)
