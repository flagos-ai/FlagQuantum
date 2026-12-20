"""FlagQuantum planner-backend parity and integration tests.

Every reference plan is produced by the real ``cotengra==0.8.3`` package
through FlagQuantum's explicit ``reference`` backend. The tests deliberately
do not import integration modules at module import time so pure planning-core
discovery can run in environments without PyTorch.
"""

from __future__ import annotations

import functools
import os
import random
import subprocess
import sys
import textwrap
import unittest
import warnings
from dataclasses import astuple, fields, replace
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

ctg = pytest.importorskip("cotengra")

if ctg.__version__ != "0.8.3":
    pytest.skip(
        "planner-backend parity tests require cotengra==0.8.3; "
        f"found {ctg.__version__!r}",
        allow_module_level=True,
    )

ctg_path_basic = import_module("cotengra.pathfinders.path_basic")
ctg_path_greedy = import_module("cotengra.pathfinders.path_greedy")

pytestmark = pytest.mark.integration


CHAIN = (
    "chain",
    3,
    {
        "target_peak_elements": 512,
        "max_repeats": 8,
        "methods": ("greedy", "random-greedy"),
        "seed": 3,
    },
)
CHAIN_SLICED_GREEDY = (
    "chain",
    3,
    {
        "target_peak_elements": 32,
        "max_repeats": 8,
        "methods": ("greedy",),
        "seed": 3,
    },
)
CHAIN_TARGET_SLICES_2 = (
    "chain",
    3,
    {
        "target_peak_elements": 64,
        "max_repeats": 8,
        "methods": ("greedy", "random-greedy"),
        "seed": 3,
        "target_slices": 2,
    },
)
RING_NONSLICED = (
    "ring",
    5,
    {
        "target_peak_elements": 512,
        "max_repeats": 12,
        "methods": ("greedy", "random-greedy"),
        "seed": 5,
    },
)
RING_SLICED_16 = (
    "ring",
    5,
    {
        "target_peak_elements": 16,
        "max_repeats": 12,
        "methods": ("greedy", "random-greedy"),
        "seed": 5,
    },
)
TRIANGLE_SLICED = (
    "triangle",
    3,
    {
        "target_peak_elements": 64,
        "max_repeats": 4,
        "methods": ("greedy",),
        "seed": 3,
    },
)
GRID_SLICED = (
    "grid",
    7,
    {
        "target_peak_elements": 512,
        "max_repeats": 6,
        "methods": ("greedy", "random-greedy"),
        "seed": 7,
    },
)

WORKLOADS = (
    ("chain_optimal", ("chain", 3, {**CHAIN[2], "methods": "optimal"})),
    (
        "ring_optimal",
        (
            "ring",
            5,
            {
                **RING_SLICED_16[2],
                "methods": ("optimal",),
                "minimize": "flops",
            },
        ),
    ),
    (
        "chain_optimal_slices",
        (
            "chain",
            3,
            {
                **CHAIN_TARGET_SLICES_2[2],
                "methods": "optimal",
            },
        ),
    ),
    ("chain_nonsliced", CHAIN),
    ("chain_sliced_greedy", CHAIN_SLICED_GREEDY),
    ("chain_target_slices_2", CHAIN_TARGET_SLICES_2),
    ("ring_nonsliced", RING_NONSLICED),
    ("ring_sliced_16", RING_SLICED_16),
    ("triangle_sliced", TRIANGLE_SLICED),
    ("grid_sliced", GRID_SLICED),
)


def network_template(
    kind: str,
) -> tuple[
    tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    tuple[int, ...],
]:
    if kind == "chain":
        return (
            (
                ("a", (2, 8), (0, 10)),
                ("b", (8, 8), (10, 11)),
                ("c", (8, 8), (11, 12)),
                ("d", (8, 8), (12, 13)),
                ("e", (8, 2), (13, 1)),
            ),
            (0, 1),
        )
    if kind == "ring":
        return (
            (
                ("a", (8, 8), (10, 11)),
                ("b", (8, 8), (11, 12)),
                ("c", (8, 8), (12, 13)),
                ("d", (8, 8), (13, 10)),
            ),
            (),
        )
    if kind == "triangle":
        return (
            (
                ("a", (8, 8, 2), (10, 11, 0)),
                ("b", (8, 8, 2), (11, 12, 1)),
                ("c", (8, 8, 2), (12, 10, 2)),
            ),
            (0, 1, 2),
        )
    if kind == "grid":
        nodes: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
        for row in range(3):
            for col in range(3):
                labels: list[int] = []
                if row > 0:
                    labels.append(20 + (row - 1) * 3 + col)
                if row < 2:
                    labels.append(20 + row * 3 + col)
                if col > 0:
                    labels.append(50 + row * 2 + (col - 1))
                if col < 2:
                    labels.append(50 + row * 2 + col)
                physical = 100 + row * 3 + col
                labels.append(physical)
                shape = tuple(2 if label == physical else 4 for label in labels)
                nodes.append((f"n{row}{col}", shape, tuple(labels)))
        return tuple(nodes), tuple(range(100, 109))
    raise ValueError(f"unknown network kind {kind!r}")


def normalize_path(path: Any) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(index) for index in step) for step in path)


class PlannerBackendCotengraParityTests(unittest.TestCase):
    """Exact and numerical parity for the FlagQuantum planner entry point."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            import torch
        except ImportError as error:
            raise unittest.SkipTest(
                "planner-backend integration tests require PyTorch"
            ) from error

        from flagquantum.simulation.tensor_network import (
            contraction,
            models,
            path_search,
            planner_backend,
        )

        cls.torch = torch
        cls.contraction = contraction
        cls.models = models
        cls.path_search = path_search
        cls.planner_backend = planner_backend

    def make_nodes(
        self,
        kind: str,
        *,
        dtype: Any = None,
        requires_grad: bool = False,
        tensor_seed: int = 101,
        random_values: bool = False,
    ) -> tuple[tuple[Any, ...], tuple[int, ...]]:
        torch = self.torch
        if dtype is None:
            dtype = torch.float64
        template, output = network_template(kind)
        generator = torch.Generator().manual_seed(tensor_seed)
        nodes = []
        for name, shape, labels in template:
            if random_values:
                tensor = torch.randn(shape, generator=generator, dtype=dtype)
            else:
                tensor = torch.ones(shape, dtype=dtype)
            if requires_grad:
                tensor.requires_grad_(True)
            nodes.append(self.models.TensorNetworkNode(tensor, labels, name))
        return tuple(nodes), output

    def make_contract_plan(
        self,
        nodes: tuple[Any, ...],
        output: tuple[int, ...],
    ) -> Any:
        return self.models.TensorNetworkContractionPlan(
            0,
            1,
            nodes,
            output,
            (),
        )

    def run_plan(
        self,
        nodes: tuple[Any, ...],
        output: tuple[int, ...],
        *,
        backend: str | None,
        params: dict[str, Any],
    ) -> Any:
        seed = int(params.get("seed", 0))
        random.seed(seed)
        contract_plan = self.make_contract_plan(nodes, output)
        return contract_plan.cotengra_slicing_plan(
            planner_backend=backend,
            **params,
        )

    def assert_exception_message(
        self,
        exception_type: type[BaseException],
        message: str,
        function: Any,
    ) -> BaseException:
        with self.assertRaises(exception_type) as caught:
            function()
        self.assertEqual(str(caught.exception), message)
        return caught.exception

    def test_backend_resolution_priority_environment_and_invalid_values(
        self,
    ) -> None:
        resolve = self.planner_backend.resolve_planner_backend
        env_name = self.planner_backend.PLANNER_BACKEND_ENV

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(env_name, None)
            self.assertEqual(resolve(), "native")
            self.assertEqual(resolve(None), "native")

            os.environ[env_name] = ""
            self.assertEqual(resolve(), "native")

            for value in ("reference", "native", "auto"):
                with self.subTest(environment=value):
                    os.environ[env_name] = value
                    self.assertEqual(resolve(), value)
                    self.assertEqual(resolve("reference"), "reference")

            os.environ[env_name] = "native"
            self.assertEqual(resolve("auto"), "auto")
            self.assertEqual(resolve("reference"), "reference")

            for invalid_environment in ("bogus", " native", "NATIVE"):
                with self.subTest(invalid_environment=invalid_environment):
                    os.environ[env_name] = invalid_environment
                    expected = (
                        f"{env_name} must be one of 'reference', 'native', "
                        f"'auto'; got {invalid_environment!r}."
                    )
                    self.assert_exception_message(
                        ValueError,
                        expected,
                        lambda: resolve(),
                    )

            os.environ[env_name] = "native"
            for invalid_explicit in ("bogus", "", " native", 1):
                with self.subTest(invalid_explicit=invalid_explicit):
                    expected = (
                        "planner_backend must be one of 'reference', "
                        f"'native', 'auto'; got {invalid_explicit!r}."
                    )
                    self.assert_exception_message(
                        ValueError,
                        expected,
                        lambda invalid_explicit=invalid_explicit: resolve(invalid_explicit),  # type: ignore[arg-type]
                    )

    def test_default_native_and_explicit_or_auto_sources(self) -> None:
        nodes, output = self.make_nodes("chain")
        params = dict(CHAIN[2])
        env_name = self.planner_backend.PLANNER_BACKEND_ENV

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(env_name, None)
            default_plan = self.run_plan(
                nodes,
                output,
                backend=None,
                params=params,
            )
            self.assertEqual(
                default_plan.contraction_path_source,
                "native:planning",
            )

            os.environ[env_name] = "native"
            explicit_reference = self.run_plan(
                nodes,
                output,
                backend="reference",
                params=params,
            )
            self.assertEqual(
                explicit_reference.contraction_path_source,
                "cotengra:0.8.3",
            )

            os.environ[env_name] = "reference"
            explicit_native = self.run_plan(
                nodes,
                output,
                backend="native",
                params=params,
            )
            self.assertEqual(
                explicit_native.contraction_path_source,
                "native:planning",
            )

            os.environ.pop(env_name, None)
            auto_native = self.run_plan(
                nodes,
                output,
                backend="auto",
                params=params,
            )
            self.assertEqual(
                auto_native.contraction_path_source,
                "native:planning",
            )

            with mock.patch.object(
                self.planner_backend, "list_hyper_functions", return_value=[]
            ):
                auto_reference = self.run_plan(
                    nodes,
                    output,
                    backend="auto",
                    params={
                        "target_peak_elements": 512,
                        "max_repeats": 4,
                        "methods": ("greedy-compressed",),
                        "parallel": False,
                        "seed": 3,
                    },
                )
            self.assertEqual(
                auto_reference.contraction_path_source,
                "cotengra:0.8.3",
            )

    def test_native_and_auto_native_never_import_cotengra(self) -> None:
        script = textwrap.dedent("""\
            import sys

            class BlockCotengra:
                def __init__(self):
                    self.hits = []

                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "cotengra" or fullname.startswith("cotengra."):
                        self.hits.append(fullname)
                        raise ImportError("cotengra blocked for isolation test")
                    return None

            blocker = BlockCotengra()
            sys.meta_path.insert(0, blocker)

            import torch
            from flagquantum.simulation.tensor_network.models import (
                TensorNetworkContractionPlan,
                TensorNetworkNode,
            )
            from flagquantum.simulation.tensor_network.planner_backend import (
                search_contraction_plan,
            )

            nodes = (
                TensorNetworkNode(torch.ones(2, 8), (0, 10), "a"),
                TensorNetworkNode(torch.ones(8, 8), (10, 11), "b"),
                TensorNetworkNode(torch.ones(8, 8), (11, 12), "c"),
                TensorNetworkNode(torch.ones(8, 8), (12, 13), "d"),
                TensorNetworkNode(torch.ones(8, 2), (13, 1), "e"),
            )
            output = (0, 1)

            def assert_clean():
                loaded = sorted(
                    name
                    for name in sys.modules
                    if name == "cotengra" or name.startswith("cotengra.")
                )
                assert not loaded, loaded

            assert_clean()
            default = search_contraction_plan(nodes, output, target_peak_elements=16)
            assert default.planner_backend == "native"
            assert not blocker.hits, blocker.hits
            assert_clean()

            optimal = search_contraction_plan(
                nodes,
                output,
                target_peak_elements=512,
                methods="optimal",
                planner_backend="auto",
            )
            assert optimal.planner_backend == "native"
            assert not blocker.hits, blocker.hits
            assert_clean()

            native = search_contraction_plan(
                nodes,
                output,
                target_peak_elements=512,
                methods=("greedy",),
                planner_backend="native",
            )
            assert native.contraction_path_source == "native:planning"
            assert not blocker.hits, blocker.hits
            assert_clean()

            auto = search_contraction_plan(
                nodes,
                output,
                target_peak_elements=512,
                max_repeats=2,
                methods=("greedy", "random-greedy"),
                parallel=False,
                planner_backend="auto",
            )
            assert auto.planner_backend == "native"
            assert auto.contraction_path_source == "native:planning"
            assert not blocker.hits, blocker.hits
            assert_clean()

            try:
                search_contraction_plan(
                    nodes,
                    output,
                    target_peak_elements=512,
                    methods=("greedy",),
                    planner_backend="reference",
                )
            except ImportError as error:
                assert str(error) == (
                    "cotengra planning requires the optional 'cotengra' package"
                ), str(error)
            else:
                raise AssertionError("reference backend unexpectedly succeeded")
            assert blocker.hits, blocker.hits
            assert_clean()
            print("planner-backend-import-poison-ok")
            """)
        repository_root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        environment.pop("FLAGQUANTUM_TN_PLANNER_BACKEND", None)
        environment["PYTHONPATH"] = str(repository_root)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=environment,
            cwd=repository_root,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=(
                f"import-isolation subprocess failed\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            ),
        )
        self.assertIn("planner-backend-import-poison-ok", result.stdout)

    def test_metadata_canonicalization_reads_only_tensor_metadata(self) -> None:
        torch = self.torch
        pb = self.planner_backend
        dry_run_tensor = self.path_search._DryRunTensor

        class FakeTensor:
            def __init__(
                self,
                shape: tuple[int, ...],
                dtype: Any,
                device: Any,
                is_cuda: bool,
            ) -> None:
                self._shape = shape
                self._dtype = dtype
                self._device = device
                self._is_cuda = is_cuda
                self.raw_select_calls = 0

            @property
            def shape(self) -> tuple[int, ...]:
                return self._shape

            @property
            def dtype(self) -> Any:
                return self._dtype

            @property
            def device(self) -> Any:
                return self._device

            @property
            def is_cuda(self) -> bool:
                return self._is_cuda

            def select(self, axis: int, index: int) -> Any:
                self.raw_select_calls += 1
                raise AssertionError("raw tensor select must not be called")

            def __mul__(self, other: Any) -> Any:
                raise AssertionError("tensor multiplication must not be called")

            def __rmul__(self, other: Any) -> Any:
                raise AssertionError("tensor multiplication must not be called")

            def __getattr__(self, name: str) -> Any:
                if name in {
                    "storage",
                    "untyped_storage",
                    "data_ptr",
                    "numel",
                    "element_size",
                }:
                    raise AssertionError(
                        f"tensor storage/metadata method {name!r} " "must not be called"
                    )
                raise AttributeError(name)

        scalar = FakeTensor(
            (),
            torch.float32,
            torch.device("cuda", 0),
            True,
        )
        tensor = FakeTensor(
            (2, 1, 3),
            torch.float64,
            torch.device("cuda", 1),
            True,
        )
        nodes = (
            self.models.TensorNetworkNode(scalar, (), "scale"),
            self.models.TensorNetworkNode(
                tensor,
                (10, 11, 12),
                "payload",
            ),
        )

        normalized, output, element_size = pb._canonicalize_metadata_nodes(
            nodes, (10, 11, 12)
        )

        self.assertEqual(output, (10, 12))
        self.assertEqual(element_size, 8)
        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized[0].name, "payload")
        self.assertEqual(normalized[0].labels, (10, 12))
        self.assertIsInstance(normalized[0].tensor, dry_run_tensor)
        self.assertEqual(normalized[0].tensor.shape, (2, 3))
        self.assertEqual(normalized[0].tensor.dtype, torch.float64)
        self.assertEqual(
            normalized[0].tensor.device,
            torch.device("cuda", 1),
        )
        self.assertTrue(normalized[0].tensor.is_cuda)
        self.assertEqual(scalar.raw_select_calls, 0)
        self.assertEqual(tensor.raw_select_calls, 0)

    def test_metadata_and_runtime_canonicalizers_match_all_mixed_dtypes(
        self,
    ) -> None:
        torch = self.torch
        pb = self.planner_backend
        contraction = self.contraction

        def signature(result: tuple[Any, ...]) -> tuple[Any, ...]:
            normalized, output = result[0], result[1]
            return (
                tuple(
                    (
                        node.name,
                        node.labels,
                        tuple(int(dim) for dim in node.tensor.shape),
                        node.tensor.dtype,
                        str(node.tensor.device),
                        bool(node.tensor.is_cuda),
                    )
                    for node in normalized
                ),
                output,
            )

        def outcome(function: Any) -> tuple[Any, ...]:
            try:
                value = function()
            except Exception as error:
                return ("error", type(error), str(error))
            return ("ok", signature(value))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for scalar_dtype in pb._MIXED_DTYPES:
                for tensor_dtype in pb._MIXED_DTYPES:
                    with self.subTest(
                        scalar_dtype=scalar_dtype,
                        tensor_dtype=tensor_dtype,
                    ):
                        scalar = torch.ones((), dtype=scalar_dtype)
                        tensor = torch.ones((2,), dtype=tensor_dtype)
                        nodes = (
                            self.models.TensorNetworkNode(
                                scalar,
                                (),
                                "scalar",
                            ),
                            self.models.TensorNetworkNode(
                                tensor,
                                (0,),
                                "tensor",
                            ),
                        )
                        runtime_outcome = outcome(
                            lambda nodes=nodes: contraction._canonicalize_unit_extent_nodes(
                                nodes,
                                (0,),
                            )
                        )
                        metadata_outcome = outcome(
                            lambda nodes=nodes: pb._canonicalize_metadata_nodes(
                                nodes,
                                (0,),
                            )
                        )
                        self.assertEqual(runtime_outcome, metadata_outcome)

            complex_scalar = torch.ones((), dtype=torch.complex64)
            bfloat16_tensor = torch.ones((2,), dtype=torch.bfloat16)
            nodes = (
                self.models.TensorNetworkNode(
                    complex_scalar,
                    (),
                    "scalar",
                ),
                self.models.TensorNetworkNode(
                    bfloat16_tensor,
                    (0,),
                    "tensor",
                ),
            )
            self.assert_exception_message(
                NotImplementedError,
                "\"mul_cpu\" not implemented for 'BComplex32'",
                lambda: pb._canonicalize_metadata_nodes(nodes, (0,)),
            )
            self.assert_exception_message(
                NotImplementedError,
                "\"mul_cpu\" not implemented for 'BComplex32'",
                lambda: contraction._canonicalize_unit_extent_nodes(
                    nodes,
                    (0,),
                ),
            )

    def test_metadata_and_runtime_canonicalizers_match_scalar_absorption(
        self,
    ) -> None:
        torch = self.torch
        pb = self.planner_backend
        contraction = self.contraction
        nodes = (
            self.models.TensorNetworkNode(
                torch.ones((2, 1, 3), dtype=torch.float64),
                (10, 11, 12),
                "first",
            ),
            self.models.TensorNetworkNode(
                torch.tensor(2.0, dtype=torch.float32),
                (),
                "scale32",
            ),
            self.models.TensorNetworkNode(
                torch.ones((1, 2, 1), dtype=torch.float16),
                (20, 21, 22),
                "second",
            ),
            self.models.TensorNetworkNode(
                torch.tensor(3, dtype=torch.int64),
                (),
                "scale64",
            ),
        )
        output = (10, 11, 12, 20, 21, 22)
        runtime_nodes, runtime_output = contraction._canonicalize_unit_extent_nodes(
            nodes, output
        )
        metadata_nodes, metadata_output, element_size = pb._canonicalize_metadata_nodes(
            nodes, output
        )

        self.assertEqual(runtime_output, metadata_output)
        self.assertEqual(len(runtime_nodes), len(metadata_nodes))
        for runtime_node, metadata_node in zip(
            runtime_nodes,
            metadata_nodes,
            strict=True,
        ):
            self.assertEqual(runtime_node.name, metadata_node.name)
            self.assertEqual(runtime_node.labels, metadata_node.labels)
            self.assertEqual(
                runtime_node.tensor.shape,
                metadata_node.tensor.shape,
            )
            self.assertEqual(
                runtime_node.tensor.dtype,
                metadata_node.tensor.dtype,
            )
            self.assertEqual(
                runtime_node.tensor.device,
                metadata_node.tensor.device,
            )
            self.assertEqual(
                bool(runtime_node.tensor.is_cuda),
                bool(metadata_node.tensor.is_cuda),
            )
        self.assertEqual(
            element_size,
            max(int(node.tensor.dtype.itemsize) for node in runtime_nodes),
        )

        scalar_nodes = (
            self.models.TensorNetworkNode(
                torch.tensor(2, dtype=torch.int32),
                (),
                "s1",
            ),
            self.models.TensorNetworkNode(
                torch.tensor(3.0, dtype=torch.float16),
                (),
                "s2",
            ),
        )
        runtime_scalar, runtime_scalar_output = (
            contraction._canonicalize_unit_extent_nodes(scalar_nodes, ())
        )
        metadata_scalar, metadata_scalar_output, _ = pb._canonicalize_metadata_nodes(
            scalar_nodes, ()
        )
        self.assertEqual(runtime_scalar_output, metadata_scalar_output)
        self.assertEqual(len(runtime_scalar), 1)
        self.assertEqual(len(metadata_scalar), 1)
        self.assertEqual(runtime_scalar[0].name, "scalar")
        self.assertEqual(metadata_scalar[0].name, "scalar")
        self.assertEqual(
            runtime_scalar[0].tensor.dtype,
            metadata_scalar[0].tensor.dtype,
        )
        self.assertEqual(
            runtime_scalar[0].tensor.shape,
            metadata_scalar[0].tensor.shape,
        )

    def test_complete_plan_and_pair_step_parity_for_all_workloads(
        self,
    ) -> None:
        for workload_name, (kind, seed, params) in WORKLOADS:
            with self.subTest(workload=workload_name):
                nodes, output = self.make_nodes(kind)
                native = self.run_plan(
                    nodes,
                    output,
                    backend="native",
                    params=params,
                )
                native_rng_state = random.getstate()
                reference = self.run_plan(
                    nodes,
                    output,
                    backend="reference",
                    params=params,
                )
                reference_rng_state = random.getstate()

                self.assertEqual(native.contraction_path_source, "native:planning")
                self.assertEqual(
                    reference.contraction_path_source,
                    "cotengra:0.8.3",
                )
                self.assertEqual(native_rng_state, reference_rng_state)
                self.assertEqual(
                    replace(
                        native,
                        contraction_path_source=reference.contraction_path_source,
                    ),
                    reference,
                )
                self.assertEqual(
                    len(native.contraction_path),
                    len(reference.contraction_path),
                )
                for native_step, reference_step in zip(
                    native.contraction_path,
                    reference.contraction_path,
                    strict=True,
                ):
                    self.assertEqual(
                        astuple(native_step),
                        astuple(reference_step),
                    )
                for field in fields(native):
                    if field.name == "contraction_path_source":
                        continue
                    self.assertEqual(
                        getattr(native, field.name),
                        getattr(reference, field.name),
                        msg=(f"{workload_name}: plan field {field.name!r} " "mismatch"),
                    )

    def test_native_refusal_boundaries_and_auto_fallback(self) -> None:
        nodes, output = self.make_nodes("chain")
        pb = self.planner_backend

        implicit = pb.search_contraction_plan(
            nodes, output, target_peak_elements=512, planner_backend="native"
        )
        greedy = pb.search_contraction_plan(
            nodes,
            output,
            target_peak_elements=512,
            methods="greedy",
            planner_backend="reference",
        )
        self.assertEqual(implicit.dynamic_path, greedy.dynamic_path)
        self.assertEqual(implicit.baseline_cost, greedy.baseline_cost)
        self.assert_exception_message(
            ValueError,
            "FlagQuantum's native HyperOptimizer does not support methods "
            f"['unknown']; supported methods are {pb.list_hyper_functions()!r}.",
            lambda: pb.search_contraction_plan(
                nodes,
                output,
                target_peak_elements=512,
                methods=("unknown",),
                parallel=False,
                planner_backend="native",
            ),
        )
        for parallel in (True, "auto"):
            with self.subTest(parallel=parallel):
                self.assert_exception_message(
                    NotImplementedError,
                    "FlagQuantum's native planner backend supports serial or process-based "
                    "hyper-optimization with parallel=False or a positive worker count; "
                    f"got parallel={parallel!r}.",
                    lambda parallel=parallel: pb.search_contraction_plan(
                        nodes,
                        output,
                        target_peak_elements=512,
                        methods=("greedy", "random-greedy"),
                        parallel=parallel,
                        planner_backend="native",
                    ),
                )

        with mock.patch.object(pb, "list_hyper_functions", return_value=[]):
            unsupported_auto = pb.search_contraction_plan(
                nodes,
                output,
                target_peak_elements=512,
                max_repeats=4,
                methods=("greedy-compressed",),
                parallel=False,
                planner_backend="auto",
            )
        self.assertEqual(unsupported_auto.planner_backend, "reference")
        self.assertEqual(
            unsupported_auto.contraction_path_source,
            "cotengra:0.8.3",
        )

        original_hyper = ctg.HyperOptimizer
        captured: dict[str, Any] = {}

        class SerialReferenceProxy:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                captured["parallel"] = kwargs.get("parallel")
                serial_kwargs = dict(kwargs)
                serial_kwargs["parallel"] = False
                self._inner = original_hyper(*args, **serial_kwargs)

            def search(self, *args: Any, **kwargs: Any) -> Any:
                return self._inner.search(*args, **kwargs)

        with mock.patch.object(
            ctg,
            "HyperOptimizer",
            SerialReferenceProxy,
        ):
            parallel_auto = pb.search_contraction_plan(
                nodes,
                output,
                target_peak_elements=512,
                max_repeats=4,
                methods=("greedy", "random-greedy"),
                parallel="auto",
                planner_backend="auto",
            )
        self.assertEqual(captured["parallel"], "auto")
        self.assertEqual(parallel_auto.planner_backend, "reference")
        self.assertEqual(
            parallel_auto.contraction_path_source,
            "cotengra:0.8.3",
        )

    def test_optimal_dispatch_preserves_objective(self) -> None:
        nodes, output = self.make_nodes("chain")
        for backend, module in (("auto", self.planner_backend), ("reference", ctg)):
            with (
                self.subTest(backend=backend),
                mock.patch.object(
                    module, "OptimalOptimizer", wraps=module.OptimalOptimizer
                ) as optimizer,
            ):
                self.run_plan(
                    nodes,
                    output,
                    backend=backend,
                    params={
                        "methods": "optimal",
                        "minimize": "flops",
                        "target_peak_elements": 512,
                    },
                )
                optimizer.assert_called_once_with(minimize="flops", accel=False)

    def test_reference_optimizer_identity_and_serial_configuration(
        self,
    ) -> None:
        nodes, output = self.make_nodes("chain")
        pb = self.planner_backend

        original_greedy = ctg.GreedyOptimizer
        greedy_capture: dict[str, Any] = {}

        def greedy_factory(*args: Any, **kwargs: Any) -> Any:
            optimizer = original_greedy(*args, **kwargs)
            greedy_capture["args"] = args
            greedy_capture["kwargs"] = dict(kwargs)
            greedy_capture["optimizer"] = optimizer
            return optimizer

        ssa_before_greedy = ctg_path_greedy.ssa_greedy_optimize
        with mock.patch.object(
            ctg,
            "GreedyOptimizer",
            side_effect=greedy_factory,
        ):
            greedy_result = pb.search_contraction_plan(
                nodes,
                output,
                target_peak_elements=512,
                methods=("greedy",),
                planner_backend="reference",
            )
        self.assertEqual(greedy_capture["args"], ())
        self.assertEqual(
            greedy_capture["kwargs"],
            {"temperature": 0.0, "accel": False},
        )
        greedy_optimizer = greedy_capture["optimizer"]
        self.assertIs(
            greedy_optimizer._optimize_fn,
            ctg_path_basic.optimize_greedy,
        )
        self.assertEqual(
            greedy_result.contraction_path_source,
            "cotengra:0.8.3",
        )
        self.assertIs(
            ctg_path_greedy.ssa_greedy_optimize,
            ssa_before_greedy,
        )

        original_hyper = ctg.HyperOptimizer
        hyper_capture: dict[str, Any] = {}

        def hyper_factory(*args: Any, **kwargs: Any) -> Any:
            optimizer = original_hyper(*args, **kwargs)
            hyper_capture["args"] = args
            hyper_capture["kwargs"] = dict(kwargs)
            hyper_capture["optimizer"] = optimizer
            original_search = optimizer.search

            def search(*search_args: Any, **search_kwargs: Any) -> Any:
                hyper_capture["ssa_greedy"] = ctg_path_greedy.ssa_greedy_optimize
                return original_search(*search_args, **search_kwargs)

            optimizer.search = search
            return optimizer

        ssa_before_hyper = ctg_path_greedy.ssa_greedy_optimize
        with mock.patch.object(
            ctg,
            "HyperOptimizer",
            side_effect=hyper_factory,
        ):
            hyper_result = pb.search_contraction_plan(
                nodes,
                output,
                target_peak_elements=64,
                max_repeats=4,
                methods=("greedy", "random-greedy"),
                minimize="write",
                parallel=False,
                seed=3,
                target_slices=2,
                planner_backend="reference",
            )

        self.assertEqual(hyper_capture["args"], ())
        self.assertEqual(
            hyper_capture["kwargs"],
            {
                "methods": ("greedy", "random-greedy"),
                "minimize": "write",
                "max_repeats": 4,
                "parallel": False,
                "progbar": False,
                "simulated_annealing_opts": None,
                "slicing_opts": None,
                "slicing_reconf_opts": {"target_size": 64},
                "reconf_opts": None,
                "optlib": "random",
                "optlib_opts": {"seed": 3},
            },
        )
        hyper_optimizer = hyper_capture["optimizer"]
        self.assertIsNone(hyper_optimizer._pool)
        if hasattr(hyper_optimizer, "_nworkers"):
            self.assertEqual(hyper_optimizer._nworkers, 1)
        patched_greedy = hyper_capture["ssa_greedy"]
        self.assertIsInstance(patched_greedy, functools.partial)
        self.assertIs(
            patched_greedy.func,
            ctg_path_basic.optimize_greedy,
        )
        self.assertEqual(patched_greedy.keywords, {"use_ssa": True})
        self.assertIs(
            ctg_path_greedy.ssa_greedy_optimize,
            ssa_before_hyper,
        )
        self.assertEqual(
            hyper_result.contraction_path_source,
            "cotengra:0.8.3",
        )

    def test_reference_search_restores_ssa_greedy_after_exception(
        self,
    ) -> None:
        nodes, output = self.make_nodes("chain")
        pb = self.planner_backend
        original_ssa_greedy = ctg_path_greedy.ssa_greedy_optimize
        observed: dict[str, Any] = {}

        class InjectedSearchError(RuntimeError):
            pass

        def fail_search(*args: Any, **kwargs: Any) -> Any:
            observed["active"] = ctg_path_greedy.ssa_greedy_optimize
            raise InjectedSearchError("injected reference search failure")

        with mock.patch.object(ctg, "HyperOptimizer") as optimizer_type:
            optimizer_type.return_value.search.side_effect = fail_search
            with self.assertRaises(InjectedSearchError) as caught:
                pb.search_contraction_plan(
                    nodes,
                    output,
                    target_peak_elements=512,
                    max_repeats=4,
                    methods=("greedy", "random-greedy"),
                    parallel=False,
                    planner_backend="reference",
                )
        self.assertEqual(
            str(caught.exception),
            "injected reference search failure",
        )
        active = observed["active"]
        self.assertIsInstance(active, functools.partial)
        self.assertIs(active.func, ctg_path_basic.optimize_greedy)
        self.assertEqual(active.keywords, {"use_ssa": True})
        self.assertIs(
            ctg_path_greedy.ssa_greedy_optimize,
            original_ssa_greedy,
        )

        recovered = pb.search_contraction_plan(
            nodes,
            output,
            target_peak_elements=512,
            max_repeats=2,
            methods=("greedy", "random-greedy"),
            parallel=False,
            planner_backend="reference",
        )
        self.assertEqual(
            recovered.contraction_path_source,
            "cotengra:0.8.3",
        )
        self.assertIs(
            ctg_path_greedy.ssa_greedy_optimize,
            original_ssa_greedy,
        )

    def test_single_leaf_slicing_and_input_validation(self) -> None:
        torch = self.torch
        node = self.models.TensorNetworkNode(
            torch.ones(2, dtype=torch.float64),
            (0,),
            "single",
        )
        contract_plan = self.make_contract_plan((node,), (0,))

        for label, options in (
            (
                "target_slices",
                {
                    "target_peak_elements": 1,
                    "target_slices": 2,
                    "methods": ("greedy",),
                },
            ),
            (
                "target_peak",
                {
                    "target_peak_elements": 1,
                    "methods": ("greedy",),
                },
            ),
        ):
            for backend in ("native", "reference"):
                with self.subTest(label=label, backend=backend):
                    self.assert_exception_message(
                        ValueError,
                        "Cannot slice output tensor-network labels: [0].",
                        lambda backend=backend, options=options: (
                            contract_plan.cotengra_slicing_plan(
                                planner_backend=backend,
                                **options,
                            )
                        ),
                    )

        self.assert_exception_message(
            ValueError,
            "target_peak_elements must be positive",
            lambda: contract_plan.cotengra_slicing_plan(
                target_peak_elements=0,
                methods=("greedy",),
                planner_backend="native",
            ),
        )
        self.assert_exception_message(
            ValueError,
            "max_repeats must be positive",
            lambda: contract_plan.cotengra_slicing_plan(
                target_peak_elements=2,
                max_repeats=0,
                methods=("greedy",),
                planner_backend="native",
            ),
        )

    def _autograd_parity_for_nodes(
        self,
        nodes: tuple[Any, ...],
        output: tuple[int, ...],
        *,
        backend_params: dict[str, Any],
        dtype: Any,
    ) -> None:
        torch = self.torch
        contract_plan = self.make_contract_plan(nodes, output)
        native = self.run_plan(
            nodes,
            output,
            backend="native",
            params=backend_params,
        )
        reference = self.run_plan(
            nodes,
            output,
            backend="reference",
            params=backend_params,
        )

        def run_and_backward(plan: Any) -> tuple[Any, Any, tuple[Any, ...]]:
            result = contract_plan.contract_slicing_plan(plan)
            weights = torch.arange(
                1,
                result.numel() + 1,
                dtype=torch.float64,
                device=result.device,
            ).reshape(result.shape)
            if dtype.is_complex:
                loss = (result.abs().square() * weights).sum()
            else:
                loss = (result * weights).sum()
            loss.backward()
            gradients = []
            for node in nodes:
                if node.tensor.grad is None:
                    raise AssertionError(f"missing gradient for tensor {node.name!r}")
                gradients.append(node.tensor.grad.detach().clone())
                node.tensor.grad = None
            return result.detach().clone(), loss.detach().clone(), tuple(gradients)

        native_result, native_loss, native_grads = run_and_backward(native)
        reference_result, reference_loss, reference_grads = run_and_backward(reference)

        torch.testing.assert_close(
            native_result,
            reference_result,
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            native_loss,
            reference_loss,
            rtol=1e-12,
            atol=1e-12,
        )
        self.assertEqual(len(native_grads), len(reference_grads))
        for native_grad, reference_grad in zip(
            native_grads,
            reference_grads,
            strict=True,
        ):
            torch.testing.assert_close(
                native_grad,
                reference_grad,
                rtol=1e-12,
                atol=1e-12,
            )

    def test_pytorch_numeric_and_autograd_parity_for_all_workloads(self) -> None:
        torch = self.torch
        for workload_name, (kind, _, params) in WORKLOADS:
            for dtype in (torch.float64, torch.complex128):
                with self.subTest(
                    workload=workload_name,
                    dtype=str(dtype),
                ):
                    nodes, output = self.make_nodes(
                        kind,
                        dtype=dtype,
                        requires_grad=True,
                        tensor_seed=1000 + len(workload_name),
                        random_values=True,
                    )
                    self._autograd_parity_for_nodes(
                        nodes,
                        output,
                        backend_params=params,
                        dtype=dtype,
                    )

    def test_pytorch_numeric_and_autograd_parity_with_scalar_absorption(
        self,
    ) -> None:
        torch = self.torch
        for dtype in (torch.float64, torch.complex128):
            with self.subTest(dtype=str(dtype)):
                generator = torch.Generator().manual_seed(2026)
                payload = torch.randn(
                    (2, 1, 3),
                    generator=generator,
                    dtype=dtype,
                )
                scalar = torch.randn(
                    (),
                    generator=generator,
                    dtype=dtype,
                )
                payload.requires_grad_(True)
                scalar.requires_grad_(True)
                nodes = (
                    self.models.TensorNetworkNode(
                        payload,
                        (0, 9, 1),
                        "payload",
                    ),
                    self.models.TensorNetworkNode(
                        scalar,
                        (),
                        "scale",
                    ),
                )
                self._autograd_parity_for_nodes(
                    nodes,
                    (0, 1),
                    backend_params={
                        "target_peak_elements": 64,
                        "max_repeats": 2,
                        "methods": ("greedy",),
                        "seed": 11,
                    },
                    dtype=dtype,
                )


if __name__ == "__main__":
    unittest.main()
