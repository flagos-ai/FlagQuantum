"""Contraction-width parity and integration tests.

Every reference width is produced by the unmodified ``cotengra==0.8.3``
package through ``array_contract_tree(..., optimize="greedy")``. PyTorch is
imported lazily so pure planning-core test discovery works without it.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

ctg = pytest.importorskip("cotengra")

if ctg.__version__ != "0.8.3":
    pytest.skip(
        "contraction-width parity tests require cotengra==0.8.3; "
        f"found {ctg.__version__!r}",
        allow_module_level=True,
    )

from cotengra import presets as ctg_presets
from cotengra.pathfinders import path_basic as ctg_path_basic

if ctg_presets.greedy_optimize._optimize_fn is not ctg_path_basic.optimize_greedy:
    raise RuntimeError(
        "contraction-width parity tests require cotengra's pure-Python "
        "greedy optimizer"
    )

pytestmark = pytest.mark.integration


class _ShapeOnlyTensor:
    """Tensor double exposing only the shape metadata width planning may read."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self._shape = shape

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(
            f"contraction width read unexpected tensor attribute {name!r}"
        )


class ContractionWidthCotengraParityTests(unittest.TestCase):
    """Exact parity for FlagQuantum's native contraction-width entry point."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            import torch
        except ImportError as error:
            raise unittest.SkipTest(
                "contraction-width integration tests require PyTorch"
            ) from error

        from flagquantum.simulation.tensor_network import (
            contraction_width,
            full_simplification,
            models,
            planning,
        )

        cls.torch = torch
        cls.contraction_width = contraction_width
        cls.full_simplification = full_simplification
        cls.models = models
        cls.planning = planning

    def make_nodes(
        self,
        specification: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
        *,
        device: str | Any = "cpu",
    ) -> tuple[Any, ...]:
        return tuple(
            self.models.TensorNetworkNode(
                self.torch.empty(shape, dtype=self.torch.float64, device=device),
                tuple(labels),
                f"node-{index}",
            )
            for index, (labels, shape) in enumerate(specification)
        )

    def reference_width(self, nodes: tuple[Any, ...]) -> float:
        tree = ctg.array_contract_tree(
            tuple(tuple(node.labels) for node in nodes),
            output=None,
            shapes=tuple(
                tuple(int(dim) for dim in node.tensor.shape)
                for node in nodes
            ),
            optimize="greedy",
        )
        return tree.contraction_width()

    def assert_width_parity(
        self,
        specification: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
        *,
        device: str | Any = "cpu",
    ) -> None:
        nodes = self.make_nodes(specification, device=device)
        expected = self.reference_width(nodes)
        actual = self.contraction_width.tensor_contraction_width(nodes)
        self.assertIs(type(actual), float)
        self.assertEqual(actual, expected)

    def test_single_leaf_historical_raw_size_matches_cotengra(self) -> None:
        cases = {
            "scalar": (((), ()),),
            "vector": (((0,), (2,)),),
            "repeated-index": (((0, 0), (2, 2)),),
            "rank-three": (((0, 1, 2), (2, 3, 4)),),
        }
        for name, specification in cases.items():
            with self.subTest(case=name):
                self.assert_width_parity(specification)

    def test_two_leaf_trivial_path_and_scalar_multi_leaf_parity(self) -> None:
        cases = {
            "two-scalars": (((), ()), ((), ())),
            "two-disconnected-vectors": (
                ((0,), (2,)),
                ((1,), (3,)),
            ),
            "two-connected-nonbinary": (
                ((0, 1), (2, 5)),
                ((1, 2), (5, 3)),
            ),
        }
        for name, specification in cases.items():
            with self.subTest(case=name):
                self.assert_width_parity(specification)

    def test_chain_ring_disconnected_and_hyperedge_networks_match_cotengra(
        self,
    ) -> None:
        cases = {
            "chain": (
                ((0, 1), (2, 3)),
                ((1, 2), (3, 5)),
                ((2, 3), (5, 7)),
                ((3, 4), (7, 2)),
            ),
            "ring": (
                ((0, 1), (2, 3)),
                ((1, 2), (3, 4)),
                ((2, 3), (4, 5)),
                ((3, 0), (5, 2)),
            ),
            "disconnected": (
                ((0, 1), (2, 3)),
                ((2, 3), (5, 7)),
                ((2, 4), (5, 4)),
                ((3, 5), (7, 6)),
            ),
            "hyperedge": (
                ((0, 3), (2, 5)),
                ((3, 1), (5, 7)),
                ((2, 3), (4, 5)),
            ),
        }
        for name, specification in cases.items():
            with self.subTest(case=name):
                self.assert_width_parity(specification)

    def test_repeated_indices_and_nonbinary_dimensions_match_cotengra(
        self,
    ) -> None:
        cases = {
            "disconnected-repeated-indices": (
                ((0, 0), (2, 2)),
                ((1, 1), (3, 3)),
            ),
            "trace-like-shared-chain": (
                ((0, 0, 1), (2, 2, 3)),
                ((1, 2, 2), (3, 4, 4)),
                ((2, 3, 3), (4, 5, 5)),
            ),
            "varying-nonbinary-dims": (
                ((0, 1), (1, 3)),
                ((1, 2), (3, 5)),
                ((2, 3), (5, 8)),
                ((3, 4), (8, 9)),
            ),
        }
        for name, specification in cases.items():
            with self.subTest(case=name):
                self.assert_width_parity(specification)

    def test_random_networks_match_cotengra_exactly(self) -> None:
        rng = random.Random(0xC07E6A + 5)
        for case in range(80):
            node_count = rng.randint(1, 9)
            label_count = rng.randint(0, node_count + 4)
            label_dims = {
                label: rng.randint(1, 7)
                for label in range(label_count)
            }
            specification = []
            for _ in range(node_count):
                rank = rng.randint(0, 5) if label_count else 0
                labels = tuple(
                    rng.randrange(label_count)
                    for _ in range(rank)
                )
                shape = tuple(label_dims[label] for label in labels)
                specification.append((labels, shape))
            with self.subTest(case=case):
                self.assert_width_parity(tuple(specification))

    def test_meta_tensors_match_cotengra_without_reading_storage(self) -> None:
        specification = (
            ((0, 1), (2, 3)),
            ((1, 2), (3, 5)),
            ((2, 3), (5, 7)),
            ((3, 4), (7, 2)),
        )
        nodes = self.make_nodes(specification, device="meta")
        self.assertTrue(all(node.tensor.is_meta for node in nodes))
        expected = self.reference_width(nodes)
        actual = self.contraction_width.tensor_contraction_width(nodes)
        self.assertIs(type(actual), float)
        self.assertEqual(actual, expected)

    def test_reads_only_node_shape_metadata(self) -> None:
        tensors = (
            _ShapeOnlyTensor((2, 3)),
            _ShapeOnlyTensor((3, 5)),
            _ShapeOnlyTensor((5, 2)),
        )
        labels = ((0, 1), (1, 2), (2, 0))
        nodes = tuple(
            self.models.TensorNetworkNode(tensor, node_labels, f"fake-{index}")
            for index, (tensor, node_labels) in enumerate(
                zip(tensors, labels, strict=True)
            )
        )
        expected = self.reference_width(nodes)
        actual = self.contraction_width.tensor_contraction_width(nodes)
        self.assertIs(type(actual), float)
        self.assertEqual(actual, expected)

    def test_wrapper_rejects_empty_invalid_and_nonpositive_inputs(self) -> None:
        width = self.contraction_width.tensor_contraction_width

        with self.assertRaises(ValueError) as caught:
            width(())
        self.assertEqual(
            str(caught.exception),
            "contraction width requires at least one tensor node",
        )

        mismatched = self.models.TensorNetworkNode(
            self.torch.empty((2, 3), device="meta"),
            (0,),
            "mismatch",
        )
        with self.assertRaises(ValueError) as caught:
            width((mismatched,))
        self.assertEqual(
            str(caught.exception),
            "Tensor-network node 'mismatch' has 1 labels for 2 dimensions.",
        )

        inconsistent = self.make_nodes(
            (
                ((7,), (2,)),
                ((7,), (3,)),
            ),
            device="meta",
        )
        with self.assertRaises(ValueError) as caught:
            width(inconsistent)
        self.assertEqual(
            str(caught.exception),
            "Inconsistent dimension for tensor-network label 7.",
        )

        zero_dimension = self.models.TensorNetworkNode(
            self.torch.empty((0,), device="meta"),
            (0,),
            "zero",
        )
        negative_dimension = self.models.TensorNetworkNode(
            _ShapeOnlyTensor((-1,)),
            (0,),
            "negative",
        )
        for nodes in ((zero_dimension,), (negative_dimension,)):
            with self.subTest(nodes=nodes):
                with self.assertRaises(ValueError) as caught:
                    width(nodes)
                self.assertEqual(
                    str(caught.exception),
                    "contraction width requires positive index dimensions",
                )

    def test_invalid_native_planner_width_is_rejected(self) -> None:
        nodes = self.make_nodes(
            (
                ((0, 1), (2, 3)),
                ((1, 2), (3, 5)),
                ((2, 0), (5, 2)),
            ),
            device="meta",
        )
        for invalid in (
            True,
            False,
            -1.0,
            float("nan"),
            float("inf"),
            "0.0",
        ):
            with self.subTest(width=invalid):
                fake_tree = SimpleNamespace(
                    contraction_width=lambda value=invalid: value
                )
                with mock.patch.object(
                    self.planning.GreedyOptimizer,
                    "search",
                    return_value=fake_tree,
                ):
                    with self.assertRaises(ValueError) as caught:
                        self.contraction_width.tensor_contraction_width(nodes)
                self.assertEqual(
                    str(caught.exception),
                    "contraction planner must return a finite nonnegative width",
                )

    def test_native_width_never_imports_cotengra(self) -> None:
        script = textwrap.dedent(
            """\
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
            from flagquantum.simulation.tensor_network.contraction_width import (
                tensor_contraction_width,
            )
            from flagquantum.simulation.tensor_network.models import (
                TensorNetworkNode,
            )

            nodes = (
                TensorNetworkNode(
                    torch.empty((2, 8), device="meta"),
                    (0, 10),
                    "a",
                ),
                TensorNetworkNode(
                    torch.empty((8, 8), device="meta"),
                    (10, 11),
                    "b",
                ),
                TensorNetworkNode(
                    torch.empty((8, 2), device="meta"),
                    (11, 1),
                    "c",
                ),
            )

            def assert_clean():
                loaded = sorted(
                    name
                    for name in sys.modules
                    if name == "cotengra" or name.startswith("cotengra.")
                )
                assert not loaded, loaded

            assert_clean()
            for subset in (nodes[:1], nodes[:2], nodes):
                width = tensor_contraction_width(subset)
                assert type(width) is float, type(width)
                assert width >= 0.0, width
            assert not blocker.hits, blocker.hits
            assert_clean()
            print("contraction-width-import-poison-ok")
            """
        )
        repository_root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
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
        self.assertIn("contraction-width-import-poison-ok", result.stdout)

    def test_simplify_wide_tensor_network_keeps_width_threshold_behavior(
        self,
    ) -> None:
        simplify = self.full_simplification.simplify_wide_tensor_network
        sentinel = ("simplified",)

        at_threshold = self.make_nodes(
            (
                ((0, 1), (64, 64)),
                ((1, 2), (64, 64)),
            ),
            device="meta",
        )
        self.assertEqual(
            self.contraction_width.tensor_contraction_width(at_threshold),
            12.0,
        )
        with mock.patch.object(
            self.full_simplification,
            "simplify_tensor_network",
            return_value=sentinel,
        ) as simplify_tensor_network:
            result = simplify(at_threshold, None, atol=0.25)
        self.assertEqual(result, at_threshold)
        simplify_tensor_network.assert_not_called()

        above_threshold = self.make_nodes(
            (
                ((0, 1), (128, 64)),
                ((1, 2), (64, 128)),
            ),
            device="meta",
        )
        self.assertGreater(
            self.contraction_width.tensor_contraction_width(above_threshold),
            12.0,
        )
        with mock.patch.object(
            self.full_simplification,
            "simplify_tensor_network",
            return_value=sentinel,
        ) as simplify_tensor_network:
            result = simplify(above_threshold, None, atol=0.25)
        self.assertEqual(result, sentinel)
        simplify_tensor_network.assert_called_once_with(
            above_threshold,
            (0, 2),
            atol=0.25,
        )


if __name__ == "__main__":
    unittest.main()
