"""Check fixed-path rank slicing against direct execution and cotengra."""

from itertools import product

import pytest
import torch

from benchmarks.runners.tn.slice_comparison import _reference_cut, _workload
from flagquantum.simulation.tensor_network.auto_slice import (
    plan_rank_slices,
    plan_reconfigured_slices,
)
from flagquantum.simulation.tensor_network.contraction import _slice_nodes
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.stages import execute_pair_steps

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("planner", [plan_rank_slices, plan_reconfigured_slices])
def test_auto_slice_execution(ranks: int, planner) -> None:
    p = _workload(8, torch.device("cpu"))
    steps = p.quality_greedy_path()
    s = planner(p.nodes, p.output_labels, steps, world_size=ranks, max_slices=ranks)
    assert s.n_slices == ranks
    assert not set(s.sliced_labels).intersection(p.output_labels)
    values = []
    for indices in product(*(range(dim) for dim in s.slice_shape)):
        nodes = _slice_nodes(p.nodes, dict(zip(s.sliced_labels, indices, strict=True)))
        values.append(execute_pair_steps(nodes, p.output_labels, s.contraction_path))
    torch.testing.assert_close(
        torch.stack(values).sum(0), execute_pair_steps(p.nodes, p.output_labels, steps)
    )


def test_nonbinary_cap_and_first_step_elimination() -> None:
    nodes = tuple(
        TensorNetworkNode(torch.randn(shape, dtype=torch.complex64), labels, str(i))
        for i, (shape, labels) in enumerate(
            [((2, 5), (0, 1)), ((5, 3), (1, 2)), ((3, 2), (2, 3))]
        )
    )
    p = TensorNetworkContractionPlan(2, 1, nodes, (0, 3), ())
    steps = p.quality_greedy_path()
    s = plan_rank_slices(nodes, p.output_labels, steps, world_size=2, max_slices=3)
    assert s.sliced_labels == (2,)
    with pytest.raises(ValueError, match="no internal cuts"):
        plan_rank_slices(nodes, p.output_labels, steps, world_size=2, max_slices=2)


@pytest.mark.parametrize("n", [20, 24, 28])
def test_rank_cost_against_cotengra(n: int) -> None:
    if pytest.importorskip("cotengra").__version__ != "0.8.3":
        pytest.skip("requires pinned reference")
    p = _workload(n, torch.device("cpu"))
    steps = p.quality_greedy_path()
    auto, ref, manual = [
        plan_rank_slices(
            p.nodes, p.output_labels, steps, world_size=2, sliced_labels=labels
        )
        for labels in (None, _reference_cut(p), (n + 1,))
    ]
    assert (
        auto.total_estimated_cost
        <= ref.total_estimated_cost
        < manual.total_estimated_cost
    )
    assert auto.peak_size == 1 << n


@pytest.mark.parametrize("n", [20, 24, 28])
def test_refinement_lowers_cost_without_raising_peak(n: int) -> None:
    p = _workload(n, torch.device("cpu"))
    args = (p.nodes, p.output_labels, p.quality_greedy_path())
    initial = plan_rank_slices(*args, world_size=2)
    refined = plan_reconfigured_slices(*args, world_size=2)
    assert refined.contraction_path_source == "rank_slice_subtree"
    assert refined.n_slices == initial.n_slices == 2
    assert refined.peak_bytes <= initial.peak_bytes
    assert refined.total_estimated_cost < initial.total_estimated_cost
    assert refined.baseline_estimated_cost == initial.baseline_estimated_cost
    assert refined.recomputation_factor == pytest.approx(
        refined.total_estimated_cost / initial.baseline_estimated_cost
    )


def test_reconfiguration_can_change_cuts_and_reject_regression() -> None:
    from unittest.mock import patch

    p = _workload(8, torch.device("cpu"))
    args = (p.nodes, p.output_labels, p.quality_greedy_path())
    initial = plan_rank_slices(*args, world_size=4)
    refined = plan_reconfigured_slices(*args, world_size=4)
    assert refined.sliced_labels != initial.sliced_labels
    assert refined == plan_reconfigured_slices(*args, world_size=4)
    with pytest.raises(ValueError, match="iterations"):
        plan_reconfigured_slices(*args, world_size=4, iterations=0)
    poor_path = ((0, 1),) * (len(p.nodes) - 1)
    with patch(
        "flagquantum.simulation.tensor_network.auto_slice._refine_path",
        return_value=poor_path,
    ):
        assert plan_reconfigured_slices(*args, world_size=4) == initial
