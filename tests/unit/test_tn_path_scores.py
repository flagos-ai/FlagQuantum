"""Check host score packing and multistart selection without an accelerator."""

from collections.abc import Sequence

import pytest
import torch

from flagquantum.simulation.tensor_network import path_search as search
from flagquantum.simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkContractionPlan,
    TensorNetworkNode,
)

pytestmark = pytest.mark.unit


def _step(size: int, cost: int) -> PairContractionStep:
    return PairContractionStep(0, "a", "b", (), (), (), (), cost, size)


def _plan() -> TensorNetworkContractionPlan:
    nodes = tuple(
        TensorNetworkNode(torch.empty((2, 2), device="meta"), labels, str(i))
        for i, labels in enumerate(((0, 1), (1, 2), (1, 3), (4, 5)))
    )
    return TensorNetworkContractionPlan(6, 1, nodes, (0, 3, 4), ())


def test_pack_preserves_integer_scores_and_empty_shapes() -> None:
    paths = [
        (_step(7, 2**53 + 1), _step(3, 5)),
        (_step(7, 2**53), _step(4, 6)),
    ]
    metrics = search._pack_path_metrics(paths)
    assert metrics.dtype == torch.int64
    sizes, costs = metrics.unbind(1)
    scores = torch.stack((sizes.amax(1), costs.sum(1), sizes.sum(1)), dim=1)
    assert scores.tolist() == [list(search._path_score(path)) for path in paths]
    assert search._pack_path_metrics([]).shape == (0, 2, 0)
    assert search._pack_path_metrics([(), ()]).shape == (2, 2, 0)
    with pytest.raises(ValueError, match="equal lengths"):
        search._pack_path_metrics([(), paths[0]])


@pytest.mark.parametrize("step", [_step(2**62, 1), _step(1, 2**62), _step(-1, 0)])
def test_unsafe_reductions_fail_before_transfer(step: PairContractionStep) -> None:
    with pytest.raises(OverflowError, match="int64"):
        search._pack_path_metrics([(step, step)])


def test_selected_device_bypasses_host_cache_and_ties_keep_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan()
    expected = plan.quality_multistart_path(repeats=7)
    with pytest.raises(ValueError, match="CUDA"):
        plan.quality_multistart_path(repeats=7, triton_device=torch.device("cpu"))

    seen = []

    def score(
        paths: Sequence[Sequence[PairContractionStep]], device: torch.device
    ) -> list[list[int]]:
        assert device == torch.device("cuda:1")
        assert len(paths) == 8
        seen.extend(paths)
        return [[2, 2, 2]] + [[1, 1, 1]] * 7

    monkeypatch.setattr(search, "_triton_path_scores", score)
    result = plan.quality_multistart_path(
        repeats=7, triton_device=torch.device("cuda:1")
    )
    assert result is seen[1]
    assert plan.quality_multistart_path(repeats=7) is expected


@pytest.mark.parametrize(
    "metric,dtype",
    [(2**31 - 1, torch.int32), (2**31, torch.int64), (2**62 - 1, torch.int64)],
)
def test_storage_width_depends_on_the_largest_metric(
    metric: int, dtype: torch.dtype
) -> None:
    small = _step(0, 1)
    metrics = search._pack_path_metrics(
        [(small, small), (_step(metric, 1), _step(1, metric))]
    )
    assert metrics.is_contiguous()
    assert metrics.dtype == dtype
    assert metrics.tolist() == [[[0, 0], [1, 1]], [[metric, 1], [1, metric]]]


def test_negative_cost_in_wide_batch_and_empty_first_path() -> None:
    with pytest.raises(OverflowError, match="int64"):
        search._pack_path_metrics([(_step(2**32, -1),)])
    with pytest.raises(ValueError, match="equal lengths"):
        search._pack_path_metrics([(), (_step(1, 1),)])
