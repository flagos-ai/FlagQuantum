"""Compare CUDA reductions and seeded path selection against exact host scores."""

import pytest
import torch

from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkNode,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.triton,
    pytest.mark.integration,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@pytest.mark.parametrize("width", [0, 1, 255, 256, 257, 1025])
def test_integer_reductions(width: int) -> None:
    from flagquantum.simulation.kernels.triton.numerics.path_scores import reduce_paths

    metrics = torch.arange(7 * 2 * width, dtype=torch.int64).reshape(7, 2, width)
    if width:
        metrics[:, 1, -1] += 2**53 + 1
        metrics[0, 0, 0] += 2**40
    expected = [
        [max(sizes, default=0), sum(costs), sum(sizes)]
        for sizes, costs in metrics.tolist()
    ]
    assert reduce_paths(metrics.to("cuda")).tolist() == expected


def test_seeded_device_selection_matches_host() -> None:
    nodes = tuple(
        TensorNetworkNode(torch.empty((2, 2), device="meta"), (i, i + 1), str(i))
        for i in range(9)
    )
    plan = TensorNetworkContractionPlan(10, 1, nodes, (0, 9), ())
    expected = plan.quality_multistart_path(repeats=32)
    assert (
        plan.quality_multistart_path(repeats=32, triton_device=torch.device("cuda"))
        == expected
    )


@pytest.mark.parametrize("width", [0, 257])
def test_compact_input_is_widened_before_accumulation(width: int) -> None:
    from flagquantum.simulation.kernels.triton.numerics.path_scores import reduce_paths

    value = 2**31 - 1
    metrics = torch.full((3, 2, width), value, dtype=torch.int32, device="cuda")
    scores = reduce_paths(metrics)
    assert scores.dtype == torch.int64
    assert (
        scores.tolist() == [[value if width else 0, width * value, width * value]] * 3
    )
