"""Check the grid benchmark's circuit and validation without a CUDA runtime."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from benchmarks.runners.tn import grid_training as grid

pytestmark = pytest.mark.unit


def test_grid_layers_and_angles_repeat() -> None:
    edges = [pair for layer in range(4) for pair in grid._pairs(3, layer)]
    assert len(edges) == len(set(edges)) == 12
    assert all(b - a == 3 or (b == a + 1 and a // 3 == b // 3) for a, b in edges)
    device = torch.device("cpu")
    first, a = grid._grid(device, 4, 3, 29, 0.1)
    second, b = grid._grid(device, 4, 3, 29, 0.1)
    assert len(a) == 12 and all(p.requires_grad and p.dtype == torch.float64 for p in a)
    torch.testing.assert_close(torch.stack(a), torch.stack(b), atol=0, rtol=0)
    z = [0, 1, 2, 3]
    torch.testing.assert_close(first.expectation_ps(z=z), second.expectation_ps(z=z))


@pytest.mark.parametrize("error", [1e-6, float("nan")])
def test_grid_rejects_diverging_final_parameters(
    monkeypatch: pytest.MonkeyPatch, error: float
) -> None:
    for name in ("barrier", "broadcast", "all_reduce"):
        monkeypatch.setattr(torch.distributed, name, Mock())
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, Mock(return_value=0))
    calls = 0

    def train(
        circuit: object, parameters: list[torch.Tensor], **kwargs: object
    ) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls == 2:
            with torch.no_grad():
                parameters[-1].add_(error)
        return SimpleNamespace(
            losses=[0.0] * 6,
            nonfinite_parameter_gradient_count=0,
            step_records=[{"reverse": {}}],
        )

    monkeypatch.setattr(grid, "train_distributed_tensor_network", train)
    with pytest.raises(RuntimeError, match="diverged"):
        grid._measure(torch.device("cpu"), 4, 3, 29, 0.1)
    assert calls == 2


def test_grid_suite_selection() -> None:
    assert grid._cases([]) == grid._CASES
    assert grid._cases(["--deep"]) == grid._DEEP_CASES
    scaling = grid._cases(["--scaling"])
    assert scaling == ((100, 9, 398, 0.25), (64, 11, 397, 0.3))
    assert grid._cases(["--scaling", "--reverse"]) == scaling[::-1]
    with pytest.raises(SystemExit):
        grid._cases(["--scaling", "--deep"])
    streamed = grid._cases(["--streamed"])
    assert len(set(streamed)) == len(streamed) == 5
    assert {case[0] for case in streamed} == {64, 100}
    assert grid._cases(["--reverse", "--streamed"]) == streamed[::-1]
    with pytest.raises(SystemExit):
        grid._cases(["--deep", "--streamed"])
