"""Private-stream capture must always end before error handling."""

from unittest.mock import Mock

import pytest
import torch

from flagquantum.compute.local.pytorch import _capture_warmed_graph

pytestmark = pytest.mark.unit


def test_capture_cleanup_on_failure():
    graph = Mock()
    with (
        pytest.raises(RuntimeError, match="execution failed"),
        _capture_warmed_graph(graph),
    ):
        graph.capture_begin.assert_called_once_with(capture_error_mode="thread_local")
        raise RuntimeError("execution failed")
    graph.capture_end.assert_called_once_with()


def test_failed_begin_does_not_end_another_capture():
    graph = Mock()
    graph.capture_begin.side_effect = RuntimeError("busy")
    with pytest.raises(RuntimeError, match="busy"), _capture_warmed_graph(graph):
        pytest.fail("unreachable")
    graph.capture_end.assert_not_called()


@pytest.mark.gpu
@pytest.mark.triton
def test_parameter_replay_orders_unread_results_across_streams():
    import torch

    from flagquantum.compute.local.pytorch import capture_cuda_graph

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    owner = torch.cuda.Stream(device=device)
    other = torch.cuda.Stream(device=device)
    with torch.cuda.stream(owner):
        buffer = torch.zeros(1024, device=device)
        buffer.square()
        owner.synchronize()
        capture = capture_cuda_graph(device, (buffer,), buffer.square, warmed=True)
    assert capture is not None
    results = []
    # Queue updates before reading anything. Include consecutive direct calls,
    # private launches, and a return to the origin after each handoff.
    for i in range(48):
        stream = other if i % 4 == 2 else owner
        with torch.cuda.stream(stream):
            data = torch.full_like(buffer, float(i))
            results.append(capture.replay(upload=(buffer, data)))
            assert torch.cuda.current_stream() == stream
    owner.synchronize()
    other.synchronize()
    assert len({state.data_ptr() for state in results}) == len(results)
    for i, result in enumerate(results):
        torch.testing.assert_close(result, torch.full_like(result, float(i * i)))


@pytest.mark.gpu
@pytest.mark.triton
def test_direct_upload_recovers_after_failed_launch(monkeypatch):
    import torch

    from flagquantum.compute.local.pytorch import capture_cuda_graph

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    owner = torch.cuda.current_stream()
    buffer = torch.ones(1, device=device)
    buffer.square()
    owner.synchronize()
    capture = capture_cuda_graph(device, (buffer,), buffer.square, warmed=True)
    assert capture is not None

    def fail(_graph):
        assert torch.cuda.current_stream() == owner
        raise RuntimeError("injected launch failure")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda.CUDAGraph, "replay", fail)
        with pytest.raises(RuntimeError, match="injected launch failure"):
            capture.replay(upload=(buffer, torch.tensor([2.0])))
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        result = capture.replay(upload=(buffer, torch.tensor([3.0])))
        assert result.item() == 9
    assert capture.replay(upload=(buffer, torch.tensor([4.0]))).item() == 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("isolate", [False, True])
def test_graph_segments_rebind_inputs_and_interleaved_work(isolate: bool) -> None:
    from collections.abc import Callable

    from flagquantum.compute.local.graph_segments import _capture_segments
    from flagquantum.compute.local.pytorch import cuda_can_isolate_warmup

    if isolate and not cuda_can_isolate_warmup():
        pytest.skip("requires the native CUDA allocator")

    def execute(
        x: torch.Tensor, split: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        left = x.square()
        right = split(left) + x
        return split(right) - left

    x = torch.arange(37, device="cuda", dtype=torch.float64)
    graphs = _capture_segments(x, execute, isolate_warmup=isolate)
    assert len(graphs.graphs) == 3
    for offset in (1, 3, -2):

        def shift(t: torch.Tensor, delta: int = offset) -> None:
            t.add_(delta)

        payload = x + offset
        result = graphs.replay(payload, shift)
        torch.testing.assert_close(result, payload + 2 * offset)
        result.zero_()


@pytest.mark.parametrize(
    ("backend", "supported"), [("native", True), ("cudaMallocAsync", False)]
)
def test_isolated_warmup_requires_native_allocator(
    monkeypatch: pytest.MonkeyPatch, backend: str, supported: bool
) -> None:
    from flagquantum.compute.local.pytorch import cuda_can_isolate_warmup

    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: backend)
    monkeypatch.setattr(torch.cuda, "MemPool", Mock(), raising=False)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", Mock(), raising=False)
    assert cuda_can_isolate_warmup() is supported
    monkeypatch.delattr(torch.cuda, "use_mem_pool")
    assert not cuda_can_isolate_warmup()
