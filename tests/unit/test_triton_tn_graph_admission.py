"""Bounded CUDA Graph admission for Triton tensor networks."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.compute.local.contracts import MemorySnapshot
from flagquantum.compute.local.pytorch import CUDAGraphReplay
from flagquantum.runtime.executors.tensor_network import triton_replay
from flagquantum.runtime.executors.tensor_network.triton_replay import (
    _graph_memory_estimate,
    _graph_memory_limit,
)

pytestmark = pytest.mark.unit

GIB = 1024**3


def _device(monkeypatch: pytest.MonkeyPatch, total_gib: int) -> torch.device:
    runtime = SimpleNamespace(
        memory_snapshot=lambda _: MemorySnapshot(total_bytes=total_gib * GIB)
    )
    monkeypatch.setattr(
        triton_replay,
        "get_platform_runtime",
        lambda _: runtime,
    )
    return torch.device("cuda:0")


def test_graph_floor_admits_measured_small_pools(monkeypatch):
    device = _device(monkeypatch, 80)
    # Measured estimates of 0.77, 0.99 and 1.97 GiB with <=0.25 GiB outputs.
    assert _graph_memory_limit(device, GIB // 4) == 2 * GIB


def test_graph_limit_scales_with_output_and_caps_at_twenty_gib(monkeypatch):
    device = _device(monkeypatch, 80)
    assert _graph_memory_limit(device, GIB) == 5 * GIB
    assert _graph_memory_limit(device, 2 * GIB) == 10 * GIB
    assert _graph_memory_limit(device, 4 * GIB) == 20 * GIB
    assert _graph_memory_limit(device, 16 * GIB) == 20 * GIB


def test_graph_floor_is_bounded_by_device_memory(monkeypatch):
    device = _device(monkeypatch, 4)
    assert _graph_memory_limit(device, GIB // 4) == 4 * GIB // 3


def test_graph_estimate_tracks_live_peak_instead_of_all_intermediates():
    # Simulate a long sequence of four-element contractions. Summing every
    # intermediate would grow with the pair count; the graph pool depends on
    # the live operands, copies and one output.
    schedule = SimpleNamespace(
        shapes=((2, 2),) * 100,
        path=((0, 1),) * 99,
        layouts=(((), (), (1, 2, 2), (), (), ()),) * 99,
    )
    estimated_elements = _graph_memory_estimate(schedule, 8) * 2 // 3 // 8
    assert estimated_elements == 412


def test_graph_replay_can_return_a_contiguous_noncontiguous_output_copy():
    class Graph:
        def replay(self):
            pass

    output = torch.arange(24).reshape(2, 3, 4).permute(2, 0, 1)
    assert not output.is_contiguous()
    replay = CUDAGraphReplay(graph=Graph(), stream=None, output=output)

    preserved = replay._launch(None)
    packed = replay._launch(None, contiguous=True)

    assert preserved.stride() == output.stride()
    assert not preserved.is_contiguous()
    assert packed.is_contiguous()
    assert torch.equal(preserved, output)
    assert torch.equal(packed, output)
