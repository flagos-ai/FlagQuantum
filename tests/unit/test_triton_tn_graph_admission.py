"""Bounded CUDA Graph admission for Triton tensor networks."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.compute.local.contracts import MemorySnapshot
from flagquantum.runtime.executors.tensor_network import triton_replay
from flagquantum.runtime.executors.tensor_network.triton_replay import (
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
    assert _graph_memory_limit(device, 2 * GIB) == 4 * GIB
    assert _graph_memory_limit(device, 4 * GIB) == 8 * GIB
    assert _graph_memory_limit(device, 16 * GIB) == 20 * GIB


def test_graph_floor_is_bounded_by_device_memory(monkeypatch):
    device = _device(monkeypatch, 4)
    assert _graph_memory_limit(device, GIB // 4) == 4 * GIB // 3
