"""Packed graph slicing must preserve operand order and all input gradients."""

from dataclasses import replace

import pytest
import torch

from flagquantum.runtime.executors.tensor_network import distributed_graph as dg
from flagquantum.runtime.executors.tensor_network.graph_replay import _Layout
from flagquantum.runtime.executors.tensor_network.sliced_tasks import (
    DistributedTNSliceTask,
)
from flagquantum.simulation.tensor_network.contraction import _slice_nodes
from flagquantum.simulation.tensor_network.models import TensorNetworkNode

pytestmark = pytest.mark.unit


def _task(i: int) -> DistributedTNSliceTask:
    return DistributedTNSliceTask(
        task_id=str(i),
        task_index=i,
        owner_rank=0,
        owner_node=0,
        owner_local_rank=0,
        assignments=((3, i), (7, 1)),
        estimated_flops=0,
        estimated_peak_bytes=0,
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_packed_multi_cut_snapshots_and_gradients(dtype: torch.dtype) -> None:
    x = torch.randn(3, 2, 3, dtype=dtype, requires_grad=True)
    y = torch.randn(2, dtype=dtype, requires_grad=True)
    nodes = (
        TensorNetworkNode(x.transpose(0, 2).conj(), (3, 7, 3), "left"),
        TensorNetworkNode(x, (4, 7, 3), "right"),
        TensorNetworkNode(y, (8,), "shared"),
    )
    tasks = tuple(_task(i) for i in range(3))
    layout = _Layout.from_nodes(nodes, training=True)
    with torch.inference_mode():
        indices = dg._packed_slice_indices(layout, tasks)
    assert len(indices) == len(tasks)
    packed = layout.pack(nodes, training=True)
    actual = []
    expected = []
    for task, index in zip(tasks, indices, strict=True):
        members = _slice_nodes(nodes, dict(task.assignments))
        expected.append(torch.cat([node.tensor.reshape(-1) for node in members]))
        actual.append(packed.index_select(0, index))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    seeds = [torch.randn_like(v) for v in expected]
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, y), seeds, retain_graph=True),
        torch.autograd.grad(expected, (x, y), seeds),
    )
    with pytest.raises(ValueError, match="layout"):
        layout.pack((replace(nodes[0], name="changed"), *nodes[1:]), training=True)


def test_large_index_table_falls_back_before_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes = (
        TensorNetworkNode(torch.ones(3, dtype=torch.complex64), (3,), "a"),
        TensorNetworkNode(torch.ones(2, dtype=torch.complex64), (7,), "b"),
    )
    layout = _Layout.from_nodes(nodes)
    monkeypatch.setattr(dg, "_MAX_INDEX_ELEMENTS", 10)
    assert len(dg._packed_slice_indices(layout, (_task(0), _task(1)))) == 2
    assert not dg._packed_slice_indices(layout, tuple(_task(i) for i in range(3)))
