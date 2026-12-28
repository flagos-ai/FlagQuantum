"""Intermediate reductions must preserve the full contraction and its adjoints."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from flagquantum.runtime.executors.tensor_network.compiled_execution import (
    _StageSums,
    compile_tn_reverse_schedule,
)
from flagquantum.runtime.executors.tensor_network.slice_replay import _Snapshot
from flagquantum.runtime.executors.tensor_network.sliced_reverse import _slice_schedule
from flagquantum.runtime.executors.tensor_network.staged_cuts import (
    _independent_stages,
    _StagedCuts,
)
from flagquantum.simulation.tensor_network.contraction import (
    _pair_steps_from_dynamic_path,
    _slice_nodes,
)
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkExpectationPlan,
    TensorNetworkNode,
)

pytestmark = pytest.mark.unit


def test_rank_bits_are_reused_only_after_reducing_the_previous_pair() -> None:
    # Three independent binary cuts on an open chain. Each rank uses the
    # same bit three times, so either missing sum loses cross terms.
    labels = [(1,), (1, 2), (2, 3), (3, 4), (4, 5), (5,)]
    generator = torch.Generator().manual_seed(170)
    nodes = tuple(
        TensorNetworkNode(
            torch.randn(
                (2,) * len(keys),
                dtype=torch.float64,
                generator=generator,
                requires_grad=True,
            ),
            keys,
            str(i),
        )
        for i, keys in enumerate(labels)
    )
    pairs = [(0, 1), (0, 4), (0, 3), (0, 2), (0, 1)]
    full = _pair_steps_from_dynamic_path(nodes, (), pairs)
    specs = tuple((n.name, n.labels, tuple(n.tensor.shape)) for n in nodes)
    assert _independent_stages(specs, full, {0: (1,), 2: (3,), 4: (5,)})
    assert not _independent_stages(specs, full, {1: (1,), 2: (3,), 4: (5,)})
    expected = torch.einsum("a,ab,bc,cd,de,e->", *(n.tensor for n in nodes))
    expected.backward()
    sliced = _slice_nodes(nodes, {1: 0, 3: 0, 5: 0})
    path = _pair_steps_from_dynamic_path(sliced, (), pairs)
    cuts = _StagedCuts(((1,), (3,), (5,)), (0, 2), path)
    plan = TensorNetworkExpectationPlan(1, 1, sliced, (), (), ())
    sch = _slice_schedule(plan, path, 1, "quality_multistart")
    schedule = compile_tn_reverse_schedule(sch.dag, sch.reverse)
    ids = frozenset(sch.dag.operations[i].output_value_id for i in cuts.reductions)
    barrier = Barrier(2, timeout=10)
    parts = [torch.empty(0), torch.empty(0)]

    def run(rank: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        def exchange(x: torch.Tensor) -> torch.Tensor:
            parts[rank] = x
            barrier.wait()
            total = parts[0] + parts[1]
            barrier.wait()
            return total

        row = _slice_nodes(nodes, dict(cuts.assignment(rank)))
        packed = torch.cat([n.tensor.detach().reshape(-1) for n in row])
        snapshot = _Snapshot(
            sch.layout.keys,
            sch.layout.shapes,
            torch.Size([]),
            schedule,
            sums=_StageSums(ids, exchange),
        )
        value, reverse = snapshot.unpack(
            sch.reverse, snapshot.execute(sch.dag, sch.reverse, packed)
        )
        gradients = [torch.zeros_like(n.tensor) for n in nodes]
        for i, (n, g) in enumerate(zip(nodes, gradients, strict=True)):
            index = tuple(rank if k in (1, 3, 5) else slice(None) for k in n.labels)
            g[index] = reverse.input_cotangents[f"input:{i}"]
        return value, gradients

    with ThreadPoolExecutor(max_workers=2) as pool:
        (left, a), (right, b) = pool.map(run, (0, 1))
    torch.testing.assert_close(left + right, expected)
    for x, y, n in zip(a, b, nodes, strict=True):
        torch.testing.assert_close(x + y, n.tensor.grad)
