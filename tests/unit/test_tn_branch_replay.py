"""Check exchanged subtree values and cotangents against full local trees."""

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network.branch_plan import plan_branches
from flagquantum.runtime.executors.tensor_network.branch_replay import _angle_signature
from flagquantum.runtime.executors.tensor_network.reverse_dag import (
    plan_explicit_tn_reverse_dag,
)
from flagquantum.runtime.executors.tensor_network.slice_replay import _Snapshot
from flagquantum.runtime.executors.tensor_network.sliced_reverse import _sliced_tn_dag
from flagquantum.simulation.tensor_network.contraction import _slice_nodes
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_owner_pullback_matches_sum_of_slice_pullbacks(dtype: torch.dtype) -> None:
    circuit = fq.Circuit(8, device="cpu", dtype=torch.complex128)
    for _ in range(3):
        for i in range(8):
            circuit.rx(i, theta=0.31 + i * 0.1)
            circuit.cx(i, (i + 1) % 8)
    plan = build_tensor_network_expectation(circuit, z=[0])
    cuts = (6, 7)
    sliced = plan.slicing_plan(sliced_labels=cuts)
    dag = _sliced_tn_dag(plan, sliced, None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    nodes = _slice_nodes(plan.nodes, {6: 0, 7: 0})
    keys = tuple(f"input:{i}" for i in range(len(nodes)))
    snap = _Snapshot(
        keys, tuple(n.tensor.shape for n in nodes), torch.Size(dag.values[-1].shape)
    )
    fixed = frozenset(
        k
        for k, node in zip(keys, plan.nodes, strict=True)
        if set(cuts).isdisjoint(node.labels)
    )
    world = 4
    split = plan_branches(dag, reverse, fixed, world, limit=64)
    assert split is not None
    assert set(split.owners) == set(range(world))
    records = [
        p.record
        for group in (split.upper, *split.lower)
        for batch in group
        for p in batch.pairs
    ]
    assert sorted(r.reverse_id for r in records) == sorted(
        r.reverse_id for r in reverse.records
    )
    assert all(split.operations(rank) < len(records) for rank in range(world))
    assert not plan_branches(dag, reverse, frozenset(keys), world)
    assert not plan_branches(dag, reverse, frozenset(), world)
    assert not plan_branches(dag, reverse, fixed, world, limit=0)
    generator = torch.Generator().manual_seed(361)
    for _ in range(2):
        blocks = []
        for k, shape in zip(keys, snap.shapes, strict=True):
            rows = 1 if k in fixed else world
            x = torch.randn(rows, shape.numel(), generator=generator, dtype=dtype) * 0.7
            blocks.append(x.expand(world, -1))
        packed = torch.cat(blocks, dim=1)
        # On CPU, collect one boundary at a time. A later pass substitutes
        # the exact sum, as the collective would between two CUDA graphs.
        sums: list[torch.Tensor] = []
        for phase in range(3):
            chunks: list[torch.Tensor] = []
            actual = []
            for rank, row in enumerate(packed):
                index = 0

                def exchange(
                    x: torch.Tensor,
                    phase: int = phase,
                    chunks: list[torch.Tensor] = chunks,
                    sums: list[torch.Tensor] = sums,
                ) -> torch.Tensor:
                    nonlocal index
                    i = index
                    index += 1
                    if i == phase:
                        chunks.append(x)
                    return sums[i] if i < phase else x

                actual.append(
                    split.execute(snap, rank, row, dag.output_value_id, exchange)[0]
                )
                assert index == 2
            if phase < 2:
                sums.append(torch.stack(chunks).sum(0))
        expected = [snap.execute(dag, reverse, row) for row in packed]
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a[0], b[0])
            got, want = snap.inputs(a[1:]), snap.inputs(b[1:])
            for key in set(keys) - fixed:
                torch.testing.assert_close(got[key], want[key])
        torch.testing.assert_close(
            torch.stack(actual).sum(0),
            torch.stack(expected).sum(0),
            rtol=1e-10,
            atol=1e-12,
        )


def test_branch_agreement_covers_rotation_values_and_optimizer_order() -> None:
    slots = torch.tensor([4, 1])
    angles = torch.tensor([1.0, 0.25], dtype=torch.float64, requires_grad=True)
    key = _angle_signature("grid", slots, angles)
    assert key and key == _angle_signature("grid", slots.clone(), angles.clone())
    assert key != _angle_signature("grid", slots.flip(0), angles)
    assert key != _angle_signature("other", slots, angles)
    changed = angles.detach().clone()
    changed[0] += torch.finfo(torch.float64).eps
    assert key != _angle_signature("grid", slots, changed)
    for invalid in (float("nan"), float("inf"), -float("inf")):
        changed[1] = invalid
        assert not _angle_signature("grid", slots, changed)


def test_cached_branches_check_current_group_before_sharing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from contextvars import ContextVar
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import branch_replay as br
    from flagquantum.runtime.executors.tensor_network import staged_replay as sr
    from flagquantum.runtime.executors.tensor_network.grid_replay import _GridReplay

    device = torch.device("cpu")
    cone, batch, slicing = Mock(), Mock(), Mock()
    batch.grid.real_rotations = False
    batch.indices = torch.tensor([1, 0])
    batch.angles.return_value = torch.tensor([0.1, 0.2], dtype=torch.float64)
    slicing.canonicalize_unit_extent_labels = False
    schedule, packing, plan = Mock(), Mock(), Mock()
    schedule.compact = None
    schedule.layout.tape_bytes = 128
    schedule.dag.values = [torch.tensor(0.0)]
    packing.constants = torch.zeros(1, dtype=torch.complex128)
    plan.shapes = (torch.Size([2, 4]), torch.Size([2, 2]))
    grid = _GridReplay(cone, batch.grid, schedule, packing, frozenset())
    cached = br._Capture(packing, schedule, 0, 8, plan, "token", Mock())
    monkeypatch.setattr(br, "_last", ContextVar("branch_test", default=cached))
    monkeypatch.setattr(br, "_replay_enabled", Mock(return_value=True))
    monkeypatch.setattr(br, "cuda_graph_device", Mock(return_value=nullcontext()))
    agree = Mock(side_effect=[True, False, True, True])
    event = Mock()
    event.elapsed_time.return_value = 0.2
    monkeypatch.setattr(sr, "cuda_current_stream", Mock())
    monkeypatch.setattr(sr, "cuda_timing_event", Mock(return_value=event))
    monkeypatch.setattr(sr, "record_cuda_event", Mock())
    sizes: list[int] = []
    first, second = object(), object()

    def reduce(tensor: torch.Tensor, *, group: object, op: object = None) -> None:
        sizes.append(tensor.nbytes)
        if op is not None:
            assert op == torch.distributed.ReduceOp.MIN
            assert bool(tensor)
            if group is first:
                tensor.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    probe = Mock(wraps=sr._fast_stage_link)
    monkeypatch.setattr(br, "_agree", agree)
    monkeypatch.setattr(br, "_fast_stage_link", probe)

    def prepare(nodes: int, group: object) -> _GridReplay | None:
        return br.prepare_branches(
            grid,
            Mock(),
            slicing,
            cone,
            batch,
            (((3, 0),),),
            0,
            8,
            group,
            device,
            node_count=nodes,
        )

    assert prepare(2, first) is grid
    probe.assert_called_once_with(device, first, 0.5, elements=24)
    assert prepare(2, second) is grid
    assert probe.call_count == 1
    accepted = prepare(2, second)
    assert accepted is not None and accepted.branches is not None
    assert accepted.branches.group is second
    assert accepted.branches.graphs is cached.graphs
    probe.assert_called_with(device, second, 0.5, elements=24)
    local = prepare(1, first)
    assert local is not None and local.branches is not None
    assert probe.call_count == 2
    assert sizes == [192, 192, 8] * 2
    packing.pack.assert_not_called()


def test_branch_capture_tracks_arithmetic_and_restores_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from contextvars import ContextVar
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import branch_replay as br
    from flagquantum.runtime.executors.tensor_network.cpu_pair import _grid_three_m
    from flagquantum.runtime.executors.tensor_network.grid_replay import _GridReplay

    cone, batch, slicing, schedule, packing = (Mock() for _ in range(5))
    batch.grid.real_rotations = False
    batch.indices = torch.tensor([0])
    batch.angles.return_value = torch.tensor([0.5], dtype=torch.float64)
    slicing.canonicalize_unit_extent_labels = False
    schedule.compact = None
    schedule.layout.tape_bytes = 128
    schedule.layout.elements = 1
    schedule.layout.keys = ("leaf",)
    schedule.source.inputs = (((3,), (2,)),)
    schedule.cuts = (3,)
    schedule.dag.values = [torch.tensor(0.0)]
    packing.constants = torch.zeros(1, dtype=torch.complex128)
    packing.pack.return_value = packing.constants.view(1, 1)
    grid = _GridReplay(cone, batch.grid, schedule, packing, frozenset())
    monkeypatch.setattr(br, "_last", ContextVar("capture_mode", default=None))
    monkeypatch.setattr(br, "_replay_enabled", Mock(return_value=True))
    monkeypatch.setattr(br, "cuda_graph_device", Mock(return_value=nullcontext()))
    monkeypatch.setattr(br, "plan_branches", Mock(return_value=Mock()))
    monkeypatch.setattr(br, "_capture_width", Mock(return_value=1))
    agree = Mock(return_value=True)
    monkeypatch.setattr(br, "_agree", agree)
    modes = []

    def capture(*args: object) -> object:
        modes.append(_grid_three_m.get())
        return Mock()

    monkeypatch.setattr(br, "_capture_segments", capture)

    def prepare(mode: bool, world: int = 8, nodes: int = 1) -> None:
        out = br.prepare_branches(
            grid,
            Mock(),
            slicing,
            cone,
            batch,
            (((3, 0),),),
            0,
            world,
            None,
            torch.device("cpu"),
            node_count=nodes,
            three_m=mode,
        )
        assert out is not None and out.branches is not None

    prepare(False)
    prepare(True)
    prepare(True)
    assert modes == [False, True]
    assert agree.call_args_list[0].args[0] != agree.call_args_list[1].args[0]
    assert agree.call_args_list[1].args[0] == agree.call_args_list[2].args[0]
    assert not _grid_three_m.get()
    prepare(False)
    assert modes == [False, True, False]

    probe = Mock(return_value=True)
    monkeypatch.setattr(br, "_fast_stage_link", probe)
    plan = Mock()
    plan.shapes = (torch.Size([16]),)
    monkeypatch.setattr(br, "plan_branches", Mock(return_value=plan))
    slicing.per_slice_cost = (1 << 28) - 1
    prepare(True, 16, 2)
    slicing.per_slice_cost += 1
    prepare(True, 16, 2)
    prepare(False, 16, 2)
    prepare(True, 8, 2)
    assert [c.args[2] for c in probe.call_args_list] == [0.5, 2.5, 0.5, 0.5]
    prepare(False)
    monkeypatch.setattr(
        br, "_capture_segments", Mock(side_effect=RuntimeError("capture"))
    )
    with pytest.raises(RuntimeError, match="capture"):
        prepare(True)
    assert not _grid_three_m.get()
