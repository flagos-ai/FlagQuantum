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


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_rank_bits_are_reused_only_after_reducing_the_previous_pair(
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _CheckpointTape,
    )

    monkeypatch.setattr(_CheckpointTape, "minimum_elements", 1)
    # Three independent binary cuts on an open chain. Each rank uses the
    # same bit three times, so either missing sum loses cross terms.
    labels = [(1,), (1, 2), (2, 3), (3, 4), (4, 5), (5,)]
    generator = torch.Generator().manual_seed(170)
    nodes = tuple(
        TensorNetworkNode(
            torch.randn(
                (2,) * len(keys),
                dtype=dtype,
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
    expected.real.backward()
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
            sums=_StageSums(ids, exchange, checkpoint_depth=4 if rank else 0),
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


def test_projected_stage_adjoint_restores_both_rank_bits() -> None:
    from flagquantum.runtime.executors.tensor_network.stage_projection import (
        _project_path,
    )

    # Each 4x4 transfer carries two binary labels across the preceding sum.
    # Their storage order differs from the bit significance of the rank.
    labels = [(1, 2), (1, 2, 3, 4), (3, 4, 5, 6), (5, 6)]
    generator = torch.Generator().manual_seed(194)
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
    full = _pair_steps_from_dynamic_path(nodes, (), [(0, 1), (2, 0), (1, 0)])
    specs = tuple((n.name, n.labels, tuple(n.tensor.shape)) for n in nodes)
    groups = ((1, 2), (4, 3), (5, 6))
    projection, path = _project_path(specs, (), full, [0, 1, 2], groups)
    cuts = _StagedCuts(groups, (0, 2), path, projection)
    expected = torch.einsum("ab,abcd,cdef,ef->", *(n.tensor for n in nodes))
    expected.backward()
    barrier = Barrier(4, timeout=15)
    parts = [torch.empty(0) for _ in range(4)]
    rows = []
    for rank in range(4):
        renamed, selectors, suffix = projection.bind(nodes, rank)
        torch.testing.assert_close(
            torch.cat([s.tensor.flatten() for s in selectors]), suffix.flatten()
        )
        rows.append(_slice_nodes(renamed, dict(cuts.assignment(rank))) + selectors)
    plan = TensorNetworkExpectationPlan(1, 1, rows[0], (), (), ())
    sch = _slice_schedule(plan, path, 1, "quality_multistart")
    schedule = compile_tn_reverse_schedule(sch.dag, sch.reverse)
    ids = frozenset(sch.dag.operations[i].output_value_id for i in cuts.reductions)

    def run(rank: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        def exchange(x: torch.Tensor) -> torch.Tensor:
            parts[rank] = x
            barrier.wait()
            total = torch.stack(parts).sum(0)
            barrier.wait()
            return total

        row = rows[rank]
        packed = torch.cat([n.tensor.detach().flatten() for n in row])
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
        grads = list(
            torch.autograd.grad(
                [n.tensor for n in row[: len(nodes)]],
                [n.tensor for n in nodes],
                [reverse.input_cotangents[f"input:{i}"] for i in range(len(nodes))],
            )
        )
        return value, grads

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(4)))
    torch.testing.assert_close(torch.stack([v for v, _ in results]).sum(), expected)
    for i, n in enumerate(nodes):
        torch.testing.assert_close(
            torch.stack([g[i] for _, g in results]).sum(0), n.tensor.grad
        )


def test_staged_replay_retains_only_bounded_matching_operand_stacks() -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _execute_validated_forward,
        _OperandStacks,
    )

    # Two independent dot products share one bucket. Their four FP64
    # vectors together occupy 1 MiB or 8 MiB respectively.
    for size in (32768, 262144):
        nodes = tuple(
            TensorNetworkNode(torch.ones(size, dtype=torch.float64), (i // 2,), str(i))
            for i in range(4)
        )
        path = _pair_steps_from_dynamic_path(nodes, (), [(0, 1), (0, 1), (0, 1)])
        plan = TensorNetworkExpectationPlan(1, 1, nodes, (), (), ())
        dag = _slice_schedule(plan, path, 1, "quality_multistart").dag
        inputs = {f"input:{i}": n.tensor for i, n in enumerate(nodes)}
        key = tuple(op.output_value_id for op in dag.operations[:2])
        for staged in (False, True):
            stacks: _OperandStacks = {key: None}
            sums = _StageSums(frozenset(key), lambda x: x * 2) if staged else None
            tape = _execute_validated_forward(
                dag, inputs, stacks=stacks, matrix_tape=True, sums=sums
            )
            assert (stacks[key] is not None) == (staged and size == 32768)
            assert (
                tape[dag.output_value_id].item() == (size * (2 if staged else 1)) ** 2
            )


def test_staged_candidate_requires_more_work_across_hosts() -> None:
    from flagquantum.runtime.executors.tensor_network.staged_replay import (
        _stage_candidate,
    )

    assert not _stage_candidate(1, (1 << 30) - 1)
    assert _stage_candidate(1, 1 << 30)
    assert not _stage_candidate(2, (1 << 34) - 1)
    assert _stage_candidate(2, 1 << 34)
    assert not _stage_candidate(4, 1 << 40)


@pytest.mark.parametrize(
    "ms,peer,budget",
    [
        (0.6, True, 1.0),
        (0.6, False, 1.0),
        (2.0, True, 1.0),
        (73.0, True, 128.0),
        (73.0, False, 128.0),
        (130.0, True, 128.0),
    ],
)
def test_staged_link_requires_unanimous_fast_ranks(
    monkeypatch: pytest.MonkeyPatch, ms: float, peer: bool, budget: float
) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import staged_replay as sr

    event = Mock()
    event.elapsed_time.return_value = ms
    monkeypatch.setattr(sr, "cuda_current_stream", Mock())
    monkeypatch.setattr(sr, "cuda_timing_event", Mock(return_value=event))
    monkeypatch.setattr(sr, "record_cuda_event", Mock())
    pg = object()
    sizes = []

    def reduce(x: torch.Tensor, *, group: object, op: object = None) -> None:
        assert group is pg
        sizes.append(x.nbytes)
        if op is not None:
            assert op == sr.dist.ReduceOp.MIN
            assert bool(x) == (ms <= budget)
            if not peer:
                x.zero_()

    monkeypatch.setattr(sr.dist, "all_reduce", reduce)
    assert sr._fast_stage_link(torch.device("cpu"), pg, budget) == (
        ms <= budget and peer
    )
    assert sizes == [8 << 20, 8 << 20, 8]


def test_cached_stage_slicing_requires_same_grid_and_placement() -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import staged_replay as sr

    captured = Mock()
    device = torch.device("cuda", 0)
    captured.graphs.buffer.device = device
    captured.rank = 1
    captured.world = 4
    grid = captured.grid
    token = sr._last_segments.set(None)
    try:
        assert sr.cached_stage_slicing(grid, 1, 4, device) is None
        sr._last_segments.set(captured)
        assert sr.cached_stage_slicing(grid, 1, 4, device) is captured.slicing
        assert sr.cached_stage_slicing(Mock(), 1, 4, device) is None
        assert sr.cached_stage_slicing(grid, 0, 4, device) is None
        assert sr.cached_stage_slicing(grid, 1, 8, device) is None
        assert sr.cached_stage_slicing(grid, 1, 4, torch.device("cuda", 1)) is None
    finally:
        sr._last_segments.reset(token)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_two_local_rows_exchange_only_their_sum(dtype: torch.dtype) -> None:
    from flagquantum.runtime.executors.tensor_network.staged_replay import (
        _sum_stage_rows,
    )

    labels = [(1, 2), (1, 2, 3), (3, 4, 5), (4, 5, 6), (6, 7, 8), (7, 8)]
    generator = torch.Generator().manual_seed(402)
    nodes = tuple(
        TensorNetworkNode(
            torch.randn(
                (2,) * len(keys), generator=generator, dtype=dtype, requires_grad=True
            ),
            keys,
            str(i),
        )
        for i, keys in enumerate(labels)
    )
    inputs = tuple(n.tensor for n in nodes)
    expected = torch.einsum("ab,abc,cde,def,fgh,gh->", *inputs)
    expected.real.backward()
    groups = ((1, 2), (4, 5), (7, 8))
    sliced = _slice_nodes(nodes, {k: 0 for group in groups for k in group})
    path = _pair_steps_from_dynamic_path(
        sliced, (), [(0, 1), (0, 4), (0, 3), (0, 2), (0, 1)]
    )
    cuts = _StagedCuts(groups, (0, 2), path, local_rows=2)
    plan = TensorNetworkExpectationPlan(1, 1, sliced, (), (), ())
    sch = _slice_schedule(plan, path, 1, "quality_multistart")
    schedule = compile_tn_reverse_schedule(sch.dag, sch.reverse)
    ids = frozenset(sch.dag.operations[i].output_value_id for i in cuts.reductions)
    barrier = Barrier(2, timeout=10)
    parts = [torch.empty(0), torch.empty(0)]

    def run(rank: int) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        def exchange(x: torch.Tensor) -> torch.Tensor:
            assert x.shape == (2,)
            parts[rank] = x
            barrier.wait()
            total = parts[0] + parts[1]
            barrier.wait()
            return total

        rows = [_slice_nodes(nodes, dict(row)) for row in cuts.assignments(rank)]
        packed = torch.stack(
            [torch.cat([n.tensor.flatten() for n in row]) for row in rows]
        )
        snapshot = _Snapshot(
            sch.layout.keys,
            sch.layout.shapes,
            torch.Size([]),
            schedule,
            sums=_StageSums(ids, lambda x: _sum_stage_rows(x, exchange)),
        )
        result = snapshot.execute_rows(sch.dag, sch.reverse, packed.detach())
        return result[:, 0].sum(), torch.autograd.grad(packed, inputs, result[:, 1:])

    with ThreadPoolExecutor(max_workers=2) as pool:
        (left, a), (right, b) = pool.map(run, (0, 1))
    torch.testing.assert_close(left + right, expected)
    for x, y, n in zip(a, b, nodes, strict=True):
        torch.testing.assert_close(x + y, n.tensor.grad)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_paired_grid_requires_isolated_warmup_and_headroom(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    packed = torch.empty(2, 8, dtype=dtype)
    gib = 1024**3
    free = (48 if packed.is_complex() else 26) * gib
    monkeypatch.setattr(replay, "cuda_free_bytes", lambda device: free)

    def width(size: int, wide: bool = True, isolate: bool = True) -> int:
        return replay._capture_width(
            packed, size, staged=True, wide=wide, isolate_warmup=isolate
        )

    assert width(16 * gib) == 2
    assert width(16 * gib + 1) == 0
    assert width(16 * gib, isolate=False) == 0
    assert width(16 * gib, wide=False) == 0
    free -= 1
    assert width(16 * gib) == 0
    # A smaller tape must not bypass the minimum headroom. At the
    # crossover a single extra byte requires rounding up, even for RY.
    free = (44 if packed.is_complex() else 24) * gib
    assert width(14 * gib) == 2
    crossover = (40 * gib * 4) // 11
    if not packed.is_complex():
        crossover -= crossover % 2
    assert width(crossover) == 2
    assert width(crossover + 1) == 0
    free -= 1
    assert width(14 * gib) == 0


@pytest.mark.parametrize(
    ("dtype", "minimum", "checkpoint"),
    [
        (torch.float64, 27, 0),
        (torch.complex128, 54, 0),
        (torch.float64, 20, 1),
        (torch.complex128, 40, 1),
        (torch.float64, 17, 2),
        (torch.complex128, 34, 2),
        (torch.float64, 14, 4),
        (torch.complex128, 28, 4),
    ],
)
def test_extended_capture_limits(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, minimum: int, checkpoint: int
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    gib = 1024**3
    free = minimum * gib
    monkeypatch.setattr(replay, "cuda_free_bytes", lambda device: free)

    def width(
        rows: int = 1,
        tape: int = 38 * 1024**3,
        isolated: bool = True,
        wide: bool = True,
    ) -> int:
        return replay._capture_width(
            torch.empty(rows, 8, dtype=dtype),
            tape,
            staged=True,
            wide=wide,
            isolate_warmup=isolated,
            extended=True,
            checkpoint_depth=checkpoint,
        )

    assert replay._checkpoint_depth(free, dtype == torch.float64) == checkpoint
    assert width() == 1
    assert width(rows=2) == 0
    assert width(tape=38 * gib + 1) == 0
    assert width(isolated=False) == 0
    assert width(wide=False) == 0
    free -= 1
    assert width() == 0


@pytest.mark.parametrize("depth", [0, 4])
def test_rebuilt_operands_are_reused_until_their_pullback(
    monkeypatch: pytest.MonkeyPatch,
    depth: int,
) -> None:
    from flagquantum.runtime.executors.tensor_network import compiled_execution as ce

    # A left-deep chain. Four missing products must cost four extra
    # multiplications in total, even though the first reverse needs all four.
    monkeypatch.setattr(ce._CheckpointTape, "minimum_elements", 1)
    labels = [(1,), (1, 2), (2, 3), (3, 4), (4, 5), (5,)]
    nodes = tuple(
        TensorNetworkNode(
            torch.randn((2,) * len(keys), dtype=torch.complex128, requires_grad=True),
            keys,
            str(i),
        )
        for i, keys in enumerate(labels)
    )
    path = _pair_steps_from_dynamic_path(
        nodes, (), [(0, 1), (0, 4), (0, 3), (0, 2), (0, 1)]
    )
    plan = TensorNetworkExpectationPlan(1, 1, nodes, (), (), ())
    sch = _slice_schedule(plan, path, 1, "quality_multistart")
    inputs = {f"input:{i}": n.tensor.detach() for i, n in enumerate(nodes)}
    sums = _StageSums(frozenset(), lambda x: x, checkpoint_depth=depth)
    tape = ce._execute_validated_forward(sch.dag, inputs, matrix_tape=True, sums=sums)
    assert isinstance(tape, ce._CheckpointTape)
    assert len(tape.recipes) == depth and tape.keys().isdisjoint(tape.recipes)
    rebuilt: list[str] = []
    missing = ce._CheckpointTape.__missing__

    def record(self: ce._CheckpointTape, key: str) -> torch.Tensor:
        rebuilt.append(key)
        return missing(self, key)

    monkeypatch.setattr(ce._CheckpointTape, "__missing__", record)
    gradients, _, _ = ce._propagate_compiled_cotangents(
        sch.dag, sch.reverse, tape, cpu_bmm=True, sums=sums
    )
    assert len(rebuilt) == depth and set(rebuilt) == set(tape.recipes)
    assert set(tape) == {sch.dag.output_value_id}
    torch.einsum("a,ab,bc,cd,de,e->", *(n.tensor for n in nodes)).real.backward()
    for i, n in enumerate(nodes):
        torch.testing.assert_close(gradients[f"input:{i}"], n.tensor.grad)


def test_structural_stage_rejection_preserves_rank_agreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock, call

    from flagquantum.runtime.executors.tensor_network import staged_replay as sr

    device = torch.device("cpu")
    group, cone, batch, plan, slicing = (Mock() for _ in range(5))
    batch.indices.device = device
    grid = batch.grid
    grid.order = (0, 1)
    grid.rotations = ((0,), (1,))
    grid.template.nodes = ()
    plan.nodes = (Mock(),)
    plan.nodes[0].tensor.device = device
    agree = Mock(return_value=False)
    partition = Mock(return_value=None)
    monkeypatch.setattr(sr, "_agree", agree)
    monkeypatch.setattr(sr, "staged_training_cuts", partition)
    token = sr._last_unpartitionable.set(None)
    try:
        # A call without a usable batch is transient.
        assert (
            sr.prepare_staged_grid(plan, slicing, cone, None, 0, 4, group, node_count=1)
            is None
        )
        assert not sr.lacks_stage_partition(grid, slicing, 4)
        for source in (plan, grid.template):
            assert (
                sr.prepare_staged_grid(
                    source, slicing, cone, batch, 0, 4, group, node_count=1
                )
                is None
            )
            assert sr.lacks_stage_partition(grid, slicing, 4)
        assert not sr.lacks_stage_partition(Mock(), slicing, 4)
        assert not sr.lacks_stage_partition(grid, Mock(), 4)
        assert not sr.lacks_stage_partition(grid, slicing, 8)
        partition.assert_called_once_with(plan, slicing, 4)
        assert agree.call_args_list == [call("", device, 4, group)] * 3
    finally:
        sr._last_unpartitionable.reset(token)
