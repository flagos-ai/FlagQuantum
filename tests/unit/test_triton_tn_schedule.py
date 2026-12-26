"""Verify scheduling independently of CUDA and reject accidental CPU execution."""

from math import prod

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError
from flagquantum.simulation.kernels import real_imag
from flagquantum.simulation.tensor_network.local import build_local_tensor_network
from flagquantum.simulation.tensor_network.triton import execution as tn
from flagquantum.simulation.tensor_network.triton import wavefront as tn_wavefront

pytestmark = pytest.mark.unit


def _synthetic_fused_pair_inputs(c2: int):
    from flagquantum.simulation.tensor_network.triton.plan_builder import (
        PairStepMeta,
        build_fused_pair_plan,
        contiguous_strides,
    )

    if c2 not in (2, 4, 8):
        raise ValueError(f"unsupported synthetic c2 {c2}")
    outer = list(range(16))
    c1 = [16]
    c2_labels = list(range(17, 17 + c2.bit_length() - 1))
    n1 = [30, 31]
    n2 = [32, 33]
    big_labels = tuple(outer + c1 + c2_labels)
    gate1_labels = tuple(c1 + n1)
    mid_labels = tuple(outer + n1 + c2_labels)
    gate2_labels = tuple(c2_labels + n2)
    out_labels = tuple(outer + n1 + n2)
    big_shape = (2,) * len(big_labels)
    gate1_shape = (2,) * len(gate1_labels)
    mid_shape = (2,) * len(mid_labels)
    gate2_shape = (2,) * len(gate2_labels)
    out_shape = (2,) * len(out_labels)

    def layout(shape: tuple[int, ...]) -> tuple[object, ...]:
        axes = tuple(range(len(shape)))
        return (
            axes,
            axes,
            (1, 4, 2),
            shape,
            axes,
            ((), (4,), (2, 8), (1,)),
        )

    first = PairStepMeta(
        step=0,
        left=0,
        right=1,
        out=4,
        layout=layout(mid_shape),
        left_labels=big_labels,
        right_labels=gate1_labels,
        output_labels=mid_labels,
        left_shape=big_shape,
        right_shape=gate1_shape,
        output_shape=mid_shape,
        left_strides=contiguous_strides(big_shape),
        right_strides=contiguous_strides(gate1_shape),
        output_strides=contiguous_strides(mid_shape),
    )
    second = PairStepMeta(
        step=1,
        left=4,
        right=2,
        out=5,
        layout=layout(out_shape),
        left_labels=mid_labels,
        right_labels=gate2_labels,
        output_labels=out_labels,
        left_shape=mid_shape,
        right_shape=gate2_shape,
        output_shape=out_shape,
        left_strides=contiguous_strides(mid_shape),
        right_strides=contiguous_strides(gate2_shape),
        output_strides=contiguous_strides(out_shape),
    )
    fused = build_fused_pair_plan(first, second)
    initial_shapes = (big_shape, gate1_shape, gate2_shape, (1,))
    return (
        fused,
        (first.layout, second.layout),
        initial_shapes,
        (None, None),
        {0: first, 1: second},
    )


@pytest.mark.parametrize("c2,group", [(2, 2), (4, 2)])
def test_wavefront_fuses_gate_pairs_up_to_c2_four(c2: int, group: int) -> None:
    fused, layouts, shapes, hints, metas = _synthetic_fused_pair_inputs(c2)
    plan = tn._build_wavefront_plan(
        ((0, 1), (2, 0)),
        layouts,
        shapes,
        hints,
        metas,
        torch.complex64,
    )
    assert plan is not None
    assert plan.fused_pairs == 1
    operations = [operation for stage in plan.stages for operation in stage]
    assert len(operations) == 1
    operation = operations[0]
    assert isinstance(operation, tn._WaveFusedPair)
    assert operation.plan == fused
    assert operation.packed_n2
    assert operation.group == 4

    fp64 = tn._build_wavefront_plan(
        ((0, 1), (2, 0)),
        layouts,
        shapes,
        hints,
        metas,
        torch.complex128,
    )
    assert fp64 is not None
    fp64_operation = fp64.stages[-1][0]
    assert isinstance(fp64_operation, tn._WaveFusedPair)
    assert fp64_operation.packed_n2
    assert fp64_operation.group == 1


def test_gate_pair_configuration_tracks_output_stride_layout() -> None:
    from types import SimpleNamespace

    standard = SimpleNamespace(
        n1=8,
        output_n1=((0, 1), (1, 2)),
        output_n2=((0, 16), (1, 32)),
        output_outer=((0, 4),),
    )
    packed = SimpleNamespace(
        n1=8,
        output_n1=((0, 8), (1, 16)),
        output_n2=((0, 1), (1, 2)),
        output_outer=((0, 4),),
    )

    assert tn._gate_pair_configuration(standard, torch.complex64) == (False, 2)
    assert tn._gate_pair_configuration(packed, torch.complex64) == (True, 4)
    assert tn._gate_pair_configuration(standard, torch.complex128) == (False, 1)
    assert tn._gate_pair_configuration(packed, torch.complex128) == (True, 2)

    n1_four = SimpleNamespace(
        n1=4,
        output_n1=((0, 8), (1, 16)),
        output_n2=((0, 1), (1, 2)),
        output_outer=((0, 4),),
    )
    assert tn._gate_pair_configuration(n1_four, torch.complex128) == (True, 1)


def test_fp64_k8_launch_configuration_tracks_output_stride_order() -> None:
    from types import SimpleNamespace

    from flagquantum.simulation.tensor_network.triton.plan_builder import (
        GatePairLaunchConfiguration,
        gate_pair_launch_configuration,
    )

    common = {
        "c1": 4,
        "c2": 4,
        "n1": 4,
        "n2": 4,
    }
    n1_fast = SimpleNamespace(
        **common,
        output_n1=((0, 1), (1, 2)),
        output_n2=((0, 8), (1, 16)),
        output_outer=((0, 4),),
    )
    outer_fast = SimpleNamespace(
        **common,
        output_n1=((0, 4), (1, 8)),
        output_n2=((0, 16), (1, 32)),
        output_outer=((0, 1),),
    )
    packed = SimpleNamespace(
        **common,
        output_n1=((0, 8), (1, 16)),
        output_n2=((0, 1), (1, 2)),
        output_outer=((0, 4),),
    )
    other_shape = SimpleNamespace(
        **{**common, "c1": 2},
        output_n1=((0, 1), (1, 2)),
        output_n2=((0, 8), (1, 16)),
        output_outer=((0, 4),),
    )

    assert gate_pair_launch_configuration(
        n1_fast, torch.complex128
    ) == GatePairLaunchConfiguration(False, 2, 32, 1)
    assert gate_pair_launch_configuration(
        outer_fast, torch.complex128
    ) == GatePairLaunchConfiguration(False, 4, 128, 4)
    assert gate_pair_launch_configuration(
        packed, torch.complex128
    ) == GatePairLaunchConfiguration(True, 1, 32, 1)
    assert gate_pair_launch_configuration(
        other_shape, torch.complex128
    ) == GatePairLaunchConfiguration(False, 1, 32, 1)


def test_fusion_order_maximizes_matching_and_keeps_pairs_consecutive() -> None:
    from flagquantum.simulation.tensor_network.triton.fusion_order import (
        FusionEdge,
        dynamic_path_from_tree_order,
        maximum_matching,
        order_matched_blocks,
        tree_from_path,
    )

    path = ((0, 1),) * 5
    children, parent = tree_from_path(6, path)
    assert children == {
        6: (0, 1),
        7: (2, 3),
        8: (4, 5),
        9: (6, 7),
        10: (8, 9),
    }
    assert parent[6] == 9
    eligible = {
        child: FusionEdge(
            child=child,
            parent=up,
            c1=4,
            c2=4,
            n1=4,
            n2=4,
            group=2,
            packed_n2=True,
            mid_size=131072,
            out_size=65536,
        )
        for child, up in ((6, 9), (7, 9), (8, 10), (9, 10))
    }

    matching = maximum_matching(children, eligible)
    assert len(matching) == 2
    ordered = order_matched_blocks(6, children, matching)
    assert ordered[-1] == 10
    assert len(set(ordered)) == len(children)
    for child, up in matching:
        assert ordered.index(up) == ordered.index(child) + 1
        earlier = set()
        for node in ordered[: ordered.index(child) + 2]:
            earlier.add(node)
            for dependency in children[node]:
                assert dependency not in children or dependency in earlier

    rebuilt = dynamic_path_from_tree_order(6, children, ordered)
    rebuilt_children, _ = tree_from_path(6, rebuilt)

    def canonical(tree: dict[int, tuple[int, int]], node: int) -> str:
        if node not in tree:
            return str(node)
        left, right = tree[node]
        first, second = sorted((canonical(tree, left), canonical(tree, right)))
        return f"({first},{second})"

    assert canonical(rebuilt_children, 10) == canonical(children, 10)


def test_fusion_order_weighted_matching_prefers_ordinary_group2() -> None:
    from flagquantum.simulation.tensor_network.triton.fusion_order import (
        FusionEdge,
        fusion_edge_gain,
        maximum_matching,
        tree_from_path,
        weighted_matching,
    )

    children, _ = tree_from_path(6, ((0, 1),) * 5)

    def edge(child: int, parent: int, group: int, packed_n2: bool) -> FusionEdge:
        return FusionEdge(
            child=child,
            parent=parent,
            c1=4,
            c2=4,
            n1=4,
            n2=4,
            group=group,
            packed_n2=packed_n2,
            mid_size=131072,
            out_size=65536,
        )

    eligible = {
        6: edge(6, 9, 4, True),
        7: edge(7, 9, 2, False),
        8: edge(8, 10, 4, True),
        9: edge(9, 10, 2, False),
    }
    cardinality = maximum_matching(children, eligible)
    weighted = weighted_matching(children, eligible)
    assert len(cardinality) == len(weighted) == 2
    assert (6, 9) in cardinality
    assert weighted == {(7, 9), (8, 10)}
    weighted_gain = sum(fusion_edge_gain(eligible[child]) for child, _ in weighted)
    cardinality_gain = sum(
        fusion_edge_gain(eligible[child]) for child, _ in cardinality
    )
    assert weighted_gain == 1920
    assert weighted_gain > cardinality_gain
    assert weighted_matching(children, eligible) == weighted


def test_fusion_tree_budget_is_explicit_and_peak_is_hard() -> None:
    from flagquantum.simulation.tensor_network.triton.fusion_order import (
        fusion_tree_within_budget,
    )

    baseline = (1_000_000, 1_000_000, 1 << 16)
    assert fusion_tree_within_budget((1_080_000, 1_300_000, 1 << 16), baseline)
    assert not fusion_tree_within_budget((1_080_001, 1_000_000, 1 << 16), baseline)
    assert not fusion_tree_within_budget((1_000_000, 1_300_001, 1 << 16), baseline)
    assert not fusion_tree_within_budget(
        (1_000_000, 1_000_000, (1 << 16) + 1),
        baseline,
    )


def test_fusion_tree_shortlist_breaks_matching_ties_by_scalar_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import fusion_order

    masks = (1, 2, 4, 8, 16, 32)
    cheap = ((0, 1), (0, 1), (0, 1), (0, 1), (0, 1))
    expensive = ((1, 0), (1, 0), (1, 0), (1, 0), (1, 0))
    monkeypatch.setattr(
        fusion_order,
        "_fusion_tree_proxy",
        lambda _masks, path: (99, 12) if path is expensive else (4, 12),
    )
    monkeypatch.setattr(
        fusion_order,
        "_binary_path_cost",
        lambda _masks, path: (100, 50, 64) if path is expensive else (90, 40, 64),
    )

    ranked = fusion_order.rank_fusion_tree_paths(
        masks,
        [expensive, cheap],
        limit=1,
    )
    assert ranked == (cheap,)


def test_fusion_tree_proxy_rejects_overlapping_gates_and_large_c2() -> None:
    from flagquantum.simulation.tensor_network.triton.fusion_order import (
        _fusion_tree_proxy,
    )

    big = (1 << 20) - 1
    gate1 = 1 | (1 << 20)
    dummy = ((1 << 7) - 1) << 30
    path = ((0, 1), (2, 0), (0, 1))

    disjoint_gate2 = (1 << 1) | (1 << 21)
    assert _fusion_tree_proxy(
        (big, gate1, disjoint_gate2, dummy),
        path,
    ) == (1, 1)

    overlapping_gate2 = disjoint_gate2 | (1 << 20)
    assert _fusion_tree_proxy(
        (big, gate1, overlapping_gate2, dummy),
        path,
    ) == (0, 0)

    large_c2_gate2 = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 21)
    assert _fusion_tree_proxy(
        (big, gate1, large_c2_gate2, dummy),
        path,
    ) == (0, 0)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_prepare_orders_path_for_wavefront_fusions(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.simulation.tensor_network.triton.tree_refine import (
        _binary_masks,
        _path_cost,
    )

    width = 16
    state = torch.zeros((1, 1 << width), dtype=dtype)
    state[:, 0] = 1
    circuit = fq.Circuit(width, dtype=dtype, inputs=state)
    for layer in range(8):
        for qubit in range(width):
            circuit.ry(qubit, 0.1 * (qubit + 1) + 0.03 * layer).rz(
                qubit, 0.2 * (qubit + 1) + 0.02 * layer
            )
        for qubit in range(layer % 2, width - 1, 2):
            circuit.cx(qubit, qubit + 1)
    plan = build_local_tensor_network(circuit, device="cpu", dtype=dtype)

    with monkeypatch.context() as context:
        context.setattr(tn, "fusion_order_candidates", lambda *args: ())
        baseline = tn.prepare(plan)
    ordered = tn.prepare(plan)

    assert ordered.strategy.endswith("_fusion_ordered")
    assert ordered.path != baseline.path
    baseline_fused = 0 if baseline.wavefront is None else baseline.wavefront.fused_pairs
    ordered_fused = 0 if ordered.wavefront is None else ordered.wavefront.fused_pairs
    assert ordered_fused > baseline_fused
    baseline_batched = (
        0 if baseline.wavefront is None else baseline.wavefront.batched_ops
    )
    ordered_batched = 0 if ordered.wavefront is None else ordered.wavefront.batched_ops
    assert ordered_batched >= baseline_batched
    masks = _binary_masks(plan)
    assert masks is not None
    assert _path_cost(masks, ordered.path) == _path_cost(masks, baseline.path)
    baseline_live = tn._live_peak_elements(
        baseline.path, baseline.layouts, baseline.shapes
    )
    ordered_live = tn._live_peak_elements(ordered.path, ordered.layouts, ordered.shapes)
    assert ordered_live <= baseline_live + tn._FUSION_ORDER_LIVE_PEAK_SLACK

    explicit = tn.prepare(plan, baseline.path)
    assert explicit.path == baseline.path
    assert explicit.strategy == "explicit"

    monkeypatch.setattr(tn, "_multiply", torch.bmm)
    operands = tuple(node.tensor for node in plan.nodes)
    expected = baseline._replay(operands)
    actual = ordered._replay(operands)
    tolerance = 2e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


def test_wavefront_skips_gate_pairs_with_c2_eight() -> None:
    fused, layouts, shapes, hints, metas = _synthetic_fused_pair_inputs(8)
    assert fused.c2 == 8
    plan = tn._build_wavefront_plan(
        ((0, 1), (2, 0)),
        layouts,
        shapes,
        hints,
        metas,
        torch.complex64,
    )
    assert plan is None


def test_wavefront_preserves_path_order_when_depth_schedule_exceeds_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    large = 1 << 20
    initial_count = 19
    live = list(range(initial_count))
    path: list[tuple[int, int]] = []
    layouts: list[tuple[object, ...]] = []
    shapes = [(1,)] * initial_count

    def layout(size: int) -> tuple[object, ...]:
        return (
            (0,),
            (0,),
            (1, size, 1),
            (size,),
            (0,),
            ((), (1,), (1,)),
        )

    def append_pair(left: int, right: int, size: int) -> int:
        left_index = live.index(left)
        right_index = live.index(right)
        path.append(tuple(sorted((left_index, right_index))))
        layouts.append(layout(size))
        for index in sorted((left_index, right_index), reverse=True):
            live.pop(index)
        output = 10_000 + len(path) - 1
        live.append(output)
        return output

    # A depth-six chain ends in a fuse-eligible pair. Four unrelated
    # depth-two branches create large depth-one intermediates. Scheduling by
    # depth keeps those intermediates live with the chain and exceeds the
    # original path's peak, while original path order stays within it.
    produced = append_pair(0, 1, large)
    produced = append_pair(produced, 2, large + 1)
    produced = append_pair(produced, 3, large + 1)
    produced = append_pair(produced, 4, large + 1)
    produced = append_pair(produced, 5, 1)
    append_pair(produced, 6, 1)
    next_leaf = 7
    for _ in range(4):
        intermediate = append_pair(next_leaf, next_leaf + 1, large)
        append_pair(intermediate, next_leaf + 2, 1)
        next_leaf += 3

    # Metadata describes the fused step's right input as the large produced
    # tensor. Other candidates are rejected below so this test isolates the
    # memory fallback rather than lowering a real gate pair.
    metas = {
        step: SimpleNamespace(step=step, left_shape=(1,), right_shape=(1,))
        for step in range(len(path))
    }
    metas[4] = SimpleNamespace(
        step=4,
        left_shape=(1,),
        right_shape=(1 << 16,),
    )

    def build_pair(
        first: SimpleNamespace,
        second: SimpleNamespace,
        *,
        min_big_elements: int = 0,
    ) -> SimpleNamespace:
        del min_big_elements
        if (first.step, second.step) != (4, 5):
            raise ValueError("not an eligible pair")
        return SimpleNamespace(c2=2)

    monkeypatch.setattr(tn_wavefront, "build_fused_pair_plan", build_pair)
    monkeypatch.setattr(
        tn_wavefront,
        "gate_pair_launch_configuration",
        lambda plan, dtype: SimpleNamespace(
            group=1,
            packed_n2=False,
            tile=1,
            warps=1,
        ),
    )

    plan = tn_wavefront._build_wavefront_plan(
        tuple(path),
        tuple(layouts),
        tuple(shapes),
        (None,) * len(path),
        metas,
    )

    assert plan is not None
    assert plan.fused_pairs == 1
    assert plan.batch_count == 0
    assert plan.batched_ops == 0
    assert plan.peak_elements == plan.original_peak_elements
    assert len(plan.stages) == len(path) - 1
    assert all(len(stage) == 1 for stage in plan.stages)
    operation = plan.stages[4][0]
    assert isinstance(operation, tn_wavefront._WaveFusedPair)
    assert (operation.first_step, operation.second_step) == (4, 5)
    assert operation.big == initial_count + 3


def test_wavefront_batches_ready_path_operations_within_peak() -> None:
    large = 1 << 20
    initial_count = 3 + 12 * 3
    live = list(range(initial_count))
    path: list[tuple[int, int]] = []
    layouts: list[tuple[object, ...]] = []
    shapes = [(1,)] * initial_count

    def layout(size: int) -> tuple[object, ...]:
        return (
            (0,),
            (0,),
            (1, size, 1),
            (size,),
            (0,),
            ((), (1,), (1,), (size,)),
        )

    def append_pair(left: int, right: int, size: int) -> int:
        left_index = live.index(left)
        right_index = live.index(right)
        path.append(tuple(sorted((left_index, right_index))))
        layouts.append(layout(size))
        for index in sorted((left_index, right_index), reverse=True):
            live.pop(index)
        output = initial_count + len(path) - 1
        live.append(output)
        return output

    # Depth barriers would start all twelve shallow branches beside the large
    # chain value. Keeping path order lets the chain release that value
    # before each ready level of branches is collected into a batch.
    chain = append_pair(0, 1, large)
    append_pair(chain, 2, 1)
    leaf = 3
    for _ in range(12):
        branch = append_pair(leaf, leaf + 1, 64)
        append_pair(branch, leaf + 2, 1)
        leaf += 3

    plan = tn_wavefront._build_wavefront_plan(
        tuple(path),
        tuple(layouts),
        tuple(shapes),
        (None,) * len(path),
    )

    assert plan is not None
    assert plan.peak_elements <= plan.original_peak_elements
    assert plan.batch_count == 2
    assert plan.batched_ops == 24
    operations = [operation for stage in plan.stages for operation in stage]
    batch = next(
        operation
        for operation in operations
        if isinstance(operation, tn_wavefront._WaveBatch)
    )
    assert len(batch.steps) == 12
    assert len(operations) == len(path) - 22


def test_wavefront_keeps_a_memory_safe_subset_of_fusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    path = (
        (1, 7),
        (1, 10),
        (3, 9),
        (2, 3),
        (1, 7),
        (3, 4),
        (1, 6),
        (3, 4),
        (4, 5),
        (3, 5),
        (1, 3),
        (0, 2),
        (0, 2),
    )
    output_sizes = (
        2,
        16,
        64,
        16,
        2,
        4,
        256,
        2,
        16,
        1024,
        4,
        64,
        8,
    )
    layouts = tuple(
        (
            (0,),
            (0,),
            (1, size, 1),
            (size,),
            (0,),
            ((), (1,), (1,), (size,)),
        )
        for size in output_sizes
    )
    shapes = ((1 << 16,),) * 15
    metas = {
        step: SimpleNamespace(
            step=step,
            left_shape=(1 << 16,),
            right_shape=(1 << 16,),
        )
        for step in range(len(path))
    }

    monkeypatch.setattr(
        tn_wavefront,
        "build_fused_pair_plan",
        lambda first, second, *, min_big_elements=0: SimpleNamespace(c2=2),
    )
    monkeypatch.setattr(
        tn_wavefront,
        "build_fused_network_plan",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("reject")),
    )
    monkeypatch.setattr(
        tn_wavefront,
        "gate_pair_launch_configuration",
        lambda plan, dtype: SimpleNamespace(
            group=2,
            packed_n2=False,
            tile=1,
            warps=1,
        ),
    )

    plan = tn_wavefront._build_wavefront_plan(
        path,
        layouts,
        shapes,
        (None,) * len(path),
        metas,
    )

    assert plan is not None
    assert plan.fused_pairs == 1
    assert plan.fused_networks == 0
    assert plan.batch_count == 0
    assert plan.peak_elements <= plan.original_peak_elements
    assert sum(len(stage) for stage in plan.stages) == len(path) - 1
    covered = []
    for stage in plan.stages:
        for operation in stage:
            if isinstance(operation, tn_wavefront._WaveSingle):
                covered.append(operation.step)
            elif isinstance(operation, tn_wavefront._WaveFusedPair):
                covered.extend((operation.first_step, operation.second_step))
            else:
                pytest.fail(f"unexpected operation {operation!r}")
    assert sorted(covered) == list(range(len(path)))


def test_packed_stride_layout_matches_grouped_row_major_offsets() -> None:
    def offsets(
        shape: tuple[int, ...],
        strides: tuple[int, ...],
        packed: tuple[int, ...],
    ) -> list[int]:
        values = []
        for index in range(prod(shape)):
            remaining = index
            offset = 0
            for axis in packed:
                dimension = axis & 0xFFFFFFFF
                offset += (remaining % dimension) * (axis >> 32)
                remaining //= dimension
            values.append(offset)
        return values

    for shape, strides in (
        ((16, 8), (8, 1)),
        ((16, 8), (16, 1)),
        ((16, 8), (64, 1)),
    ):
        packed = tn._pack_stride_layout(shape, strides)
        assert packed is not None
        expected = [
            left * strides[0] + right * strides[1]
            for left in range(shape[0])
            for right in range(shape[1])
        ]
        assert offsets(shape, strides, packed) == expected
    contiguous = tn._pack_stride_layout((16, 8), (8, 1))
    assert contiguous == ((1 << 32) | 128,)
    assert tn._pack_stride_layout((3,) * 32, (1000,) * 32) is not None
    assert tn._pack_stride_layout((3,) * 33, (1000,) * 33) is None


def test_direct_batch_source_uses_address_table_for_separate_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tensors = tuple(
        torch.complex(
            torch.full((6,), float(index), dtype=torch.float64),
            torch.zeros(6, dtype=torch.float64),
        )
        .reshape(2, 3)
        .transpose(0, 1)
        for index in range(4)
    )
    plan = tn._WavefrontPlan((), 0, 0, 0, 0, 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    source = tn._direct_batch_source(
        plan,
        dict(enumerate(tensors)),
        {},
        (0, 1, 2, 3),
        (1, 0),
        6,
    )

    assert source is not None
    assert source.address_table
    assert source.tensor is tensors[0]
    assert source.indices.dtype == torch.int64
    assert source.indices.tolist() == [tensor.data_ptr() for tensor in tensors]
    assert source.layout == tn._pack_stride_layout((2, 3), (3, 1))


def test_direct_batch_source_rejects_mixed_strides_for_address_table() -> None:
    tensors = (
        torch.zeros((2, 3), dtype=torch.complex128),
        torch.zeros((2, 3), dtype=torch.complex128).transpose(0, 1),
    )
    plan = tn._WavefrontPlan((), 0, 0, 0, 0, 0)

    assert (
        tn._direct_batch_source(
            plan,
            dict(enumerate(tensors)),
            {},
            (0, 1),
            (0, 1),
            6,
        )
        is None
    )


def test_batch_address_cache_is_bounded_and_reuses_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = tn._WavefrontPlan((), 0, 0, 0, 0, 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    device = torch.device("cpu")

    tables = [
        tn._cached_batch_addresses(plan, device, (index,))
        for index in range(tn._MAX_BATCH_ADDRESS_TABLES)
    ]
    assert all(table is not None for table in tables)
    assert tn._cached_batch_addresses(plan, device, (0,)) is tables[0]
    assert (
        tn._cached_batch_addresses(plan, device, (tn._MAX_BATCH_ADDRESS_TABLES,))
        is None
    )
    assert len(plan._address_cache) == tn._MAX_BATCH_ADDRESS_TABLES


def test_pair_layout_orders_free_axes_by_physical_stride(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tn, "_multiply", torch.bmm)
    left = torch.arange(120.0, dtype=torch.float64).reshape(2, 3, 4, 5)
    left = left.permute(2, 1, 0, 3)
    right = torch.arange(30.0, dtype=torch.float64).reshape(5, 6)
    equation = "abcx,xd->abcd"
    layout = real_imag._canonical_bmm_layout(equation, left, right)
    assert layout is not None
    before = tn._pair_layout_descriptors(left, right, layout)

    reordered = tn._reorder_free_axes_by_stride(layout, left, right)
    after = tn._pair_layout_descriptors(left, right, reordered)

    assert before is not None and after is not None
    assert sum(len(group) for group in after) < sum(len(group) for group in before)
    assert reordered[0] == (2, 1, 0, 3)
    assert reordered[1] == (0, 1)
    assert reordered[3] == (2, 3, 4, 6)
    assert reordered[4] == (2, 1, 0, 3)
    assert reordered[5] == ((), (2, 3, 4), (5,), (6,))
    assert tn._reorder_free_axes_by_stride(reordered, left, right) == reordered

    expected = torch.einsum(equation, left, right)
    actual = tn._pair(left, right, reordered)
    assert actual.shape == (4, 3, 2, 6)
    torch.testing.assert_close(actual, expected)


def test_prepare_preserves_permuted_intermediate_strides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.models import (
        TensorNetworkContractionPlan,
        TensorNetworkNode,
    )

    tensors = (
        torch.arange(24.0, dtype=torch.float64).reshape(2, 3, 4),
        torch.arange(24.0, dtype=torch.float64).reshape(3, 4, 2),
        torch.arange(2.0, dtype=torch.float64).reshape(2, 1),
    )
    labels = ((0, 4, 1), (4, 1, 2), (2, 3))
    nodes = tuple(
        TensorNetworkNode(tensor, axes, str(index))
        for index, (tensor, axes) in enumerate(zip(tensors, labels, strict=True))
    )
    plan = TensorNetworkContractionPlan(
        n_qubits=1,
        bsz=1,
        nodes=nodes,
        output_labels=(0, 4, 3),
        path=(),
    )
    path = ((0, 1), (0, 1))
    schedule = tn.prepare(plan, path)
    from flagquantum.simulation.tensor_network.triton.tree_refine import (
        refine_binary_path,
    )

    assert refine_binary_path(plan, path) == (path, False)

    # The first pair returns a canonical buffer before restoring the logical
    # output order. Its real strides make the second pair swap right free axes.
    assert schedule.layouts[0][4] == (1, 0, 2)
    assert schedule.layouts[1][1] == (2, 1, 0)
    assert schedule.layouts[1][4] == (2, 1, 0)
    assert schedule.layouts[1][5][3] == (3, 2)

    monkeypatch.setattr(tn, "_multiply", torch.bmm)
    expected = torch.einsum("abc,bcd,de->abe", *tensors)
    torch.testing.assert_close(schedule._replay(tensors), expected)

    sliced = tn.prepare(plan, path, memory_limit=6 * tensors[0].element_size())
    assert sliced.slices > 1
    torch.testing.assert_close(sliced._replay(tensors), expected)


def test_step_metadata_uses_plan_output_order_on_final_pair() -> None:
    from flagquantum.simulation.tensor_network.contraction import (
        _pair_steps_from_dynamic_path,
    )
    from flagquantum.simulation.tensor_network.models import (
        TensorNetworkContractionPlan,
        TensorNetworkNode,
    )
    from flagquantum.simulation.tensor_network.triton.plan_builder import (
        collect_step_meta,
    )

    tensors = (
        torch.arange(24.0, dtype=torch.float64).reshape(2, 3, 4),
        torch.arange(24.0, dtype=torch.float64).reshape(3, 4, 2),
        torch.arange(2.0, dtype=torch.float64).reshape(2, 1),
    )
    labels = ((0, 4, 1), (4, 1, 2), (2, 3))
    nodes = tuple(
        TensorNetworkNode(tensor, axes, str(index))
        for index, (tensor, axes) in enumerate(zip(tensors, labels, strict=True))
    )
    plan = TensorNetworkContractionPlan(
        n_qubits=1,
        bsz=1,
        nodes=nodes,
        output_labels=(3, 0, 4),
        path=(),
    )
    path = ((0, 1), (0, 1))
    schedule = tn.prepare(plan, path)
    steps = _pair_steps_from_dynamic_path(plan.nodes, plan.output_labels, path)
    metas = collect_step_meta(plan, schedule.layouts, path, steps)

    assert metas[0].output_labels == tuple(steps[0].output_labels)
    assert metas[1].output_labels == plan.output_labels


@pytest.mark.parametrize(
    "c2,big_left,reverse_output",
    [(4, True, True), (4, False, True), (2, True, False)],
)
def test_fused_pair_plan_matches_bit_coordinate_kernel_semantics(
    c2: int, big_left: bool, reverse_output: bool
) -> None:
    from flagquantum.simulation.tensor_network.triton.plan_builder import (
        PairStepMeta,
        build_fused_pair_plan,
        contiguous_strides,
    )

    def rotated(rank: int, offset: int) -> tuple[int, ...]:
        axes = tuple(range(rank))
        return axes[offset:] + axes[:offset]

    generator = torch.Generator().manual_seed(907 + c2)
    outer = list(range(100, 104))
    c1 = [200, 201]
    c2_labels = [300] if c2 == 2 else [300, 301]
    n1 = [400, 401]
    n2 = [500, 501]
    big_canonical = [*outer, *c1, *c2_labels]
    gate1_canonical = [*c1, *n1]
    gate2_canonical = [*c2_labels, *n2]
    mid_canonical = (*outer, *n1, *c2_labels)
    out_canonical = [*outer, *n1, *n2]

    def operand(canonical_labels: list[int], permutation: tuple[int, ...]):
        storage = torch.randn(
            (2,) * len(canonical_labels),
            dtype=torch.complex128,
            generator=generator,
        )
        physical_labels = tuple(canonical_labels[index] for index in permutation)
        return storage, storage.permute(permutation), physical_labels

    big_base, big, big_labels = operand(big_canonical, rotated(len(big_canonical), 3))
    gate1_base, gate1, gate1_labels = operand(
        gate1_canonical, rotated(len(gate1_canonical), 1)
    )
    gate2_base, gate2, gate2_labels = operand(
        gate2_canonical, rotated(len(gate2_canonical), 2)
    )
    out_rank = len(out_canonical)
    out_order = (
        tuple(reversed(range(out_rank))) if reverse_output else rotated(out_rank, 2)
    )
    out_shape = (2,) * out_rank
    out_view = torch.empty(out_shape, dtype=torch.complex128).permute(out_order)
    out_labels = tuple(out_canonical[index] for index in out_order)

    mid_shape = (2,) * len(mid_canonical)
    identity = tuple(range(len(mid_shape)))
    first_layout = (
        identity,
        identity,
        (1, 4, 2),
        mid_shape,
        identity,
        ((), (4,), (2, 8), (1,)),
    )
    out_axes = tuple(range(out_rank))
    second_layout = (
        out_axes,
        out_axes,
        (1, 4, 2),
        out_shape,
        out_order,
        ((), (4,), (2, 8), (1,)),
    )
    if big_left:
        first = PairStepMeta(
            step=0,
            left=0,
            right=1,
            out=4,
            layout=first_layout,
            left_labels=big_labels,
            right_labels=gate1_labels,
            output_labels=mid_canonical,
            left_shape=tuple(big.shape),
            right_shape=tuple(gate1.shape),
            output_shape=mid_shape,
            left_strides=tuple(big.stride()),
            right_strides=tuple(gate1.stride()),
            output_strides=contiguous_strides(mid_shape),
        )
    else:
        first = PairStepMeta(
            step=0,
            left=1,
            right=0,
            out=4,
            layout=first_layout,
            left_labels=gate1_labels,
            right_labels=big_labels,
            output_labels=mid_canonical,
            left_shape=tuple(gate1.shape),
            right_shape=tuple(big.shape),
            output_shape=mid_shape,
            left_strides=tuple(gate1.stride()),
            right_strides=tuple(big.stride()),
            output_strides=contiguous_strides(mid_shape),
        )
    second = PairStepMeta(
        step=1,
        left=4,
        right=2,
        out=5,
        layout=second_layout,
        left_labels=mid_canonical,
        right_labels=gate2_labels,
        output_labels=out_labels,
        left_shape=mid_shape,
        right_shape=tuple(gate2.shape),
        output_shape=out_shape,
        left_strides=contiguous_strides(mid_shape),
        right_strides=tuple(gate2.stride()),
        output_strides=tuple(out_view.stride()),
    )
    plan = build_fused_pair_plan(first, second, min_big_elements=32)

    letters = {
        label: chr(ord("a") + index)
        for index, label in enumerate(
            sorted({*big_labels, *gate1_labels, *gate2_labels})
        )
    }

    def subscript(labels) -> str:
        return "".join(letters[label] for label in labels)

    logical_mid = torch.einsum(
        f"{subscript(big_labels)},{subscript(gate1_labels)}"
        f"->{subscript(mid_canonical)}",
        big,
        gate1,
    )
    expected = torch.einsum(
        f"{subscript(mid_canonical)},{subscript(gate2_labels)}"
        f"->{subscript(out_labels)}",
        logical_mid,
        gate2,
    )

    def mapped(coord: torch.Tensor, mapping) -> torch.Tensor:
        offset = torch.zeros_like(coord)
        for bit, stride in mapping:
            offset += ((coord >> bit) & 1) * stride
        return offset

    outer_coord = torch.arange(plan.patches)
    c1_coord = torch.arange(plan.c1)
    c2_coord = torch.arange(plan.c2)
    n1_coord = torch.arange(plan.n1)
    n2_coord = torch.arange(plan.n2)
    flat_big = big_base.reshape(-1)
    flat_gate1 = gate1_base.reshape(-1)
    flat_gate2 = gate2_base.reshape(-1)

    selected_big = flat_big[
        mapped(outer_coord, plan.input_outer)[:, None, None]
        + mapped(c1_coord, plan.input_c1)[None, :, None]
        + mapped(c2_coord, plan.input_c2)[None, None, :]
    ]
    selected_gate1 = flat_gate1[
        mapped(n1_coord, plan.gate1_n1)[:, None]
        + mapped(c1_coord, plan.gate1_c1)[None, :]
    ]
    first_result = torch.einsum("pab,na->pnb", selected_big, selected_gate1)
    selected_gate2 = flat_gate2[
        mapped(n2_coord, plan.gate2_n2)[:, None]
        + mapped(c2_coord, plan.gate2_c2)[None, :]
    ]
    kernel_result = torch.einsum("pnb,mb->pnm", first_result, selected_gate2)

    output_offsets = (
        mapped(outer_coord, plan.output_outer)[:, None, None]
        + mapped(n1_coord, plan.output_n1)[None, :, None]
        + mapped(n2_coord, plan.output_n2)[None, None, :]
    )
    assert torch.equal(
        torch.sort(output_offsets.reshape(-1)).values,
        torch.arange(out_view.numel()),
    )
    actual = torch.empty(out_view.numel(), dtype=torch.complex128)
    actual[output_offsets.reshape(-1)] = kernel_result.reshape(-1)

    big_strides = dict(zip(big_labels, big.stride(), strict=True))
    out_strides = dict(zip(out_labels, out_view.stride(), strict=True))

    def labels_for(mapping, strides: dict[int, int]) -> list[int]:
        return [
            next(label for label, stride in strides.items() if stride == target)
            for _, target in mapping
        ]

    outer_by_bit = labels_for(plan.input_outer, big_strides)
    n1_by_bit = labels_for(plan.output_n1, out_strides)
    n2_by_bit = labels_for(plan.output_n2, out_strides)
    coordinate_axes = [
        out_labels.index(label)
        for label in (
            *reversed(outer_by_bit),
            *reversed(n1_by_bit),
            *reversed(n2_by_bit),
        )
    ]
    expected_in_storage_order = expected.permute(coordinate_axes).reshape(-1)
    torch.testing.assert_close(
        actual, expected_in_storage_order, atol=1e-12, rtol=1e-12
    )


def test_pair_layout_cache_key_canonicalizes_global_label_renaming() -> None:
    left_shape = (2, 3, 4)
    right_shape = (3, 4, 5)
    renamed_key = tn._pair_layout_cache_key(
        (10, 20, 30),
        (20, 30, 40),
        (10, 20, 40),
        left_shape,
        right_shape,
    )
    original_key = tn._pair_layout_cache_key(
        (0, 4, 1),
        (4, 1, 2),
        (0, 4, 2),
        left_shape,
        right_shape,
    )
    assert renamed_key == original_key
    assert renamed_key != tn._pair_layout_cache_key(
        (10, 20, 30),
        (20, 30, 40),
        (10, 30, 40),
        left_shape,
        right_shape,
    )
    assert renamed_key[3:] == (left_shape, right_shape)
    assert real_imag._canonical_bmm_layout_by_labels(
        (0, 4, 1), (4, 1, 2), (0, 4, 2), left_shape, right_shape
    ) == real_imag._canonical_bmm_layout_by_labels(
        (10, 20, 30), (20, 30, 40), (10, 20, 40), left_shape, right_shape
    )


def test_canonical_layout_by_labels_keeps_reference_edge_semantics() -> None:
    assert (
        real_imag._canonical_bmm_layout_by_labels((0, 0), (0,), (0,), (2, 2), (2,))
        is None
    )
    assert (
        real_imag._canonical_bmm_layout_by_labels(
            (0, 1), (1, 2), (0, 2), (2, 3), (5, 4)
        )
        is None
    )
    duplicate_output = real_imag._canonical_bmm_layout_by_labels(
        (0, 1), (1, 2), (0, 0, 2), (2, 3), (3, 4)
    )
    assert duplicate_output is not None
    assert duplicate_output[4] == (0, 0, 2)
    with pytest.raises(ValueError, match="not in tuple"):
        real_imag._canonical_bmm_layout_by_labels((0,), (1,), (0, 1, 2), (2,), (3,))


@pytest.mark.parametrize("width", [1, 2, 5, 8])
def test_dynamic_positions_and_axes(
    monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    c = fq.Circuit(width)
    for q in range(width):
        c.ry(q, 0.1 * (q + 1)).rz(q, 0.2)
    for q in reversed(range(width - 1)):
        c.cx(q + 1, q)
    plan = build_local_tensor_network(c)
    values = tuple(n.tensor for n in plan.nodes)
    expected = fq.run(
        c, options=fq.ExecutionOptions(method="statevector", device="cpu")
    ).statevector()
    monkeypatch.setattr(tn, "_multiply", torch.bmm)
    for path in (None, ((1, 0),) * (len(values) - 1)):
        schedule = tn.prepare(plan, path)
        assert len(schedule.path) == len(values) - 1
        with pytest.raises(CapabilityError, match="CUDA"):
            schedule.contract(values)
        actual = schedule._replay(values)
        torch.testing.assert_close(actual.flatten(), expected.flatten())


def test_partial_and_invalid_path() -> None:
    plan = build_local_tensor_network(fq.Circuit(2).h(0).cx(0, 1))
    for path in ((), ((0, 0),), ((0, 5),)):
        with pytest.raises(ValueError):
            tn.prepare(plan, path)


def test_wide_scrambled_pairs_use_rank_safe_grouping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transposed operand above PyTorch's 25-dimensional copy limit must work."""
    rank = 28
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    output = ("a", "b")
    contracted = tuple(alphabet[2 : 2 + rank])
    left_labels = (output[0], *contracted)
    right_labels = (*reversed(contracted), output[1])
    extents = {label: 2 if index < 3 else 1 for index, label in enumerate(contracted)}
    left = torch.randn(
        [2 if label == output[0] else extents.get(label, 1) for label in left_labels]
    )
    right = torch.randn([extents.get(label, 1) for label in right_labels])
    equation = f"{''.join(left_labels)},{''.join(right_labels)}->{''.join(output)}"
    layout = real_imag._canonical_bmm_layout(equation, left, right)
    assert layout is not None
    assert right.ndim == rank + 1
    assert not right.permute(layout[1]).is_contiguous()

    group_axes = tn._group_axes
    grouped = []

    def recording_group_axes(tensor, permutation, shape):
        grouped.append((tensor.ndim, shape))
        return group_axes(tensor, permutation, shape)

    monkeypatch.setattr(tn, "_group_axes", recording_group_axes)
    monkeypatch.setattr(tn, "_multiply", torch.bmm)
    expected_right = right.reshape(2, 2, 2, 1).permute(2, 1, 0, 3)
    expected = torch.bmm(
        left.reshape(1, 2, 8), expected_right.reshape(1, 8, 1)
    ).squeeze(0)

    actual = tn._pair(left, right, layout)
    torch.testing.assert_close(actual, expected)
    assert [shape for _, shape in grouped] == [(1, 2, 8), (1, 8, 1)]

    grouped.clear()
    batched_left = left.unsqueeze(0).expand(2, *left.shape)
    batched_right = right.unsqueeze(0).expand(2, *right.shape)
    batched = tn._batched_pair(batched_left, batched_right, layout, lanes=2)
    torch.testing.assert_close(batched, torch.stack((expected, expected)))
    assert [shape for _, shape in grouped] == [
        (2, 2, 8),
        (2, 8, 1),
    ]


@pytest.mark.parametrize(
    "settings",
    [
        {"device": "flagos"},
        {"device": "cuda", "batch_size": 2},
    ],
)
def test_unsupported_routes_fail_before_launch(settings: dict) -> None:
    with pytest.raises(CapabilityError):
        fq.plan(
            fq.Circuit(2, bsz=settings.get("batch_size", 1)).h(0),
            options=fq.ExecutionOptions(
                backend="triton", method="tensor_network", **settings
            ),
        )


def test_tail_dp_keeps_peak_and_respects_explicit_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.contraction import (
        _dynamic_path_from_pair_steps,
    )

    c = fq.Circuit(16)
    for layer in range(4):
        for q in range(16):
            c.ry(q, 0.12 * q + layer).rz(q, 0.33)
        for q in range(layer % 2, 15, 2):
            c.cx(q, q + 1)
    plan = build_local_tensor_network(c)
    greedy = _dynamic_path_from_pair_steps(plan.nodes, plan.quality_greedy_path())
    explicit = tn.prepare(plan, greedy)
    optimized = tn.prepare(plan)
    assert explicit.path == greedy
    assert optimized.strategy.startswith("quality_greedy_tail_dp_rotated")
    assert optimized.path != greedy
    assert optimized.peak_elements <= explicit.peak_elements
    assert optimized.estimated_cost < explicit.estimated_cost
    operands = tuple(n.tensor for n in plan.nodes)
    monkeypatch.setattr(tn, "_multiply", torch.bmm)
    torch.testing.assert_close(
        optimized._replay(operands), explicit._replay(operands), atol=2e-6, rtol=2e-5
    )


def test_binary_tree_rotations_reduce_writes_without_raising_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.contraction import (
        _dynamic_path_from_pair_steps,
    )
    from flagquantum.simulation.tensor_network.triton.tail import _cost
    from flagquantum.simulation.tensor_network.triton.tree_refine import (
        _binary_masks,
        _refine_cached,
    )

    c = fq.Circuit(10)
    for layer in range(8):
        for q in range(10):
            c.ry(q, 0.13 * (q + 1) + 0.07 * layer).rz(q, -0.11 * (q + 1) + 0.05 * layer)
        for q in range(layer % 2, 9, 2):
            c.cx(q, q + 1)
    plan = build_local_tensor_network(c)
    greedy = _dynamic_path_from_pair_steps(plan.nodes, plan.quality_greedy_path())
    baseline = tn.prepare(plan, greedy)
    _refine_cached.cache_clear()
    rotated = tn.prepare(plan)
    assert rotated.strategy == "quality_greedy_rotated"
    assert rotated.path != greedy
    assert _refine_cached.cache_info().misses == 1
    assert tn.prepare(plan).path == rotated.path
    assert _refine_cached.cache_info().hits == 1
    assert rotated.peak_elements <= baseline.peak_elements
    masks = _binary_masks(plan)
    assert masks is not None
    products, writes, peak = _cost(list(masks), rotated.path)
    base_products, base_writes, base_peak = _cost(list(masks), greedy)
    assert peak <= base_peak
    assert products + 2 * writes < base_products + 2 * base_writes
    assert writes <= base_writes

    monkeypatch.setattr(tn, "_multiply", torch.bmm)
    operands = tuple(node.tensor for node in plan.nodes)
    expected = baseline._replay(operands)
    actual = rotated._replay(operands)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_binary_tree_rotations_skip_small_networks() -> None:
    from flagquantum.simulation.tensor_network.contraction import (
        _dynamic_path_from_pair_steps,
    )
    from flagquantum.simulation.tensor_network.triton.tree_refine import (
        refine_binary_path,
    )

    circuit = fq.Circuit(8)
    for layer in range(8):
        for q in range(8):
            circuit.ry(q, 0.13 * (q + 1) + 0.07 * layer).rz(
                q, -0.11 * (q + 1) + 0.05 * layer
            )
        for q in range(layer % 2, 7, 2):
            circuit.cx(q, q + 1)
    plan = build_local_tensor_network(circuit)
    greedy = _dynamic_path_from_pair_steps(plan.nodes, plan.quality_greedy_path())
    assert refine_binary_path(plan, greedy) == (greedy, False)


def test_batched_rotations_rebuild_every_dynamic_gate_and_gradient() -> None:
    from flagquantum.simulation.tensor_network.triton.rotations import RotationBatch

    def build(x: torch.Tensor):
        c = (
            fq.Circuit(3)
            .rx(0, x[0])
            .ry(1, x[1])
            .rz(2, x[2])
            .cx(1, 0)
            .ry(1, x[0])
            .rx(2, x[3])
        )
        return c.to_ir()

    first = build_local_tensor_network(build(torch.zeros(4)))
    template = torch.cat([n.tensor.flatten() for n in first.nodes])
    saved = template.clone()
    shapes = tuple(tuple(n.tensor.shape) for n in first.nodes)
    batch = RotationBatch.compile(
        build(torch.zeros(4)), (0, 1, 2, 4, 5), shapes, torch.device("cpu")
    )
    assert batch is not None
    assert (
        RotationBatch.compile(
            build(torch.zeros(4)), (0, 1, 2, 3, 4), shapes, torch.device("cpu")
        )
        is None
    )
    for sign in (-1, 1):
        x = (sign * torch.linspace(-0.36, 1.18, 4)).requires_grad_()
        a = batch.update(build(x), template)
        y = x.detach().clone().requires_grad_()
        b = torch.cat(
            [n.tensor.flatten() for n in build_local_tensor_network(build(y)).nodes]
        )
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(template, saved)
        weight = torch.linspace(0.01, 1.0, len(a))
        torch.testing.assert_close(
            torch.autograd.grad((a.real * weight + a.imag).sum(), x)[0],
            torch.autograd.grad((b.real * weight + b.imag).sum(), y)[0],
        )


def test_direct_rotation_slots_reuse_names_and_reject_expressions() -> None:
    from flagquantum.runtime._runtime_inputs import (
        RotationInputs,
        prepare_binding_template,
    )

    x, y = fq.Parameter("x"), fq.Parameter("y")

    def build(last):
        return fq.Circuit(2).rx(0, x).cx(0, 1).rz(1, y).ry(1, x).rx(0, last).to_ir()

    program = build(y)
    template = prepare_binding_template(program)
    assert template is not None
    assert template.rotation_slots == ((0, "x"), (2, "y"), (3, "x"), (4, "y"))
    inputs = RotationInputs(template, {"y": 0.75, "x": -0.25})
    assert inputs.by_instruction() == {0: -0.25, 2: 0.75, 3: -0.25, 4: 0.75}
    bound = inputs.materialize(program)
    assert all(
        bound.instructions[i].params["theta"] == v
        for i, v in inputs.by_instruction().items()
    )
    assert program.instructions[0].params["theta"] is x
    expr = prepare_binding_template(build(2 * y))
    assert expr is not None and not expr.rotation_slots
    program.instructions[0].params["theta"] = y
    assert not template.unchanged()


def test_fp64_admission_covers_cuda_statevector_and_tn(monkeypatch):
    from flagquantum.runtime import simulation_routes

    monkeypatch.setattr(simulation_routes, "_require_triton_cuda", lambda _: None)
    monkeypatch.setattr(
        "flagquantum.runtime.backend_registry.resolve_platform_device", torch.device
    )

    def opts(method):
        return fq.ExecutionOptions(
            backend="triton", device="cuda:0", method=method, precision="complex128"
        )

    circuit = fq.Circuit(2, dtype=torch.complex128).h(0).cx(0, 1)
    plan = fq.plan(circuit, options=opts("tensor_network"))
    assert plan.state_bytes == 64
    statevector_plan = fq.plan(circuit, options=opts("statevector"))
    assert statevector_plan.state_bytes == 64
    with pytest.raises(CapabilityError, match="complex64 only"):
        fq.plan(circuit, options=opts("stabilizer"))


def test_fp64_suffix_is_deterministic_and_bounded():
    from math import prod
    from random import Random

    from flagquantum.simulation.tensor_network.contraction import (
        _dynamic_path_from_pair_steps,
    )
    from flagquantum.simulation.tensor_network.local import (
        build_shape_only_tensor_network,
    )
    from flagquantum.simulation.tensor_network.triton.path_search import (
        _search_cached,
    )
    from flagquantum.simulation.tensor_network.triton.tail import _select_cached

    rng = Random(7)
    c = fq.Circuit(20)
    for _ in range(6):
        for q in range(20):
            c.ry(q, 0.1).rz(q, -0.2)
        order = list(range(20))
        rng.shuffle(order)
        for q in range(0, 20, 2):
            c.cx(order[q], order[q + 1])
    single = build_shape_only_tensor_network(c.to_ir(), dtype=torch.complex64)
    double = build_shape_only_tensor_network(c.to_ir(), dtype=torch.complex128)

    _select_cached.cache_clear()
    _search_cached.cache_clear()
    baseline = tn.prepare(single)
    selected = tn.prepare(double)
    assert "fp64" not in baseline.strategy
    assert selected.strategy == "quality_greedy_fp64_multistart_rotated"
    assert _select_cached.cache_info().misses == 2
    assert _search_cached.cache_info().misses == 2
    clone = build_shape_only_tensor_network(c.to_ir(), dtype=torch.complex128)
    assert selected.path == tn.prepare(clone).path
    assert _select_cached.cache_info().hits == 1
    assert _search_cached.cache_info().hits == 1
    greedy = _dynamic_path_from_pair_steps(double.nodes, double.quality_greedy_path())
    explicit = tn.prepare(double, greedy)
    assert explicit.strategy == "explicit"
    assert selected.peak_elements <= explicit.peak_elements
    assert selected.estimated_cost < explicit.estimated_cost
    assert sum(prod(x[2]) for x in selected.layouts) <= sum(
        prod(x[2]) for x in explicit.layouts
    )


def test_fp32_large_suffix_reduces_graph_memory():
    from math import prod
    from random import Random

    from flagquantum.simulation.tensor_network.local import (
        build_shape_only_tensor_network,
    )
    from flagquantum.simulation.tensor_network.triton.tail import select_tail
    from flagquantum.simulation.tensor_network.triton.tree_refine import (
        _binary_masks,
        _path_cost,
        refine_binary_path,
    )

    rng = Random(7)
    circuit = fq.Circuit(22)
    for _ in range(6):
        for q in range(22):
            circuit.ry(q, 0.1).rz(q, -0.2)
        order = list(range(22))
        rng.shuffle(order)
        for q in range(0, 22, 2):
            circuit.cx(order[q], order[q + 1])
    plan = build_shape_only_tensor_network(circuit.to_ir(), dtype=torch.complex64)
    schedule = tn.prepare(plan)
    assert schedule.strategy == "quality_greedy_fp32_multistart"
    masks = _binary_masks(plan)
    assert masks is not None
    incumbent, _ = select_tail(plan, tn._greedy_path(plan))
    incumbent, _ = refine_binary_path(plan, incumbent)
    before = _path_cost(masks, incumbent)
    after = _path_cost(masks, schedule.path)
    assert after[0] <= before[0]
    assert after[1] <= before[1]
    assert after[2] <= before[2]
    assert after == before
    assert sum(prod(x[2]) for x in schedule.layouts) * 8 < 512 * 1024**2
    assert tn.prepare(plan, schedule.path).strategy == "explicit"


def test_pruned_multistart_matches_reference_portfolio() -> None:
    from random import Random

    from flagquantum.simulation.tensor_network.triton.tail import _cost, _multistart

    def reference_candidate(
        live: list[int], bias: float, bonus: float, seed: int
    ) -> tuple[tuple[int, int], ...]:
        rng = Random(seed)
        active: list[int] = []
        masks = live.copy()
        sizes = [mask.bit_count() for mask in masks]
        edges: list[tuple[int, int, float]] = []

        def add(i: int) -> None:
            for j in active:
                common = (masks[i] & masks[j]).bit_count()
                if common:
                    width = sizes[i] + sizes[j] - 2 * common
                    score = width - bonus * common - bias * max(sizes[i], sizes[j])
                    edges.append((j, i, score))
            active.append(i)

        for i in range(len(live)):
            add(i)
        pairs = []
        while len(active) > 1:
            best = float("inf")
            if edges:
                for j, i, base in edges:
                    score = base + 1.5 * rng.random()
                    if score < best:
                        best = score
                        lo, hi = j, i
                edges = [
                    edge
                    for edge in edges
                    if edge[0] != lo
                    and edge[1] != lo
                    and edge[0] != hi
                    and edge[1] != hi
                ]
            else:
                lo, hi = sorted(sorted(active, key=sizes.__getitem__)[:2])
            pairs.append((active.index(lo), active.index(hi)))
            active.remove(hi)
            active.remove(lo)
            masks.append(masks[lo] ^ masks[hi])
            sizes.append(masks[-1].bit_count())
            add(len(masks) - 1)
        return tuple(pairs)

    def reference_multistart(
        masks: list[int], baseline: tuple[tuple[int, int], ...]
    ) -> tuple[tuple[int, int], ...]:
        products, writes, peak = _cost(masks, baseline)
        if products < 2**24:
            return baseline
        original = best = products + 2 * writes
        result = baseline
        for count in (22, 28, 36):
            cut = len(masks) - count
            if cut < 0:
                continue
            live = masks.copy()
            for i, j in baseline[:cut]:
                live.append(live.pop(max(i, j)) ^ live.pop(min(i, j)))
            old_products, old_writes, _ = _cost(live, baseline[cut:])
            for bias in (0.9, 1.1):
                for bonus in (0.5, 0.0):
                    for seed in (1, 2, 3):
                        candidate = reference_candidate(live, bias, bonus, seed)
                        work, size, high = _cost(live, candidate)
                        if high > peak or size > old_writes or work > old_products:
                            continue
                        score = original + work - old_products + 2 * (size - old_writes)
                        if score < best:
                            best = score
                            result = baseline[:cut] + candidate
        return result if 10 * best <= 9 * original else baseline

    rng = Random(20261225)
    eligible = changed = 0
    for index in range(128):
        nodes = rng.choice((22, 24, 28, 30, 36, 38))
        masks = [0] * nodes
        for axis in range(rng.randint(2 * nodes, 3 * nodes)):
            left, right = rng.sample(range(nodes), 2)
            bit = 1 << axis
            masks[left] |= bit
            masks[right] |= bit

        active = list(masks)
        baseline: list[tuple[int, int]] = []
        if index % 2:
            baseline = list(
                reference_candidate(masks, 1.1, 0.5, rng.randrange(1, 1000))
            )
        else:
            while len(active) > 1:
                i, j = sorted(rng.sample(range(len(active)), 2))
                baseline.append((i, j))
                active.append(active.pop(j) ^ active.pop(i))

        products = _cost(masks, baseline)[0]
        eligible += products >= 2**24
        expected = reference_multistart(masks, tuple(baseline))
        actual = _multistart(list(masks), tuple(baseline))
        assert actual == expected
        changed += expected != tuple(baseline)

    assert eligible >= 80
    assert changed >= 70


def test_binary_path_search_skips_small_networks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.contraction import (
        _dynamic_path_from_pair_steps,
    )
    from flagquantum.simulation.tensor_network.triton import path_search

    circuit = fq.Circuit(8)
    for q in range(8):
        circuit.ry(q, 0.1 * (q + 1)).rz(q, -0.2)
    for q in range(7):
        circuit.cx(q, q + 1)
    plan = build_local_tensor_network(circuit)
    path = _dynamic_path_from_pair_steps(plan.nodes, plan.quality_greedy_path())
    monkeypatch.setattr(
        path_search,
        "_search_cached",
        lambda *_args, **_kwargs: pytest.fail("small network entered search"),
    )
    assert path_search.search_binary_path(plan, path) == (path, False)


def test_binary_path_adjacency_matches_full_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = tn._binary_path_scan
    fallback_calls = 0

    def recording_fallback(masks):
        nonlocal fallback_calls
        fallback_calls += 1
        return fallback(masks)

    monkeypatch.setattr(tn, "_binary_path_scan", recording_fallback)
    cases = (
        (3, 6, 12, 24, 0),
        (1, 4, 2, 1, 4, 2),
        (3, 5, 9, 0),
        (1, 1, 1 << 100, 1 << 100),
    )
    for masks in cases:
        expected = fallback(list(masks))
        assert tn._binary_path(list(masks)) == expected
    assert fallback_calls == 2


def test_explicit_path_bypasses_binary_path_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.contraction import (
        _dynamic_path_from_pair_steps,
    )

    circuit = fq.Circuit(8)
    for q in range(8):
        circuit.ry(q, 0.1 * (q + 1)).rz(q, -0.2)
    for q in range(7):
        circuit.cx(q, q + 1)
    plan = build_local_tensor_network(circuit)
    path = _dynamic_path_from_pair_steps(plan.nodes, plan.quality_greedy_path())
    monkeypatch.setattr(
        tn,
        "search_binary_path",
        lambda *_args, **_kwargs: pytest.fail("explicit path entered search"),
    )
    schedule = tn.prepare(plan, path)
    assert schedule.path == path
    assert schedule.strategy == "explicit"


@pytest.mark.parametrize(
    "masks,incumbent,candidate",
    [
        (
            (52, 13, 34, 1, 26),
            ((0, 1), (0, 1), (0, 1), (0, 1)),
            ((0, 4), (0, 2), (0, 2), (0, 1)),
        ),
        (
            (20, 17, 9, 2, 14),
            ((0, 3), (0, 3), (0, 1), (0, 1)),
            ((0, 2), (0, 3), (0, 1), (0, 1)),
        ),
        (
            (4, 16, 26, 13, 3),
            ((0, 2), (0, 3), (0, 1), (0, 1)),
            ((0, 2), (1, 3), (1, 2), (0, 1)),
        ),
    ],
)
def test_binary_path_search_rejects_individual_metric_regressions(
    monkeypatch: pytest.MonkeyPatch,
    masks: tuple[int, ...],
    incumbent: tuple[tuple[int, int], ...],
    candidate: tuple[tuple[int, int], ...],
) -> None:
    from flagquantum.simulation.tensor_network.triton import path_search

    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 1)
    monkeypatch.setattr(
        path_search,
        "_randomized_binary_path",
        lambda *_args, **_kwargs: candidate,
    )
    monkeypatch.setattr(
        path_search,
        "_select_search_masks",
        lambda _masks, path: (path, "quality_greedy"),
    )
    result, changed = path_search._search_cached.__wrapped__(masks, incumbent, False)
    assert result == incumbent
    assert not changed


def test_binary_path_search_accepts_pareto_improvement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import path_search

    masks = (10, 5, 19, 0, 28)
    incumbent = ((0, 1), (0, 1), (0, 1), (0, 1))
    candidate = ((0, 1), (0, 3), (1, 2), (0, 1))
    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 1)
    monkeypatch.setattr(
        path_search,
        "_randomized_binary_path",
        lambda *_args, **_kwargs: candidate,
    )
    monkeypatch.setattr(
        path_search,
        "_select_search_masks",
        lambda _masks, path: (path, "quality_greedy"),
    )
    result, changed = path_search._search_cached.__wrapped__(masks, incumbent, False)
    assert result == candidate
    assert changed


def test_binary_path_search_stops_after_unchanged_early_trials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import path_search

    masks = (10, 5, 19, 0, 28)
    incumbent = ((0, 1), (0, 1), (0, 1), (0, 1))
    candidate = ((0, 1), (0, 2), (0, 1), (0, 1))
    seeds = []

    def randomized(*_args, **kwargs):
        seeds.append(kwargs["seed"])
        return candidate

    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 8)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_EARLY_STOP_TRIALS", 2)
    monkeypatch.setattr(path_search, "_randomized_binary_path", randomized)
    monkeypatch.setattr(
        path_search,
        "_select_search_masks",
        lambda _masks, path: (path, "quality_greedy"),
    )
    result, changed = path_search._search_cached.__wrapped__(masks, incumbent, False)
    assert result == incumbent
    assert not changed
    assert seeds == [0, 1]


def test_binary_path_search_continues_after_early_improvement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import path_search

    masks = (10, 5, 19, 0, 28)
    incumbent = ((0, 1), (0, 1), (0, 1), (0, 1))
    intermediate = ((0, 2), (2, 3), (0, 1), (0, 1))
    best = ((0, 2), (2, 3), (0, 2), (0, 1))

    def randomized(*_args, **kwargs):
        return best if kwargs["seed"] >= 2 else intermediate

    def search(full_budget: bool, trials: list[int]):
        seeds = []

        def record(*_args, **kwargs):
            seeds.append(kwargs["seed"])
            return randomized(*_args, **kwargs)

        monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 8)
        monkeypatch.setattr(
            path_search,
            "BINARY_SEARCH_EARLY_STOP_TRIALS",
            8 if full_budget else 2,
        )
        monkeypatch.setattr(path_search, "_randomized_binary_path", record)
        monkeypatch.setattr(
            path_search,
            "_select_search_masks",
            lambda _masks, path: (path, "quality_greedy"),
        )
        result = path_search._search_cached.__wrapped__(masks, incumbent, False)
        trials.extend(seeds)
        return result

    full_trials: list[int] = []
    early_trials: list[int] = []
    full = search(True, full_trials)
    early = search(False, early_trials)
    assert full_trials == list(range(8))
    assert early_trials == list(range(8))
    assert early == full == (best, True)


def test_binary_path_search_disables_early_stop_for_small_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import path_search

    masks = (10, 5, 19, 0, 28)
    incumbent = ((0, 1), (0, 1), (0, 1), (0, 1))
    candidate = ((0, 1), (0, 2), (0, 1), (0, 1))
    seeds = []

    def randomized(*_args, **kwargs):
        seeds.append(kwargs["seed"])
        return candidate

    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 4)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_EARLY_STOP_TRIALS", 24)
    monkeypatch.setattr(path_search, "_randomized_binary_path", randomized)
    monkeypatch.setattr(
        path_search,
        "_select_search_masks",
        lambda _masks, path: (path, "quality_greedy"),
    )
    result, changed = path_search._search_cached.__wrapped__(masks, incumbent, False)
    assert result == incumbent
    assert not changed
    assert seeds == [0, 1, 2, 3]


def test_binary_path_search_limits_exact_suffix_dp_to_top_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import path_search, tail

    masks = (10, 5, 19, 0, 28)
    incumbent = ((0, 1), (0, 1), (0, 1), (0, 1))
    candidate = ((0, 2), (2, 3), (0, 2), (0, 1))
    calls = 0
    original = path_search._select_search_masks

    def select(masks, path):
        nonlocal calls
        calls += 1
        return original(masks, path)

    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 6)
    monkeypatch.setattr(path_search, "BINARY_SEARCH_SUFFIX_CANDIDATES", 2)
    monkeypatch.setattr(
        path_search,
        "_randomized_binary_path",
        lambda *_args, **_kwargs: candidate,
    )
    monkeypatch.setattr(path_search, "_select_search_masks", select)
    result, changed = path_search._search_cached.__wrapped__(masks, incumbent, False)
    assert result == candidate
    assert changed
    assert calls == 2
    assert tail.TAIL_DP_WINDOW == 11


def test_binary_path_search_keeps_strictly_better_raw_refinement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import path_search

    masks = (10, 5, 19, 0, 28)
    incumbent = ((0, 1), (0, 1), (0, 1), (0, 1))
    candidate = ((0, 2), (2, 3), (0, 2), (0, 1))
    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 1)
    monkeypatch.setattr(
        path_search,
        "_randomized_binary_path",
        lambda *_args, **_kwargs: candidate,
    )
    monkeypatch.setattr(
        path_search,
        "_select_search_masks",
        lambda _masks, _path: (incumbent, "quality_greedy"),
    )
    result, changed = path_search._search_cached.__wrapped__(masks, incumbent, False)
    assert result == candidate
    assert changed


def test_binary_path_search_preserves_suffix_winner_on_equal_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import path_search

    masks = (10, 5, 19, 0, 28)
    incumbent = ((0, 1), (0, 1), (0, 1), (0, 1))
    raw = ((0, 2), (2, 3), (0, 2), (0, 1))
    suffix = ((0, 1), (0, 3), (1, 2), (0, 1))
    costs = {
        incumbent: (64, 33, 16),
        raw: (37, 14, 8),
        suffix: (37, 14, 8),
    }
    monkeypatch.setattr(path_search, "BINARY_SEARCH_TRIALS", 1)
    monkeypatch.setattr(
        path_search,
        "_randomized_binary_path",
        lambda *_args, **_kwargs: raw,
    )
    monkeypatch.setattr(
        path_search,
        "_refine_masks",
        lambda _masks, path, _cost: (path, False),
    )
    monkeypatch.setattr(
        path_search,
        "_select_search_masks",
        lambda _masks, _path: (suffix, "quality_greedy_tail_dp"),
    )
    monkeypatch.setattr(
        path_search,
        "_path_cost",
        lambda _masks, path: costs[path],
    )
    result, changed = path_search._search_cached.__wrapped__(masks, incumbent, False)
    assert result == suffix
    assert changed


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_fixed_path_slices_preserve_output_and_gradient(monkeypatch, dtype):
    c = fq.Circuit(3).h(0).cx(0, 1).ry(2, 0.7).cx(1, 2).rz(1, 0.3)
    plan = build_local_tensor_network(c, dtype=dtype)
    operands = tuple(node.tensor.detach().requires_grad_() for node in plan.nodes)
    path = ((3, 5), (3, 4)) + ((0, 1),) * (len(operands) - 3)
    full = tn.prepare(plan, path)
    sliced = tn.prepare(plan, path, memory_limit=8 * dtype.itemsize)
    assert sliced.slices == 16 and sliced.path == full.path
    assert sliced.work.lanes == 8 and sliced.work.packed
    assert sliced.pair_calls < len(path) * sliced.slices
    assert sliced.peak_elements == 8 < full.peak_elements
    assert not set(sliced.cuts).intersection(plan.output_labels)
    with pytest.raises(CapabilityError, match="full output"):
        tn.prepare(plan, path, memory_limit=8 * dtype.itemsize - 1)
    monkeypatch.setattr(tn, "_multiply", torch.bmm)
    a, b = full._replay(operands), sliced._replay(operands)
    torch.testing.assert_close(a, b)
    da = torch.autograd.grad((a.real + a.imag).sum(), operands)
    db = torch.autograd.grad((b.real + b.imag).sum(), operands)
    for x, y in zip(da, db, strict=True):
        torch.testing.assert_close(x, y)


@pytest.mark.parametrize("width,depth", [(1, 1), (6, 0), (8, 3), (17, 4), (20, 6)])
def test_incremental_path_matches_reference(width, depth):
    from random import Random

    from flagquantum.simulation.tensor_network.local import (
        build_shape_only_tensor_network,
    )

    c = fq.Circuit(width)
    rng = Random(7)
    for q in range(width):
        c.h(q)
    for _ in range(depth):
        order = list(range(width))
        rng.shuffle(order)
        for i in range(0, width - 1, 2):
            c.cx(order[i], order[i + 1])
        for q in order:
            c.ry(q, 0.5)
    plan = build_shape_only_tensor_network(c.to_ir(), dtype=torch.complex128)
    reference = plan.quality_greedy_path()
    path = tn._greedy_path(plan)
    assert path == tn._dynamic_path_from_pair_steps(plan.nodes, reference)
    assert (
        tn._pair_steps_from_dynamic_path(plan.nodes, plan.output_labels, path)
        == reference
    )


def test_general_hyperedge_uses_reference_planner():
    from dataclasses import replace

    from flagquantum.simulation.tensor_network.models import TensorNetworkNode

    template = build_local_tensor_network(fq.Circuit(2).h(0))
    nodes = tuple(
        TensorNetworkNode(torch.empty(2, 3), (0, 1), str(i)) for i in range(3)
    )
    plan = replace(template, nodes=nodes, output_labels=(0,))
    path = tn._greedy_path(plan)
    assert (
        tn._pair_steps_from_dynamic_path(nodes, (0,), path)
        == plan.quality_greedy_path()
    )


def test_outer_output_layout_targets_consumer_contiguous_order() -> None:
    source = (
        (0, 1, 2),
        (0, 1, 2),
        (1, 64 * 128, 128),
        (64, 128, 128),
        (2, 0, 1),
        ((), (64, 128), (1,), (128,)),
    )
    consumer = (
        (0, 1, 2),
        (2, 1, 0),
        (1, 1, 1),
        (1,),
        (0,),
        ((), (), (), ()),
    )
    hints = tn._outer_output_layouts((source, consumer), ((0, 1), (0, 1)), 3)
    assert hints[0] is not None
    hint = hints[0]
    assert hint.shape == (64, 128, 128)
    assert hint.strides == (128, 128 * 64, 1)
    physical = torch.as_strided(
        torch.empty(64 * 128 * 128, device="meta"), hint.shape, hint.strides
    )
    semantic = physical.permute(hint.order)
    assert semantic.permute(consumer[1]).is_contiguous()


def test_binary_planner_edge_cases() -> None:
    from flagquantum.simulation.tensor_network.triton.path_search import (
        _prepare_binary_search,
        _randomized_binary_path,
    )
    from flagquantum.simulation.tensor_network.triton.tail import _cost
    from flagquantum.simulation.tensor_network.triton.tree_refine import (
        _path_cost,
    )

    assert _randomized_binary_path((), seed=0, pool_size=1) == ()
    assert _randomized_binary_path((1,), seed=0, pool_size=1) == ()
    assert _path_cost((1,), ()) == (0, 0, 0)
    assert _cost([1], ()) == (0, 0, 0)
    with pytest.raises(ValueError, match="reduce the network to one tensor"):
        _path_cost((), ())
    with pytest.raises(ValueError, match="binary bonds"):
        _prepare_binary_search((1, 1, 1))
    with pytest.raises(ValueError, match="pool_size must be positive"):
        _randomized_binary_path((3, 5), seed=0, pool_size=0)


def test_randomized_binary_path_is_deterministic_and_matches_snapshot() -> None:
    from flagquantum.simulation.tensor_network.triton.path_search import (
        _prepare_binary_search,
        _randomized_binary_path,
    )

    masks = (3, 6, 12, 24, 0)
    shared = _prepare_binary_search(masks)
    expected = {
        (0, 4): ((1, 2), (1, 3), (0, 2), (0, 1)),
        (0, 1): ((0, 1), (0, 1), (1, 2), (0, 1)),
        (1, 4): ((0, 1), (0, 3), (0, 2), (0, 1)),
        (1, 1): ((0, 1), (0, 1), (1, 2), (0, 1)),
    }
    for (seed, pool_size), path in expected.items():
        first = _randomized_binary_path(masks, seed=seed, pool_size=pool_size)
        second = _randomized_binary_path(
            masks, seed=seed, pool_size=pool_size, initial_state=shared
        )
        assert first == second == path
    for seed in range(8):
        first = _randomized_binary_path(masks, seed=seed, pool_size=4)
        second = _randomized_binary_path(
            masks, seed=seed, pool_size=4, initial_state=shared
        )
        assert first == second
        assert len(first) == len(masks) - 1


def _reference_randomized_binary_path_with_cost(
    masks: tuple[int, ...], seed: int, pool_size: int
) -> tuple[tuple[tuple[int, int], ...], tuple[int, int, int]]:
    """Keep every live candidate in a list and pick from its sorted best k."""
    from random import Random

    from flagquantum.simulation.tensor_network.triton.path_search import (
        _prepare_binary_search,
    )

    rng = Random(seed)
    values = list(masks)
    sizes = [mask.bit_count() for mask in masks]
    live = list(range(len(masks)))
    alive = [True] * (2 * len(masks) - 1)
    # Restore the redundant union-size field for the explicit candidate-pool
    # reference used below.
    pool = [
        (neg_common, output, output - neg_common, left, right)
        for neg_common, output, left, right in _prepare_binary_search(masks).heap
    ]
    path: list[tuple[int, int]] = []
    products = writes = peak = 0
    while len(live) > 1:
        valid = sorted(entry for entry in pool if alive[entry[3]] and alive[entry[4]])[
            :pool_size
        ]
        if valid:
            rank = min(len(valid) - 1, int(rng.random() ** 2 * len(valid)))
            entry = valid[rank]
            pool.remove(entry)
            new_size = entry[1]
            union_size = entry[2]
            left = entry[3]
            right = entry[4]
        else:
            left, right = sorted(sorted(live, key=lambda node: (sizes[node], node))[:2])
            union_size = (values[left] | values[right]).bit_count()
            new_size = union_size
        left_pos = live.index(left)
        right_pos = live.index(right)
        if right_pos < left_pos:
            left_pos, right_pos = right_pos, left_pos
        path.append((left_pos, right_pos))
        merged = values[left] ^ values[right]
        products += 1 << union_size
        written = 1 << new_size
        writes += written
        if written > peak:
            peak = written
        alive[left] = False
        alive[right] = False
        live.remove(left)
        live.remove(right)
        values.append(merged)
        sizes.append(new_size)
        next_id = len(masks) + len(path) - 1
        alive[next_id] = True
        live.append(next_id)
        for other in live:
            if other == next_id:
                continue
            common = (merged & values[other]).bit_count()
            if not common:
                continue
            total_size = new_size + sizes[other]
            pool.append(
                (
                    -common,
                    total_size - 2 * common,
                    total_size - common,
                    other,
                    next_id,
                )
            )
    return tuple(path), (products, writes, peak)


@pytest.mark.parametrize(
    ("masks", "pools"),
    [
        ((3, 6, 12, 24, 0), (1, 2, 4, 8)),
        ((3, 3, 12, 12), (1, 2, 3)),
        ((3, 3, 12, 24, 48), (1, 2, 5)),
        ((3, 5, 6, 24, 40, 48), (2, 4, 8)),
    ],
)
def test_randomized_binary_path_best_k_window_matches_explicit_candidate_pool(
    masks: tuple[int, ...], pools: tuple[int, ...]
) -> None:
    from flagquantum.simulation.tensor_network.triton.path_search import (
        _prepare_binary_search,
        _randomized_binary_path_with_cost,
    )

    for pool_size in pools:
        for seed in range(12):
            state = _prepare_binary_search(masks)
            actual = _randomized_binary_path_with_cost(
                masks, seed=seed, pool_size=pool_size, initial_state=state
            )
            expected = _reference_randomized_binary_path_with_cost(
                masks, seed, pool_size
            )
            assert actual == expected


def _reference_tree_refine(
    masks: tuple[int, ...],
    path: tuple[tuple[int, int], ...],
    write_weight: int,
) -> tuple[tuple[int, int], ...]:
    class Node:
        __slots__ = ("mask", "left", "right", "leaf")

        def __init__(self, mask: int, left=None, right=None, leaf=None) -> None:
            self.mask = mask
            self.left = left
            self.right = right
            self.leaf = leaf

        def is_leaf(self) -> bool:
            return self.left is None

    def product_cost(left: Node, right: Node) -> int:
        return 1 << (left.mask | right.mask).bit_count()

    def tree_cost(root: Node) -> tuple[int, int, int]:
        products = writes = peak = 0
        stack = [root]
        while stack:
            node = stack.pop()
            if node.is_leaf():
                continue
            assert node.left is not None and node.right is not None
            products += product_cost(node.left, node.right)
            size = 1 << node.mask.bit_count()
            writes += size
            peak = max(peak, size)
            stack.extend((node.left, node.right))
        return products, writes, peak

    live = [Node(mask, leaf=index) for index, mask in enumerate(masks)]
    peak_limit = 1
    for left_index, right_index in path:
        left = live[left_index]
        right = live[right_index]
        merged = Node(left.mask ^ right.mask, left, right)
        live.pop(max(left_index, right_index))
        live.pop(min(left_index, right_index))
        live.append(merged)
        peak_limit = max(peak_limit, 1 << merged.mask.bit_count())
    root = live[0]
    original_products, original_writes, _ = tree_cost(root)

    changed = True
    passes = 0
    while changed and passes < 32:
        changed = False
        passes += 1
        order: list[Node] = []
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if node.is_leaf():
                continue
            assert node.left is not None and node.right is not None
            if expanded:
                order.append(node)
                continue
            stack.append((node, True))
            stack.append((node.right, False))
            stack.append((node.left, False))
        for parent in order:
            x, y = parent.left, parent.right
            assert x is not None and y is not None
            parent_cost = product_cost(x, y)
            if x.is_leaf():
                x_root_cost = 0
            else:
                assert x.left is not None and x.right is not None
                x_root_cost = product_cost(x.left, x.right)
            if y.is_leaf():
                y_root_cost = 0
            else:
                assert y.left is not None and y.right is not None
                y_root_cost = product_cost(y.left, y.right)
            x_size = 1 << x.mask.bit_count()
            y_size = 1 << y.mask.bit_count()
            options: list[tuple[Node, Node, Node]] = []
            if not x.is_leaf():
                assert x.left is not None and x.right is not None
                options.append((x.left, y, x.right))
                options.append((x.right, y, x.left))
            if not y.is_leaf():
                assert y.left is not None and y.right is not None
                options.append((x, y.left, y.right))
                options.append((x, y.right, y.left))
            best_delta = 0
            best: tuple[Node, Node, Node] | None = None
            for u, v, third in options:
                first_mask = u.mask ^ v.mask
                first_size = 1 << first_mask.bit_count()
                if first_size > peak_limit:
                    continue
                first_cost = product_cost(u, v)
                new_parent_cost = 1 << (first_mask | third.mask).bit_count()
                delta = new_parent_cost - parent_cost + first_cost
                delta_writes = first_size
                if x is not u and x is not v and x is not third:
                    delta -= x_root_cost
                    delta_writes -= x_size
                if y is not u and y is not v and y is not third:
                    delta -= y_root_cost
                    delta_writes -= y_size
                objective_delta = delta + write_weight * delta_writes
                if objective_delta < best_delta:
                    best_delta = objective_delta
                    best = (u, v, third)
            if best is not None:
                u, v, third = best
                parent.left = Node(u.mask ^ v.mask, u, v)
                parent.right = third
                changed = True

    products, writes, refined_peak = tree_cost(root)
    if (
        refined_peak > peak_limit
        or products + write_weight * writes
        >= original_products + write_weight * original_writes
    ):
        return path

    active = list(range(len(masks)))
    result: list[tuple[int, int]] = []
    values: list[int] = []
    next_token = -1
    stack = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if node.is_leaf():
            values.append(node.leaf)
            continue
        if not expanded:
            assert node.left is not None and node.right is not None
            stack.append((node, True))
            stack.append((node.right, False))
            stack.append((node.left, False))
            continue
        right = values.pop()
        left = values.pop()
        left_index = active.index(left)
        right_index = active.index(right)
        result.append((min(left_index, right_index), max(left_index, right_index)))
        active.pop(max(left_index, right_index))
        active.pop(min(left_index, right_index))
        token = next_token
        next_token -= 1
        active.append(token)
        values.append(token)
    return tuple(result)


@pytest.mark.parametrize("write_weight", [0, 2, 8])
def test_tree_refinement_matches_independent_reference(write_weight: int) -> None:
    from random import Random

    from flagquantum.simulation.tensor_network.triton.tail import _cost
    from flagquantum.simulation.tensor_network.triton.tree_refine import (
        _path_cost,
        _refine_cached,
    )

    rng = Random(20261225 + write_weight)
    for _ in range(24):
        n = rng.randint(3, 9)
        masks = [0] * n
        for bit in range(rng.randint(n, 2 * n + 2)):
            if rng.random() < 0.12:
                masks[rng.randrange(n)] |= 1 << bit
            else:
                a = rng.randrange(n)
                b = rng.randrange(n - 1)
                if b >= a:
                    b += 1
                masks[a] |= 1 << bit
                masks[b] |= 1 << bit
        live = list(range(n))
        path: list[tuple[int, int]] = []
        while len(live) > 1:
            i, j = sorted(rng.sample(range(len(live)), 2))
            path.append((i, j))
            live.pop(j)
            live.pop(i)
            live.append(-1)
        frozen_masks = tuple(masks)
        frozen_path = tuple(path)
        expected = _reference_tree_refine(frozen_masks, frozen_path, write_weight)
        actual = _refine_cached.__wrapped__(frozen_masks, frozen_path, write_weight)
        assert actual == expected
        before = _path_cost(frozen_masks, frozen_path)
        after = _path_cost(frozen_masks, actual)
        assert after == _cost(list(frozen_masks), actual)
        if actual != frozen_path:
            assert after[2] <= before[2]
            assert after[0] + write_weight * after[1] < (
                before[0] + write_weight * before[1]
            )


def test_optimal_suffix_matches_reference_snapshots() -> None:
    from flagquantum.simulation.tensor_network.triton.tail import (
        _cost,
        _optimal_suffix,
    )

    cases = [
        (
            (1009, 96, 512, 257, 158),
            ((2, 3), (1, 2), (0, 1), (0, 1)),
            ((3, 2), (3, 0), (2, 0), (0, 1)),
        ),
        (
            (33, 50, 144, 204, 79),
            ((0, 4), (0, 2), (0, 1), (0, 1)),
            ((4, 3), (3, 2), (2, 1), (1, 0)),
        ),
        (
            (2325, 1552, 106, 2757, 1322),
            ((1, 3), (2, 3), (0, 1), (0, 1)),
            ((4, 2), (3, 1), (2, 0), (1, 0)),
        ),
    ]
    for masks, path, expected in cases:
        actual = _optimal_suffix(path, list(masks))
        assert actual == expected
        before = _cost(list(masks), path)
        after = _cost(list(masks), actual)
        assert after[2] <= before[2]
        assert after[0] + after[1] < before[0] + before[1]


def test_optimal_suffix_vectorized_matches_reference_on_random_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from random import Random

    from flagquantum.simulation.tensor_network.triton.tail import (
        _cost,
        _optimal_suffix,
        _optimal_suffix_python,
    )

    rng = Random(20261225)
    from flagquantum.simulation.tensor_network.triton import tail

    try:
        for window in range(1, 9):
            monkeypatch.setattr(tail, "TAIL_DP_WINDOW", window)
            for _ in range(30):
                node_count = rng.randint(2, 10)
                masks = [0] * node_count
                for bit in range(rng.randint(node_count - 1, 2 * node_count + 2)):
                    left, right = rng.sample(range(node_count), 2)
                    masks[left] ^= 1 << bit
                    masks[right] ^= 1 << bit
                active = list(range(node_count))
                path: list[tuple[int, int]] = []
                for _ in range(node_count - 1):
                    left, right = sorted(rng.sample(range(len(active)), 2))
                    path.append((left, right))
                    active.pop(right)
                    active.pop(left)
                    active.append(-1)
                frozen_path = tuple(path)
                expected = _optimal_suffix_python(frozen_path, masks.copy())
                actual = _optimal_suffix(frozen_path, masks.copy())
                assert actual == expected
                assert _cost(masks, actual)[2] <= _cost(masks, frozen_path)[2]
    finally:
        tail.TAIL_DP_WINDOW = 11


def test_optimal_suffix_vectorized_preserves_tied_edge_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import tail

    monkeypatch.setattr(tail, "TAIL_DP_WINDOW", 6)
    masks = [3, 3, 12, 12, 48, 48]
    path = ((0, 1), (0, 1), (0, 1), (0, 1), (0, 1))
    actual = tail._optimal_suffix(path, masks.copy())
    assert actual == tail._optimal_suffix_python(path, masks.copy())


def test_optimal_suffix_peak_pruning_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import tail

    monkeypatch.setattr(tail, "TAIL_DP_WINDOW", 8)
    cases = (
        (
            (0xF0F, 0x0FF, 0x333, 0x555, 0xAAA, 0xCCC),
            ((0, 1), (0, 2), (0, 1), (0, 1), (0, 1)),
        ),
        (
            (1 << 90, 1 << 90, 1 << 95, 1 << 95, 1 << 100, 1 << 100),
            ((2, 3), (0, 2), (0, 1), (0, 1), (0, 1)),
        ),
    )
    for masks, path in cases:
        expected = tail._optimal_suffix_python(path, list(masks))
        actual = tail._optimal_suffix(path, list(masks))
        assert actual == expected
        assert tail._cost(list(masks), actual)[2] <= tail._cost(list(masks), path)[2]


def test_optimal_suffix_populations_without_bitwise_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.tensor_network.triton import tail

    if tail.np is None:
        pytest.skip("NumPy is not installed")

    masks = [0xF0F, 0x0FF, 0x333, 0x555, 0xAAA, 0xCCC]
    path = ((0, 1), (0, 2), (0, 1), (0, 1), (0, 1))
    expected = tail._optimal_suffix(path, list(masks))
    monkeypatch.setattr(tail.np, "bitwise_count", None)
    assert tail._optimal_suffix(path, list(masks)) == expected


def test_optimal_suffix_large_integer_cost_uses_reference_fallback() -> None:
    from flagquantum.simulation.tensor_network.triton.tail import (
        _optimal_suffix,
        _optimal_suffix_python,
    )

    masks = [1 << 100, 1 << 100]
    path = ((0, 1),)
    assert _optimal_suffix(path, masks.copy()) == _optimal_suffix_python(
        path, masks.copy()
    )


def test_suffix_layers_cache_is_bounded() -> None:
    from flagquantum.simulation.tensor_network.triton import tail
    from flagquantum.simulation.tensor_network.triton.tail import _suffix_layers

    if tail.np is None:
        pytest.skip("NumPy is not installed")

    _suffix_layers.cache_clear()
    try:
        layers = _suffix_layers(5)
        assert len(layers) == 4
        assert _suffix_layers(5) is layers
        cache = _suffix_layers.cache_info()
        assert cache.maxsize == 4
        assert cache.hits == 1
        assert cache.misses == 1
    finally:
        _suffix_layers.cache_clear()
