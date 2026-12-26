"""Plan and schedule connected four-gate FP64 tensor-network components."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from flagquantum.simulation.tensor_network.triton import execution as tn
from flagquantum.simulation.tensor_network.triton import wavefront
from flagquantum.simulation.tensor_network.triton.network_plan_builder import (
    build_fused_network_plan,
    fused_network_launch_configuration,
)
from flagquantum.simulation.tensor_network.triton.plan_builder import (
    PairStepMeta,
    build_fused_pair_plan,
    contiguous_strides,
)

pytestmark = pytest.mark.unit


def _layout(shape: tuple[int, ...]) -> tuple[object, ...]:
    axes = tuple(range(len(shape)))
    return (
        axes,
        axes,
        (1, 4, 2),
        shape,
        axes,
        ((), (4,), (2, 8), (1,)),
    )


def _synthetic_fused_network_inputs():
    outer = list(range(16))
    c1 = [16, 19]
    c2 = [17, 18]
    n1 = [30, 31]
    n2 = [32, 33]
    big_labels = tuple(outer + c1 + c2)
    gate1_labels = tuple(c1 + n1)
    middle_labels = tuple(outer + n1 + c2)
    gate2_labels = tuple(c2 + n2)
    pair_labels = tuple(outer + n1 + n2)

    big_shape = (2,) * len(big_labels)
    gate1_shape = (2,) * len(gate1_labels)
    middle_shape = (2,) * len(middle_labels)
    gate2_shape = (2,) * len(gate2_labels)
    pair_shape = (2,) * len(pair_labels)
    first = PairStepMeta(
        step=0,
        left=0,
        right=1,
        out=6,
        layout=_layout(middle_shape),
        left_labels=big_labels,
        right_labels=gate1_labels,
        output_labels=middle_labels,
        left_shape=big_shape,
        right_shape=gate1_shape,
        output_shape=middle_shape,
        left_strides=contiguous_strides(big_shape),
        right_strides=contiguous_strides(gate1_shape),
        output_strides=contiguous_strides(middle_shape),
    )
    second = PairStepMeta(
        step=1,
        left=6,
        right=2,
        out=7,
        layout=_layout(pair_shape),
        left_labels=middle_labels,
        right_labels=gate2_labels,
        output_labels=pair_labels,
        left_shape=middle_shape,
        right_shape=gate2_shape,
        output_shape=pair_shape,
        left_strides=contiguous_strides(middle_shape),
        right_strides=contiguous_strides(gate2_shape),
        output_strides=contiguous_strides(pair_shape),
    )
    producer = build_fused_pair_plan(first, second)

    gate3_labels = (30, 31, 40, 41)
    gate4_labels = (32, 33, 42, 43)
    middle2_labels = tuple(
        40 if label == 30 else 41 if label == 31 else label for label in pair_labels
    )
    final_labels = tuple(
        42 if label == 32 else 43 if label == 33 else label for label in middle2_labels
    )
    gate3_shape = (2,) * len(gate3_labels)
    gate4_shape = (2,) * len(gate4_labels)
    middle2_shape = (2,) * len(middle2_labels)
    final_shape = (2,) * len(final_labels)
    third = PairStepMeta(
        step=2,
        left=7,
        right=3,
        out=8,
        layout=_layout(middle2_shape),
        left_labels=pair_labels,
        right_labels=gate3_labels,
        output_labels=middle2_labels,
        left_shape=pair_shape,
        right_shape=gate3_shape,
        output_shape=middle2_shape,
        left_strides=contiguous_strides(pair_shape),
        right_strides=contiguous_strides(gate3_shape),
        output_strides=contiguous_strides(middle2_shape),
    )
    fourth = PairStepMeta(
        step=3,
        left=8,
        right=4,
        out=9,
        layout=_layout(final_shape),
        left_labels=middle2_labels,
        right_labels=gate4_labels,
        output_labels=final_labels,
        left_shape=middle2_shape,
        right_shape=gate4_shape,
        output_shape=final_shape,
        left_strides=contiguous_strides(middle2_shape),
        right_strides=contiguous_strides(gate4_shape),
        output_strides=contiguous_strides(final_shape),
    )
    consumer = build_fused_pair_plan(third, fourth)
    initial_shapes = (
        big_shape,
        gate1_shape,
        gate2_shape,
        gate3_shape,
        gate4_shape,
        (1,),
    )
    return (
        producer,
        consumer,
        (first.layout, second.layout, third.layout, fourth.layout),
        initial_shapes,
        {0: first, 1: second, 2: third, 3: fourth},
    )


def test_fused_network_plan_accepts_full_tensor_network_rank() -> None:
    producer, consumer, *_ = _synthetic_fused_network_inputs()

    plan = build_fused_network_plan(producer, consumer, state_bits=20)

    assert plan.rank == 4
    assert plan.patches == 1 << 16
    assert tuple(gate.input_slots for gate in plan.gates) == (
        (0, 1),
        (2, 3),
        (0, 1),
        (2, 3),
    )
    assert fused_network_launch_configuration(plan, torch.complex128) == (8, 1)
    assert fused_network_launch_configuration(plan, torch.complex64) is None


def test_wavefront_replaces_two_fp64_pairs_with_one_network() -> None:
    _, _, layouts, shapes, metas = _synthetic_fused_network_inputs()
    path = ((0, 1), (4, 0), (3, 0), (2, 0))

    fp64 = tn._build_wavefront_plan(
        path,
        layouts,
        shapes,
        (None, None, None, None),
        metas,
        torch.complex128,
    )
    fp32 = tn._build_wavefront_plan(
        path,
        layouts,
        shapes,
        (None, None, None, None),
        metas,
        torch.complex64,
    )

    assert fp64 is not None
    fp64_operations = [operation for stage in fp64.stages for operation in stage]
    assert fp64.fused_pairs == 2
    assert fp64.fused_networks == 1
    assert len(fp64_operations) == 1
    assert isinstance(fp64_operations[0], tn._WaveFusedNetwork)
    assert fp64.peak_elements <= fp64.original_peak_elements

    assert fp32 is not None
    fp32_operations = [operation for stage in fp32.stages for operation in stage]
    assert fp32.fused_pairs == 2
    assert fp32.fused_networks == 0
    assert all(
        isinstance(operation, tn._WaveFusedPair) for operation in fp32_operations
    )
    fp32_schedule = tn.Schedule(
        path,
        layouts,
        (),
        shapes,
        fp32.peak_elements,
        0,
        "synthetic",
        dtype=torch.complex64,
        wavefront=fp32,
    )
    assert tn._fusion_schedule_key(fp32_schedule)[:3] == (
        2,
        0,
        tn._fusion_schedule_gain(fp32_schedule),
    )

    fp64_schedule = tn.Schedule(
        path,
        layouts,
        (),
        shapes,
        fp64.peak_elements,
        4,
        "synthetic",
        step_costs=(1, 1, 1, 1),
        dtype=torch.complex128,
        wavefront=fp64,
    )
    fp64_pairs = replace(
        fp64,
        stages=(
            (
                tn._WaveFusedPair(0, 1, 0, 0, 0, 0, None, False, 1, 1, 1),
                tn._WaveFusedPair(2, 3, 0, 0, 0, 0, None, False, 1, 1, 1),
            ),
        ),
        fused_networks=0,
    )
    fp64_pairs_schedule = tn.Schedule(
        path,
        layouts,
        (),
        shapes,
        fp64.peak_elements,
        4,
        "synthetic",
        step_costs=(1, 1, 1, 1),
        dtype=torch.complex128,
        wavefront=fp64_pairs,
    )
    assert tn._fusion_schedule_gain(fp64_schedule) == tn._fusion_schedule_gain(
        fp64_pairs_schedule
    )
    assert tn._fusion_schedule_key(fp64_schedule) > tn._fusion_schedule_key(
        fp64_pairs_schedule
    )


def test_wavefront_fuses_dependent_pairs_across_unrelated_step() -> None:
    _, _, layouts, shapes, metas = _synthetic_fused_network_inputs()
    independent_layout = (
        (0,),
        (0,),
        (1, 1, 1),
        (1,),
        (0,),
        ((), (1,), (1,), (1,)),
    )
    path = ((0, 1), (5, 0), (2, 3), (2, 0), (2, 0))

    plan = tn._build_wavefront_plan(
        path,
        (
            layouts[0],
            layouts[1],
            independent_layout,
            layouts[2],
            layouts[3],
        ),
        (*shapes, (1,)),
        (None,) * len(path),
        {
            0: metas[0],
            1: metas[1],
            3: replace(metas[2], step=3),
            4: replace(metas[3], step=4),
        },
        torch.complex128,
    )

    assert plan is not None
    operations = [operation for stage in plan.stages for operation in stage]
    networks = [
        operation
        for operation in operations
        if isinstance(operation, tn._WaveFusedNetwork)
    ]
    assert plan.fused_pairs == 2
    assert plan.fused_networks == 1
    assert len(networks) == 1
    network = networks[0]
    assert (
        network.first_step,
        network.second_step,
        network.third_step,
        network.fourth_step,
    ) == (0, 1, 3, 4)
    assert [
        operation.step
        for operation in operations
        if isinstance(operation, tn._WaveSingle)
    ] == [2]
    assert plan.peak_elements <= plan.original_peak_elements


def test_wavefront_keeps_cross_step_pairs_below_network_size_threshold(
    monkeypatch,
) -> None:
    _, _, layouts, shapes, metas = _synthetic_fused_network_inputs()
    independent_layout = (
        (0,),
        (0,),
        (1, 1, 1),
        (1,),
        (0,),
        ((), (1,), (1,), (1,)),
    )
    path = ((0, 1), (5, 0), (2, 3), (2, 0), (2, 0))
    monkeypatch.setattr(wavefront, "_CROSS_STEP_FUSION_MIN_ELEMENTS", 1 << 21)

    plan = tn._build_wavefront_plan(
        path,
        (
            layouts[0],
            layouts[1],
            independent_layout,
            layouts[2],
            layouts[3],
        ),
        (*shapes, (1,)),
        (None,) * len(path),
        {
            0: metas[0],
            1: metas[1],
            3: replace(metas[2], step=3),
            4: replace(metas[3], step=4),
        },
        torch.complex128,
    )

    assert plan is not None
    operations = [operation for stage in plan.stages for operation in stage]
    assert plan.fused_pairs == 2
    assert plan.fused_networks == 0
    assert (
        sum(isinstance(operation, tn._WaveFusedPair) for operation in operations) == 2
    )
    assert [
        operation.step
        for operation in operations
        if isinstance(operation, tn._WaveSingle)
    ] == [2]


def test_fp64_path_selection_keeps_cross_step_network_execution_only() -> None:
    _, _, layouts, shapes, metas = _synthetic_fused_network_inputs()
    independent_layout = (
        (0,),
        (0,),
        (1, 1, 1),
        (1,),
        (0,),
        ((), (1,), (1,), (1,)),
    )
    path = ((0, 1), (5, 0), (2, 3), (2, 0), (2, 0))
    cross_step_plan = tn._build_wavefront_plan(
        path,
        (
            layouts[0],
            layouts[1],
            independent_layout,
            layouts[2],
            layouts[3],
        ),
        (*shapes, (1,)),
        (None,) * len(path),
        {
            0: metas[0],
            1: metas[1],
            3: replace(metas[2], step=3),
            4: replace(metas[3], step=4),
        },
        torch.complex128,
    )
    assert cross_step_plan is not None
    operation = next(
        operation
        for stage in cross_step_plan.stages
        for operation in stage
        if isinstance(operation, tn._WaveFusedNetwork)
    )
    assert operation.third_step != operation.second_step + 1
    step_costs = (11, 13, 17, 19, 23)
    cross_step_schedule = tn.Schedule(
        path,
        (*layouts[:2], independent_layout, layouts[2], layouts[3]),
        (),
        (*shapes, (1,)),
        cross_step_plan.peak_elements,
        0,
        "synthetic",
        step_costs=step_costs,
        dtype=torch.complex128,
        wavefront=cross_step_plan,
    )
    reference_pairs = replace(
        cross_step_plan,
        stages=(
            (
                tn._WaveFusedPair(0, 1, 0, 0, 0, 0, None, False, 1, 1, 1),
                tn._WaveSingle(2, 0, 0, 0),
                tn._WaveFusedPair(3, 4, 0, 0, 0, 0, None, False, 1, 1, 1),
            ),
        ),
        fused_networks=0,
    )
    reference_schedule = replace(
        cross_step_schedule,
        wavefront=reference_pairs,
    )

    assert tn._path_selection_schedule_work(
        cross_step_schedule
    ) == tn._estimated_schedule_work(reference_schedule)
    assert tn._path_selection_schedule_work(
        cross_step_schedule
    ) > tn._estimated_schedule_work(cross_step_schedule)
    assert tn._fusion_schedule_key(cross_step_schedule) == (
        -tn._estimated_schedule_work(reference_schedule),
        *tn._fusion_schedule_key(cross_step_schedule)[1:],
    )


def test_fp64_schedule_work_prices_generic_traffic_and_launch() -> None:
    layouts = (_layout((2, 2)),)
    shapes = ((2, 2), (2, 2))
    cost = 100
    schedule = tn.Schedule(
        ((0, 1),),
        layouts,
        (),
        shapes,
        8,
        cost,
        "synthetic",
        step_costs=(cost,),
        dtype=torch.complex128,
    )

    assert tn._estimated_schedule_work(schedule) == (
        tn._FP64_SINGLE_TRAFFIC_WORK * 104 + tn._FP64_KERNEL_LAUNCH_WORK
    )


def test_batch_member_groups_keep_shared_producers_together() -> None:
    left_a = torch.empty((4, 2))
    left_b = torch.empty((4, 2))
    right = torch.empty((4, 2))
    left = (10, 11, 12, 13, 14)
    right_nodes = (20, 21, 22, 23, 24)
    batch_sources = {
        10: (left_a, 3),
        11: (left_b, 0),
        12: (left_a, 1),
        14: (left_b, 2),
        20: (right, 2),
        21: (right, 0),
        22: (right, 1),
        24: (right, 0),
    }

    groups = tn._batch_member_groups(batch_sources, left, right_nodes)

    assert groups == ((0, 2), (1, 4), (3,))
    assert sorted(position for group in groups for position in group) == list(range(5))
