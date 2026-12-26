"""Extract fused disjoint gate-pair plans from prepared Triton TN schedules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import Any, Protocol

import torch

GATE_PAIR_MIN_ELEMENTS = 65536
GATE_PAIR_TILE = 32


@dataclass(frozen=True)
class FusedPairPlan:
    """Static index map for applying two disjoint gates in one kernel."""

    c1: int
    c2: int
    n1: int
    n2: int
    patches: int
    input_c1: tuple[tuple[int, int], ...]
    input_c2: tuple[tuple[int, int], ...]
    input_outer: tuple[tuple[int, int], ...]
    gate1_c1: tuple[tuple[int, int], ...]
    gate1_n1: tuple[tuple[int, int], ...]
    gate2_c2: tuple[tuple[int, int], ...]
    gate2_n2: tuple[tuple[int, int], ...]
    output_n1: tuple[tuple[int, int], ...]
    output_n2: tuple[tuple[int, int], ...]
    output_outer: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class GatePairLaunchConfiguration:
    """Kernel launch geometry selected for one fused gate pair."""

    packed_n2: bool
    group: int
    tile: int
    warps: int


class FusedPairPlanLike(Protocol):
    """Attributes required to choose a fused pair's output store layout."""

    @property
    def c1(self) -> int: ...

    @property
    def c2(self) -> int: ...

    @property
    def n1(self) -> int: ...

    @property
    def n2(self) -> int: ...

    @property
    def output_n1(self) -> tuple[tuple[int, int], ...]: ...

    @property
    def output_n2(self) -> tuple[tuple[int, int], ...]: ...

    @property
    def output_outer(self) -> tuple[tuple[int, int], ...]: ...


def fused_pair_prefers_packed_n2(plan: FusedPairPlanLike) -> bool:
    """Choose packed stores when ``n2`` is not the fastest output dimension."""
    n2 = tuple(plan.output_n2)
    other = tuple(plan.output_n1) + tuple(plan.output_outer)
    if not n2 or not other:
        return False
    return min(stride for _, stride in n2) < max(stride for _, stride in other)


def gate_pair_configuration(
    plan: FusedPairPlanLike, dtype: torch.dtype | None
) -> tuple[bool, int]:
    """Select the store layout and thread grouping for one fused gate pair."""
    packed_n2 = fused_pair_prefers_packed_n2(plan)
    if packed_n2 and dtype == torch.complex128:
        # Measurements favor four n1 groups per program for both n1=4 and n1=8.
        target_group = max(1, plan.n1 // 4)
        group_order = tuple(
            dict.fromkeys(
                candidate
                for candidate in (target_group, 1, 2, 4, 8)
                if candidate in (1, 2, 4, 8)
            )
        )
    elif packed_n2:
        # FP32 packed stores peak at group four for both measured n1 sizes.
        group_order = (4, 2, 1)
    elif dtype == torch.complex128:
        group_order = (1, 2, 4)
    else:
        group_order = (2, 4, 1) if plan.n1 <= 16 else (4, 2, 1)

    for candidate_group in group_order:
        if plan.n1 % candidate_group:
            continue
        if GATE_PAIR_TILE % (plan.n1 // candidate_group) == 0:
            return packed_n2, candidate_group
    return packed_n2, 0


def gate_pair_launch_configuration(
    plan: FusedPairPlanLike, dtype: torch.dtype | None
) -> GatePairLaunchConfiguration:
    """Select the kernel variant and launch geometry for one fused gate pair."""
    packed_n2 = fused_pair_prefers_packed_n2(plan)
    if (
        dtype == torch.complex128
        and not packed_n2
        and getattr(plan, "c1", None) == 4
        and getattr(plan, "c2", None) == 4
        and getattr(plan, "n1", None) == 4
        and getattr(plan, "n2", None) == 4
    ):
        n1_strides = tuple(stride for _, stride in plan.output_n1)
        outer_strides = tuple(stride for _, stride in plan.output_outer)
        if n1_strides and outer_strides:
            if min(n1_strides) < min(outer_strides):
                return GatePairLaunchConfiguration(False, 2, GATE_PAIR_TILE, 1)
            return GatePairLaunchConfiguration(False, 4, 128, 4)

    packed_n2, group = gate_pair_configuration(plan, dtype)
    return GatePairLaunchConfiguration(packed_n2, group, GATE_PAIR_TILE, 1)


def contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for axis in range(len(shape) - 2, -1, -1):
        strides[axis] = strides[axis + 1] * shape[axis + 1]
    return tuple(strides)


@dataclass(frozen=True)
class PairStepMeta:
    """Shape, stride and label metadata for one contraction step."""

    step: int
    left: int
    right: int
    out: int
    layout: tuple[Any, ...]
    left_labels: tuple[int, ...]
    right_labels: tuple[int, ...]
    output_labels: tuple[int, ...]
    left_shape: tuple[int, ...]
    right_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    left_strides: tuple[int, ...]
    right_strides: tuple[int, ...]
    output_strides: tuple[int, ...]


def collect_step_meta(
    plan: Any,
    schedule_or_layouts: Any,
    path: Sequence[Sequence[int]],
    steps: Sequence[Any],
) -> dict[int, PairStepMeta]:
    """Reconstruct live tensor metadata exactly as ``prepare`` does."""
    layouts = (
        schedule_or_layouts.layouts
        if hasattr(schedule_or_layouts, "layouts")
        else schedule_or_layouts
    )
    offset = len(plan.nodes)
    shapes: dict[int, tuple[int, ...]] = {
        index: tuple(node.tensor.shape) for index, node in enumerate(plan.nodes)
    }
    strides: dict[int, tuple[int, ...]] = {
        index: tuple(node.tensor.stride()) for index, node in enumerate(plan.nodes)
    }
    labels: dict[int, tuple[int, ...]] = {
        index: tuple(node.labels) for index, node in enumerate(plan.nodes)
    }
    out_labels: dict[int, tuple[int, ...]] = {}
    live = list(range(offset))
    metas: dict[int, PairStepMeta] = {}
    for step, ((i, j), contraction, layout) in enumerate(
        zip(path, steps, layouts, strict=True)
    ):
        left, right = live[i], live[j]
        out = offset + step
        # ``prepare`` targets the plan's final output order on the last pair so
        # the returned tensor already has the layout promised to the caller.
        # Every earlier pair keeps the contraction step's output order.
        out_labels[step] = tuple(
            plan.output_labels if step == len(steps) - 1 else contraction.output_labels
        )
        labels[out] = out_labels[step]
        canonical_shape, order = tuple(layout[3]), tuple(layout[4])
        canonical_strides = contiguous_strides(canonical_shape)
        shapes[out] = tuple(canonical_shape[axis] for axis in order)
        strides[out] = tuple(canonical_strides[axis] for axis in order)
        metas[step] = PairStepMeta(
            step=step,
            left=left,
            right=right,
            out=out,
            layout=tuple(layout),
            left_labels=labels[left],
            right_labels=labels[right],
            output_labels=labels[out],
            left_shape=shapes[left],
            right_shape=shapes[right],
            output_shape=shapes[out],
            left_strides=strides[left],
            right_strides=strides[right],
            output_strides=strides[out],
        )
        live.pop(max(i, j))
        live.pop(min(i, j))
        live.append(out)
    return metas


def _dim_map(labels: Sequence[int], shape: Sequence[int]) -> dict[int, int]:
    return {
        int(label): int(extent) for label, extent in zip(labels, shape, strict=True)
    }


def _stride_map(labels: Sequence[int], strides: Sequence[int]) -> dict[int, int]:
    return {
        int(label): int(stride) for label, stride in zip(labels, strides, strict=True)
    }


def build_fused_pair_plan(
    first: PairStepMeta,
    second: PairStepMeta,
    *,
    min_big_elements: int = 65536,
) -> FusedPairPlan:
    """Build a disjoint two-gate fusion plan for consecutive big-tail steps."""
    first_sizes = (
        (prod(first.left_shape), "left"),
        (prod(first.right_shape), "right"),
    )
    big_side = max(first_sizes)[1]
    if min(prod(first.left_shape), prod(first.right_shape)) >= min_big_elements:
        raise ValueError("step does not pair one big intermediate with one tiny gate")

    if big_side == "left":
        big_labels = first.left_labels
        big_shape = first.left_shape
        big_strides = first.left_strides
        gate1_labels = first.right_labels
        gate1_shape = first.right_shape
        gate1_strides = first.right_strides
    else:
        big_labels = first.right_labels
        big_shape = first.right_shape
        big_strides = first.right_strides
        gate1_labels = first.left_labels
        gate1_shape = first.left_shape
        gate1_strides = first.left_strides

    if second.left == first.out:
        gate2_labels = second.right_labels
        gate2_shape = second.right_shape
        gate2_strides = second.right_strides
    elif second.right == first.out:
        gate2_labels = second.left_labels
        gate2_shape = second.left_shape
        gate2_strides = second.left_strides
    else:
        raise ValueError("second step does not consume the first step's output")

    big_dims = _dim_map(big_labels, big_shape)
    big_stride = _stride_map(big_labels, big_strides)
    gate1_stride = _stride_map(gate1_labels, gate1_strides)
    gate2_stride = _stride_map(gate2_labels, gate2_strides)
    out_stride = _stride_map(second.output_labels, second.output_strides)

    first_out_set = set(first.output_labels)
    second_out_set = set(second.output_labels)
    mid_labels = tuple(first.output_labels)
    mid_set = set(mid_labels)

    c1 = tuple(
        label
        for label in gate1_labels
        if label not in first_out_set and big_dims.get(label, 1) > 1
    )
    # Labels absent from the first big operand are the fresh gate outputs.
    n1 = tuple(label for label in first.output_labels if label not in big_dims)
    c2 = tuple(
        label
        for label in gate2_labels
        if label not in second_out_set and big_dims.get(label, 1) > 1
    )
    n2 = tuple(label for label in second.output_labels if label not in mid_set)

    c1_set, c2_set, n1_set, n2_set = set(c1), set(c2), set(n1), set(n2)
    if c1_set & c2_set:
        raise ValueError("paired gates contract a shared label")
    if n1_set & n2_set:
        raise ValueError("paired gates introduce a shared output label")

    # A fused gate must act only on its contracted and fresh output labels.
    for label in gate1_labels:
        if big_dims.get(label, 1) > 1 and label not in c1_set | n1_set:
            raise ValueError(f"gate1 carries non-local label {label}")
    for label in gate2_labels:
        if big_dims.get(label, 1) > 1 and label not in c2_set | n2_set:
            raise ValueError(f"gate2 carries non-local label {label}")

    outer = tuple(
        label
        for label in big_labels
        if big_dims.get(label, 1) > 1 and label not in c1_set and label not in c2_set
    )
    outer_set = set(outer)
    active_out = {
        label
        for label, extent in zip(second.output_labels, second.output_shape, strict=True)
        if extent > 1
    }
    if active_out != outer_set | n1_set | n2_set:
        raise ValueError("unexpected output labels for disjoint gate pair")

    gate1_dims = _dim_map(gate1_labels, gate1_shape)
    gate2_dims = _dim_map(gate2_labels, gate2_shape)
    for label in (*c1, *c2, *outer):
        if big_dims[label] != 2:
            raise ValueError(f"fused pair requires binary label {label}")
    for label in n1:
        if gate1_dims[label] != 2:
            raise ValueError(f"fused pair requires binary label {label}")
    for label in n2:
        if gate2_dims[label] != 2:
            raise ValueError(f"fused pair requires binary label {label}")

    # Bit positions are shared between the input and output coordinate of each
    # label. Order outer bits by increasing big stride, here lowest label bit
    # with lowest stride, so consecutive patch lanes read adjacent memory.
    outer_order = tuple(sorted(outer, key=lambda label: big_stride[label]))
    c1_order = tuple(sorted(c1, key=lambda label: big_stride[label]))
    c2_order = tuple(sorted(c2, key=lambda label: big_stride[label]))
    n1_order = tuple(sorted(n1, key=lambda label: out_stride[label]))
    n2_order = tuple(sorted(n2, key=lambda label: out_stride[label]))

    c1_bits = 1 << len(c1_order)
    c2_bits = 1 << len(c2_order)
    n1_bits = 1 << len(n1_order)
    n2_bits = 1 << len(n2_order)
    patches = 1 << len(outer_order)
    if c1_bits != prod(big_dims[label] for label in c1_order):
        raise ValueError("contracted dims must be binary")
    if c2_bits != prod(big_dims[label] for label in c2_order):
        raise ValueError("contracted dims must be binary")

    return FusedPairPlan(
        c1=c1_bits,
        c2=c2_bits,
        n1=n1_bits,
        n2=n2_bits,
        patches=patches,
        input_c1=tuple((bit, big_stride[label]) for bit, label in enumerate(c1_order)),
        input_c2=tuple((bit, big_stride[label]) for bit, label in enumerate(c2_order)),
        input_outer=tuple(
            (bit, big_stride[label]) for bit, label in enumerate(outer_order)
        ),
        gate1_c1=tuple(
            (bit, gate1_stride[label]) for bit, label in enumerate(c1_order)
        ),
        gate1_n1=tuple(
            (bit, gate1_stride[label]) for bit, label in enumerate(n1_order)
        ),
        gate2_c2=tuple(
            (bit, gate2_stride[label]) for bit, label in enumerate(c2_order)
        ),
        gate2_n2=tuple(
            (bit, gate2_stride[label]) for bit, label in enumerate(n2_order)
        ),
        output_n1=tuple((bit, out_stride[label]) for bit, label in enumerate(n1_order)),
        output_n2=tuple((bit, out_stride[label]) for bit, label in enumerate(n2_order)),
        output_outer=tuple(
            (bit, out_stride[label]) for bit, label in enumerate(outer_order)
        ),
    )


def canonical_output_view(layout: tuple[Any, ...], dtype: Any, device: Any) -> Any:
    """Allocate the canonical buffer used by ``_pair`` and return its view."""
    import torch

    canonical_shape, order = tuple(layout[3]), tuple(layout[4])
    buffer = torch.empty(canonical_shape, dtype=dtype, device=device)
    return buffer.permute(order)
