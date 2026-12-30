"""Automatic training cuts preserve the sliced expectation and its pullback."""

from collections.abc import Callable
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network import training
from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
    _sliced_tn_dag,
    execute_sliced_tn_explicit_reverse,
)
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    automatic_training_cuts,
    select_training_cuts,
    training_batch_width,
)
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

pytestmark = pytest.mark.unit


def _ring() -> tuple[fq.Circuit, list[torch.Tensor]]:
    circuit = fq.Circuit(10, device="cpu", dtype=torch.complex128)
    parameters = []
    for layer in range(5):
        for wire in range(10):
            angle = torch.tensor(
                0.05 * (layer + 1) + 0.01 * wire,
                dtype=torch.float64,
                requires_grad=True,
            )
            parameters.append(angle)
            circuit.ry(wire, theta=angle)
        for wire in range(10):
            circuit.cx(wire, (wire + 1) % 10)
    return circuit, parameters


def test_projected_cuts_reduce_work_and_preserve_all_gradients() -> None:
    circuit, parameters = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    original = plan.slicing_plan(sliced_labels=(11, 12))
    chosen = select_training_cuts(plan, original)
    assert chosen == select_training_cuts(plan, original)
    assert chosen.n_slices == original.n_slices == 4
    assert chosen.slice_shape == original.slice_shape
    assert chosen.peak_bytes < original.peak_bytes
    assert chosen.total_estimated_cost < original.total_estimated_cost
    assert chosen.total_estimated_cost == 4 * sum(
        step.estimated_cost for step in chosen.contraction_path
    )
    assert chosen.peak_size == max(
        step.intermediate_size for step in chosen.contraction_path
    )
    assert _sliced_tn_dag(plan, chosen, None).objective == "quality_multistart"
    for node in plan.nodes:
        if sum(d > 1 for d in node.tensor.shape) < 2:
            assert set(chosen.sliced_labels).isdisjoint(node.labels)
    reference = plan.contract(strategy="quality_sliced", sliced_labels=(11, 12))
    gradients = torch.autograd.grad(reference.real.sum(), parameters, retain_graph=True)
    result = execute_sliced_tn_explicit_reverse(plan, chosen, parameters)
    torch.testing.assert_close(result.value.real, reference.real)
    torch.testing.assert_close(result.parameter_gradients, gradients)


def test_training_cut_fallbacks() -> None:
    circuit, _ = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    original = plan.slicing_plan(sliced_labels=(11, 12))
    for fallback in (
        replace(original, peak_size=16),
        replace(original, per_slice_cost=1),
        replace(original, slice_shape=(2, 3)),
        replace(original, canonicalize_unit_extent_labels=True),
        replace(original, budget_satisfied=False),
    ):
        assert select_training_cuts(plan, fallback) is fallback
    assert select_training_cuts(replace(plan, bsz=2), original) is original


@pytest.mark.parametrize(
    "option",
    [
        "sliced_labels",
        "checkpoint_directory",
        "checkpoint_budget_bytes",
        "slice_batch_size",
    ],
)
def test_explicit_controls_keep_original_cuts(
    monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    circuit, params = _ring()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(training, "_resolve_process_group", lambda group: group)
    monkeypatch.setattr(
        training,
        "automatic_training_cuts",
        lambda *_: pytest.fail("unexpected replanning"),
    )

    class StopPlanningError(Exception):
        pass

    def stop(*args: object, **kwargs: object) -> None:
        raise StopPlanningError

    monkeypatch.setattr(training, "plan_distributed_tn_slice_tasks", stop)
    with pytest.raises(StopPlanningError):
        training.train_distributed_tensor_network(
            circuit,
            params,
            steps=1,
            observable={0: "z"},
            sliced_labels=(11, 12) if option == "sliced_labels" else None,
            checkpoint_directory="unused" if option == "checkpoint_directory" else None,
            checkpoint_budget_bytes=(
                1000 if option == "checkpoint_budget_bytes" else None
            ),
            slice_batch_size=2 if option == "slice_batch_size" else 1,
        )


def test_automatic_schedule_reuse_and_width_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit, parameters = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    labels = (11, 12)
    first = automatic_training_cuts(plan, labels)
    with torch.no_grad():
        parameters[0].add_(0.125)
    fresh = build_tensor_network_expectation(circuit, z=[0])
    assert automatic_training_cuts(fresh, labels) is first
    assert automatic_training_cuts(fresh, (12, 13)) is not first
    assert training_batch_width(plan, first, {0: 2, 1: 2}) == 2
    assert training_batch_width(plan, first, {0: 1, 1: 3}) == 1
    large = replace(first, element_size_bytes=96 * 1024**2)
    assert training_batch_width(plan, large, {0: 2, 1: 2}) == 1


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_shared_angle_batch_matches_serial(dtype: torch.dtype) -> None:
    circuit = fq.Circuit(10, device="cpu", dtype=dtype)
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    params = [
        torch.tensor(0.15 + i * 0.025, dtype=real, requires_grad=True)
        for i in range(10)
    ]
    for _ in range(5):
        for i, angle in enumerate(params):
            circuit.rx(i, theta=angle)
        for i in range(10):
            circuit.cx(i, (i + 1) % 10)
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = automatic_training_cuts(plan, (11, 12))
    assert slicing.contraction_path_source == "native_training"
    serial = execute_sliced_tn_explicit_reverse(plan, slicing, params)
    for width in (1, 2, 4):
        batched = execute_sliced_tn_explicit_reverse(
            plan, slicing, params, slice_batch_size=width, compiled_reverse=True
        )
        torch.testing.assert_close(batched.value, serial.value)
        torch.testing.assert_close(
            batched.parameter_gradients, serial.parameter_gradients
        )
        assert batched.nonfinite_parameter_gradient_count == 0


@pytest.mark.parametrize("local_count", [2, 4])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_rank_local_gate_pullback(
    local_count: int, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This case measures the default joint VJP. The ordered mode below
    # explicitly checks that deterministic execution keeps separate VJPs.
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit = fq.Circuit(10, device="cpu", dtype=dtype)
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    angle = torch.tensor(0.18, dtype=real, requires_grad=True)
    unused = torch.tensor(0.31, dtype=real, requires_grad=True)
    for _ in range(5):
        for wire in range(10):
            circuit.rx(wire, theta=angle)
        for wire in range(10):
            circuit.cx(wire, (wire + 1) % 10)
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = automatic_training_cuts(plan, (11, 12))
    a, b = slicing.sliced_labels
    tasks = [((a, i % 2), (b, i // 2)) for i in range(local_count)]
    params = [angle, unused]
    singles = [
        execute_sliced_tn_explicit_reverse(
            plan, slicing, params, _task_assignments=[task]
        )
        for task in tasks
    ]

    grad = Mock(wraps=torch.autograd.grad)
    monkeypatch.setattr(torch.autograd, "grad", grad)
    result = execute_sliced_tn_explicit_reverse(
        plan, slicing, params, _task_assignments=tasks
    )
    assert grad.call_count == 1
    torch.testing.assert_close(
        result.value, torch.stack([x.value for x in singles]).sum(dim=0)
    )
    gradients = [x.parameter_gradients[0] for x in singles]
    torch.testing.assert_close(
        result.parameter_gradients[0],
        torch.stack([g for g in gradients if g is not None]).sum(dim=0),
    )
    assert result.parameter_gradients[1] is None


def test_rank_local_pullback_preserves_deterministic_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit, params = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = automatic_training_cuts(plan, (11, 12))
    a, b = slicing.sliced_labels
    tasks = [((a, 0), (b, i)) for i in range(2)]
    grad = Mock(wraps=torch.autograd.grad)
    monkeypatch.setattr(torch.autograd, "grad", grad)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert training_batch_width(plan, slicing, {0: 2, 1: 2}) == 1
    result = execute_sliced_tn_explicit_reverse(
        plan, slicing, params, _task_assignments=tasks
    )
    assert grad.call_count == len(tasks)
    assert result.nonfinite_parameter_gradient_count == 0


def test_layout_reuse_checks_labels_extents_and_outputs() -> None:
    from flagquantum.runtime.executors.tensor_network.training_cuts import (
        _training_layout,
    )
    from flagquantum.simulation.tensor_network.models import TensorNetworkNode

    circuit, _ = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    nodes = tuple(
        TensorNetworkNode(torch.ones(3, 2), (7, 9), key) for key in ("a", "b")
    )
    first = _training_layout(nodes)
    fresh = tuple(replace(node, tensor=torch.randn_like(node.tensor)) for node in nodes)
    assert _training_layout(fresh) is first
    with_output = replace(plan, nodes=fresh, output_labels=(7,))
    assert training._default_sliced_labels(
        with_output, slice_count=1, world_size=2
    ) == (9,)
    assert training._default_sliced_labels(
        replace(with_output, output_labels=(9,)), slice_count=1, world_size=3
    ) == (7,)
    renamed = tuple(replace(node, labels=(7, 11)) for node in fresh)
    assert _training_layout(renamed).internal == (7, 11)
    resized = replace(renamed[0], tensor=torch.ones(4, 2))
    with pytest.raises(ValueError, match="Inconsistent dimension"):
        _training_layout((resized, renamed[1]))
    assert _training_layout((resized, resized)).dims[7] == 4


def test_task_payload_is_independent_and_keeps_recursive_identity() -> None:
    from dataclasses import asdict

    from flagquantum.runtime.executors.tensor_network.sliced_tasks import (
        plan_distributed_tn_slice_tasks,
    )

    circuit, _ = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    tasks = plan_distributed_tn_slice_tasks(
        plan.slicing_plan(sliced_labels=(11, 12)), world_size=2, local_world_size=2
    )
    summary = tasks.summary()
    records = summary["tasks"]
    assert isinstance(records, tuple)
    assert records == tuple(asdict(t) for t in tasks.tasks)
    records[0].clear()
    tasks.validate()
    assert tasks.summary()["tasks"] == tuple(asdict(t) for t in tasks.tasks)


def test_native_schedule_rebinds_values_and_rechecks_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import sliced_reverse

    circuit, params = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = automatic_training_cuts(plan, (11, 12))
    assert slicing.contraction_path_source == "native_training"
    monkeypatch.setattr(
        sliced_reverse, "_last_schedule", ContextVar("test_native", default=None)
    )
    build = Mock(wraps=sliced_reverse._slice_schedule)
    monkeypatch.setattr(sliced_reverse, "_slice_schedule", build)
    execute_sliced_tn_explicit_reverse(plan, slicing, params)
    with torch.no_grad():
        params[0].add_(0.29)
    fresh = build_tensor_network_expectation(circuit, z=[0])
    result = execute_sliced_tn_explicit_reverse(fresh, slicing, params)
    assert build.call_count == 1
    expected = fresh.contract(strategy="quality_sliced", sliced_labels=(11, 12))
    torch.testing.assert_close(result.value, expected)
    torch.testing.assert_close(
        result.parameter_gradients,
        torch.autograd.grad(expected.real.sum(), params, retain_graph=True),
    )
    a, b = slicing.sliced_labels
    swapped = replace(slicing, sliced_labels=(b, a))
    execute_sliced_tn_explicit_reverse(fresh, swapped, params)
    assert build.call_count == 2
    schedule = sliced_reverse._last_schedule.get()
    assert schedule is not None and schedule.source is not None
    original = fresh.nodes[0]
    for modified in (
        replace(original, name="renamed"),
        replace(original, tensor=original.tensor.to(torch.complex64)),
    ):
        assert not schedule.matches_source(
            (modified, *fresh.nodes[1:]), schedule.source, swapped.sliced_labels
        )
    with pytest.raises(IndexError):
        execute_sliced_tn_explicit_reverse(
            fresh, swapped, params, _task_assignments=[((b, 2), (a, 0))]
        )
    alternate = replace(swapped, contraction_path=())
    execute_sliced_tn_explicit_reverse(fresh, alternate, params)
    assert build.call_count == 3


def test_incremental_savings_match_full_rescoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from math import prod

    from flagquantum.runtime.executors.tensor_network import training_rotations
    from flagquantum.simulation.tensor_network.models import DEFAULT_WRITE_WEIGHT

    circuit, _ = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    path = plan.quality_multistart_path()
    specs = tuple((v.name, v.labels, tuple(v.tensor.shape)) for v in plan.nodes)
    eligible = frozenset(
        k
        for _, labels, shape in specs
        for k, d in zip(labels, shape, strict=True)
        if d == 2
    )
    # Inspect the projection before any subsequent tree rotations.
    monkeypatch.setattr(training_rotations, "_rotated_path", lambda *_: None)
    chosen, projected = training_rotations._project_cuts(
        path, specs, plan.output_labels, eligible, 8, False
    )
    assert len(chosen) == 8
    removed: set[int] = set()
    for selected in chosen:
        score: dict[int, int] = {}
        for step in path:
            used = set(step.left_labels + step.right_labels)
            out = set(step.output_labels)
            products = step.estimated_cost >> len(used & removed)
            writes = step.intermediate_size >> len(out & removed)
            for label in (used & eligible) - removed:
                score[label] = score.get(label, 0) + products
                if label in out:
                    score[label] += DEFAULT_WRITE_WEIGHT * writes
        assert selected == max(score, key=lambda label: (score[label], -label))
        removed.add(selected)
    for before, after in zip(path, projected, strict=True):
        used = set(before.left_labels + before.right_labels)
        assert after.estimated_cost == before.estimated_cost >> len(used & removed)
        assert after.intermediate_size == prod(after.output_shape)
        assert removed.isdisjoint(
            after.left_labels + after.right_labels + after.output_labels
        )


def test_cut_cache_checks_the_last_operand_and_input_count() -> None:
    circuit, _ = _ring()
    plan = build_tensor_network_expectation(circuit, z=[0])
    labels = (11, 12)
    last = plan.nodes[-1]
    first = automatic_training_cuts(plan, labels)
    rebound = replace(last, tensor=last.tensor.clone())
    assert (
        automatic_training_cuts(
            replace(plan, nodes=(*plan.nodes[:-1], rebound)), labels
        )
        is first
    )
    for changed in (
        replace(last, name="another_observable"),
        replace(last, tensor=last.tensor.to(torch.complex64)),
    ):
        other = replace(plan, nodes=(*plan.nodes[:-1], changed))
        assert automatic_training_cuts(other, labels) is not first
        first = automatic_training_cuts(plan, labels)
    scalar = replace(last, labels=(), tensor=last.tensor.new_ones(()))
    longer = replace(plan, nodes=(*plan.nodes, scalar))
    assert automatic_training_cuts(longer, labels) is not first


def _dense_grid(side: int, depth: int = 6, *, mixed: bool = False) -> fq.Circuit:
    width = side**2
    circuit = fq.Circuit(width, device="cpu", dtype=torch.complex128)
    for layer in range(depth):
        for wire in range(width):
            gate = (
                (circuit.ry, circuit.rx, circuit.rz)[(wire + layer) % 3]
                if mixed
                else circuit.ry
            )
            gate(wire, theta=torch.tensor(0.2, dtype=torch.float64, requires_grad=True))
        for line in range(side):
            for i in range((layer // 2) % 2, side - 1, 2):
                if layer % 2:
                    start = i * side + line
                    circuit.cx(start, start + side)
                else:
                    start = line * side + i
                    circuit.cx(start, start + 1)

    return circuit


@pytest.mark.parametrize("depth", [4, 5])
def test_short_grid_fusion_preserves_pullback(
    monkeypatch: pytest.MonkeyPatch, depth: int
) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(8, depth), ((), (), tuple(range(64))), 4)
    assert cone is not None and cone.fuse_pairs
    params = tuple(op.params["theta"] for op in cone.program.instructions if op.params)
    plain, _ = replace(cone, fuse_pairs=False).bind_expectation()
    fused, _ = cone.bind_expectation()
    assert len(fused.nodes) < len(plain.nodes)
    results = []
    for plan in (plain, fused):
        labels = training._default_sliced_labels(plan, slice_count=2, world_size=4)
        cuts = automatic_training_cuts(plan, labels, materialize=True)
        results.append(execute_sliced_tn_explicit_reverse(plan, cuts, params))
    expected, actual = results
    torch.testing.assert_close(actual.value, expected.value, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(
        actual.parameter_gradients,
        expected.parameter_gradients,
        atol=1e-12,
        rtol=1e-11,
    )


def test_five_layer_grid_limits_projected_tape(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(16, 5), ((), (), tuple(range(256))), 4)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=4)
    chosen = automatic_training_cuts(plan, labels, materialize=True)
    assert chosen.n_slices == 4 and chosen.contraction_path
    assert chosen.peak_bytes <= 16 * 1024**2
    assert (
        sum(s.intermediate_size for s in chosen.contraction_path) * 16 < 128 * 1024**2
    )


def test_terminal_target_traces_bound_wide_grid_tape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(16), ((), (), tuple(range(256))), 4)
    assert cone is not None
    plan, count = cone.bind_expectation()
    assert len(plan.nodes) > 2048
    assert any(node.name.endswith(":crossing") for node in plan.nodes)
    assert len(plan.nodes) == 2 * count + 257 + 112
    for world in (4, 8):
        labels = training._default_sliced_labels(plan, slice_count=2, world_size=world)
        chosen = automatic_training_cuts(plan, labels, materialize=True)
        assert chosen.n_slices == world
        assert chosen.peak_bytes <= 8 * 1024**2
        assert chosen.per_slice_cost < 500_000_000
        assert chosen.contraction_path
        assert (
            sum(s.intermediate_size for s in chosen.contraction_path) * 16
            < 128 * 1024**2
        )


def test_dense_grid_splits_high_rank_tape_for_real_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        _slice_schedule,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.simulation.tensor_network.contraction import _slice_nodes

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(12), ((), (), tuple(range(144))), 4)
    assert cone is not None
    plan = build_tensor_network_expectation(cone.bind(), z=cone.axes[2])
    for world in (4, 8):
        labels = training._default_sliced_labels(plan, slice_count=2, world_size=world)
        chosen = automatic_training_cuts(plan, labels, materialize=True)
        assert chosen.n_slices == 16
        assert chosen.peak_size <= 1 << 24
        assert chosen.total_estimated_cost < 89_000_000_000
        nodes = _slice_nodes(plan.nodes, dict.fromkeys(chosen.sliced_labels, 0))
        schedule = _slice_schedule(
            replace(plan, nodes=nodes, path=()),
            chosen.contraction_path,
            1,
            "quality_multistart",
        )
        compact = schedule.compact
        assert compact is not None
        assert max(len(v.shape) for v in schedule.dag.values) > 25
        assert max(len(v.shape) for v in compact.dag.values) <= 25
        assert compact.layout.keys == schedule.layout.keys
        assert compact.dag.values[-1].shape == schedule.dag.values[-1].shape
        assert [s.numel() for s in compact.layout.shapes] == [
            s.numel() for s in schedule.layout.shapes
        ]


def test_dense_grid_uses_crossing_bonds_before_sweep_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.staged_cuts import (
        staged_training_cuts,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(18), ((), (), tuple(range(324))), 4)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    for world in (4, 8):
        labels = training._default_sliced_labels(plan, slice_count=2, world_size=world)
        chosen = automatic_training_cuts(plan, labels, materialize=True)
        assert chosen.n_slices == world
        assert chosen.contraction_path_source == "native_training"
        assert chosen.peak_size <= 1 << 21
        assert chosen.per_slice_cost < 4_000_000_000
        inputs = sum(node.tensor.numel() for node in plan.nodes)
        writes = sum(step.intermediate_size for step in chosen.contraction_path)
        assert (inputs + writes) * chosen.element_size_bytes < 640 * 1024**2
        staged = staged_training_cuts(plan, chosen, world)
        assert staged is not None and staged.projection is not None
        assert len(staged.groups) == 5 and len(staged.reductions) == 4
        assert all(2 ** len(group) == world for group in staged.groups)
        assert len({staged.assignment(rank) for rank in range(world)}) == world
        assert len(staged.path) == len(chosen.contraction_path) + 4
        assert max(step.intermediate_size for step in staged.path) <= 2**21 // world
        assert sum(step.estimated_cost for step in staged.path) < (
            1_500_000_000 if world == 4 else 850_000_000
        )
        traffic = 2 * sum(staged.path[i].intermediate_size for i in staged.reductions)
        assert traffic == 2**21
        assert 2 * (traffic + sum(s.intermediate_size for s in staged.path)) <= writes


def test_paired_row_order_preserves_grid_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.runtime.executors.tensor_network.training_rotations import (
        _rotate_binary_path,
    )
    from flagquantum.runtime.executors.tensor_network.training_sweep import (
        paired_row_sweep,
    )
    from flagquantum.simulation.tensor_network.stages import execute_pair_steps

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(6), ((), (), tuple(range(36))), 4)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    path = paired_row_sweep(plan)
    assert len(path) == len(plan.nodes) - 1
    assert not paired_row_sweep(replace(plan, n_qubits=35))
    nodes = list(plan.nodes)
    nodes[-1] = replace(nodes[-1], labels=(-1, *nodes[-1].labels[1:]))
    assert not paired_row_sweep(replace(plan, nodes=tuple(nodes)))
    expected = plan.contract(strategy="quality_greedy").real.sum()
    angles = [op.params["theta"] for op in cone.program.instructions if op.params]
    reference = torch.autograd.grad(expected, angles, retain_graph=True)
    specs = tuple((n.name, n.labels, tuple(n.tensor.shape)) for n in plan.nodes)
    refined = _rotate_binary_path(path, specs, plan.output_labels, frozenset(), True)
    assert max(step.intermediate_size for step in refined) <= 1 << 18
    actual = execute_pair_steps(plan.nodes, plan.output_labels, refined)
    torch.testing.assert_close(actual.real.sum(), expected, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(
        torch.autograd.grad(actual.real.sum(), angles),
        reference,
        atol=1e-11,
        rtol=1e-11,
    )


def test_over_budget_grid_sweeps_pairs_of_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(20), ((), (), tuple(range(400))), 4)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    for world in (4, 8):
        labels = training._default_sliced_labels(plan, slice_count=2, world_size=world)
        chosen = automatic_training_cuts(plan, labels, materialize=True)
        assert chosen.n_slices == world
        assert len(chosen.contraction_path) == len(plan.nodes) - 1
        assert chosen.peak_size <= 1 << 24
        assert chosen.per_slice_cost < 25_000_000_000
        assert (
            sum(step.intermediate_size for step in chosen.contraction_path) * 16
            < 5 * 1024**3 // 2
        )


def test_binary_rotations_revisit_changed_child_and_parent() -> None:
    from flagquantum.runtime.executors.tensor_network.training_rotations import (
        _rotate_binary_path,
    )
    from flagquantum.simulation.tensor_network.contraction import (
        _pair_steps_from_dynamic_path,
    )
    from flagquantum.simulation.tensor_network.models import TensorNetworkNode
    from flagquantum.simulation.tensor_network.stages import execute_pair_steps

    # Seven sites on a ring with extra bonds (4,6), (0,6) and (2,3).
    # The first pass changes both a previously scored child and the
    # grandchildren of its parent. Both need another look to reach this tree.
    labels = ((0, 6, 8), (0, 1), (1, 2, 9), (2, 3, 9), (3, 4, 7), (4, 5), (5, 6, 7, 8))
    rng = torch.Generator().manual_seed(6)
    nodes = tuple(
        TensorNetworkNode(
            torch.randn((2,) * len(row), dtype=torch.float64, generator=rng),
            row,
            str(i),
        )
        for i, row in enumerate(labels)
    )
    specs = tuple((n.name, n.labels, tuple(n.tensor.shape)) for n in nodes)
    order = [(0, 6), (1, 4), (3, 2), (2, 0), (1, 2), (0, 1)]
    original = _pair_steps_from_dynamic_path(nodes, (), order)
    rotated = _rotate_binary_path(original, specs, (), frozenset(), False)
    assert (rotated[-1].left, rotated[-1].right) == ("(2,3)", "((((0,6),1),5),4)")
    assert sum(step.estimated_cost for step in rotated) == 100
    assert sum(step.intermediate_size for step in rotated) == 33
    torch.testing.assert_close(
        execute_pair_steps(nodes, (), rotated), execute_pair_steps(nodes, (), original)
    )


@pytest.mark.parametrize(
    "limit, crossing, partition",
    [(None, 6, False), (270, 6, False), (300, 10, False), (300, 10, True)],
)
def test_exposed_grid_bonds_preserve_values_and_pullbacks(
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
    crossing: int,
    partition: bool,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cone as binder
    from flagquantum.runtime.executors.tensor_network.training_sweep import (
        paired_row_sweep,
    )
    from flagquantum.simulation.tensor_network.stages import execute_pair_steps

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = binder.training_cone(_dense_grid(6), ((), (), tuple(range(36))), 4)
    assert cone is not None
    angles = [op.params["theta"] for op in cone.program.instructions if op.params]
    for _ in range(2):
        with torch.no_grad():
            angles[2].add_(-0.2)
        if limit is not None:
            monkeypatch.setattr(binder, "_PACKED_REPLAY_LIMIT", limit)
        monkeypatch.setattr(binder, "_SWEEP_NODE_LIMIT", 0)
        plan, count = cone.bind_expectation()
        assert any(n.name.endswith(":prepared") for n in plan.nodes) == (
            limit is not None
        )
        assert sum(n.name.endswith(":crossing") for n in plan.nodes[:count]) == crossing
        if limit is not None:
            assert len(plan.nodes) <= limit
        assert plan.nodes[2 * count].name == "batch_identity"
        actual = execute_pair_steps(
            plan.nodes, plan.output_labels, paired_row_sweep(plan, partition=partition)
        ).real.sum()
        monkeypatch.setattr(binder, "_SWEEP_NODE_LIMIT", 3072)
        original, _ = cone.bind_expectation()
        expected = original.contract(strategy="quality_greedy").real.sum()
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(
            torch.autograd.grad(actual, angles),
            torch.autograd.grad(expected, angles),
            atol=1e-11,
            rtol=1e-11,
        )


def test_prepared_grid_fits_one_real_replay_tape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cuts as cuts
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        _slice_schedule,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.simulation.tensor_network.contraction import _slice_nodes

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(22), ((), (), tuple(range(484))), 4)
    assert cone is not None
    plan, count = cone.bind_expectation()
    assert len(plan.nodes) <= 4096
    assert sum(x.name.endswith(":prepared") for x in plan.nodes[:count]) == 242
    assert plan.nodes[2 * count].name == "batch_identity"

    for world in (2, 4, 8):
        labels = training._default_sliced_labels(plan, slice_count=2, world_size=world)
        chosen = automatic_training_cuts(plan, labels, materialize=True)
        if world == 8:
            assert chosen.n_slices == 8
            assert chosen.peak_size <= 1 << 24
            assert chosen.per_slice_cost < 100_000_000_000
        else:
            assert chosen.n_slices == 4
            assert chosen.peak_size == 1 << 25
            assert chosen.total_estimated_cost < 520_000_000_000
        nodes = _slice_nodes(plan.nodes, dict.fromkeys(chosen.sliced_labels, 0))
        sch = _slice_schedule(
            replace(plan, nodes=nodes, path=()),
            chosen.contraction_path,
            1,
            "quality_multistart",
        )
        assert sch.dag.values[-1].shape == (1,)
        compact = sch.compact
        assert compact is not None
        assert compact.dag.values[-1].shape == ((1,) if world == 8 else ())
        assert compact.layout.tape_bytes <= (5.25 if world == 8 else 6.75) * 1024**3
        assert compact.layout.elements == sch.layout.elements <= 65536
        assert max(len(v.shape) for v in compact.dag.values) <= 25

    # Both the four-rank retry and the eight-rank default fit six GiB.
    monkeypatch.setattr(cuts, "_SINGLE_REAL_TAPE_LIMIT", 6 * 1024**3)
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=4)
    retry = cuts._grid_cuts(plan, labels)
    assert retry is not None and retry.n_slices == 8
    monkeypatch.setattr(cuts, "_SINGLE_REAL_TAPE_LIMIT", 1)
    assert cuts._grid_cuts(plan, labels) is None


@pytest.mark.parametrize("layout", ["prepared", "crossing", "traced"])
@pytest.mark.parametrize("mixed", [False, True])
def test_grid_layout_rebinds_new_parameters_and_checks_omissions(
    monkeypatch: pytest.MonkeyPatch, layout: str, mixed: bool
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cone as binder
    from flagquantum.simulation.tensor_network.models import (
        TensorNetworkExpectationPlan,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    if layout != "traced":
        monkeypatch.setattr(binder, "_SWEEP_NODE_LIMIT", 0)
    if layout == "prepared":
        monkeypatch.setattr(binder, "_PACKED_REPLAY_LIMIT", 300)
    axes = ((), (), tuple(range(36)))
    first = binder.training_cone(_dense_grid(6, mixed=mixed), axes, 4)
    second = binder.training_cone(_dense_grid(6, mixed=mixed), axes, 4)
    assert first is not None and second is not None
    first.bind_expectation()
    angles = [op.params["theta"] for op in second.program.instructions if op.params]
    with torch.no_grad():
        for i, angle in enumerate(angles):
            angle.fill_((i % 19 - 8) / 7)
    with monkeypatch.context() as patch:
        patch.setattr(binder, "_bind_expectation", Mock(side_effect=AssertionError))
        cached, n = second.bind_expectation()
        with torch.no_grad():
            second.omitted[0].fill_(float("inf"))
        with pytest.raises(ValueError, match="nonfinite"):
            second.bind_expectation()
        with torch.no_grad():
            second.omitted[0].zero_()
    monkeypatch.setattr(binder, "_last_grid", ContextVar("empty_grid", default=None))
    fresh, m = second.bind_expectation()
    assert n == m and cached.output_labels == fresh.output_labels
    for a, b in zip(cached.nodes, fresh.nodes, strict=True):
        assert (a.labels, a.name, a.metadata) == (b.labels, b.name, b.metadata)
        torch.testing.assert_close(a.tensor, b.tensor)

    def pullback(plan: TensorNetworkExpectationPlan) -> tuple[torch.Tensor, ...]:
        flat = torch.cat([x.tensor.flatten() for x in plan.nodes])
        weights = torch.arange(flat.numel(), dtype=torch.float64).sin()
        return torch.autograd.grad(flat.real @ weights, angles)

    torch.testing.assert_close(
        pullback(fresh), pullback(cached), atol=1e-12, rtol=1e-12
    )


def test_grid_angle_pullback_restores_optimizer_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.distributed import placement
    from flagquantum.runtime.executors.tensor_network import (
        distributed_sliced_reverse as reverse,
    )
    from flagquantum.runtime.executors.tensor_network.sliced_tasks import (
        plan_distributed_tn_slice_tasks,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(6), ((), (), tuple(range(36))), 4)
    assert cone is not None
    cone.bind_expectation()
    live = tuple(op.params["theta"] for op in cone.program.instructions if op.params)
    params = (*cone.omitted, *reversed(live))
    batch = cone.angle_batch(params)
    assert batch is not None
    assert cone.angle_batch(params[:-1]) is None
    assert cone.angle_batch((*params, params[0])) is None
    instructions = list(cone.program.instructions)
    index = batch.grid.order[0]
    instructions[index] = replace(
        instructions[index], params={"theta": batch.ordered[1]}
    )
    shared = replace(
        cone, program=replace(cone.program, instructions=tuple(instructions))
    )
    assert shared.angle_batch(params) is None
    hook = live[0].register_hook(lambda grad: grad * 2)
    try:
        assert batch.bind(cone) is None
    finally:
        hook.remove()
    with torch.no_grad():
        for i, angle in enumerate(params):
            angle.fill_(0.005 * (i % 23))
    plan, count = cone.bind_expectation()
    bound = batch.bind(cone)
    assert bound is not None
    packed, n, angles = bound
    values = torch.stack(params).detach() + 0.125
    updated = batch.angles(cone, values)
    assert updated is not None and updated.is_leaf and updated.requires_grad
    torch.testing.assert_close(updated, angles + 0.125)
    assert n == count
    cuts = training._default_sliced_labels(plan, slice_count=2, world_size=1)
    slicing = automatic_training_cuts(plan, cuts, materialize=True)
    tasks = plan_distributed_tn_slice_tasks(slicing, world_size=1, local_world_size=1)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "all_reduce", Mock())
    monkeypatch.setattr(reverse, "_resolve_process_group", lambda group: group)
    monkeypatch.setattr(placement, "resolve_local_world_size", lambda world: 1)
    run = reverse.execute_distributed_sliced_tn_explicit_reverse
    expected = run(plan, slicing, tasks, params, _ket_count=count)
    actual = run(
        packed,
        slicing,
        tasks,
        params,
        _ket_count=n,
        _angle_batch=(angles, batch.indices),
    )
    torch.testing.assert_close(actual.value, expected.value)
    torch.testing.assert_close(actual.parameter_gradients, expected.parameter_gradients)
    assert any(g.abs().item() > 1e-6 for g in actual.parameter_gradients)
    assert all(not g.item() for g in actual.parameter_gradients[: len(cone.omitted)])


@pytest.mark.parametrize("family", ["rx", "ry", "rz", "mixed", "xyz"])
@pytest.mark.parametrize("mode", ["traced", "crossing", "prepared"])
def test_grid_packing_preserves_cut_values_and_angle_gradients(
    monkeypatch: pytest.MonkeyPatch, family: str, mode: str
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cone as binder
    from flagquantum.runtime.executors.tensor_network.grid_replay import _GridPacking
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _pack_expectation_slices,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    if mode != "traced":
        monkeypatch.setattr(binder, "_SWEEP_NODE_LIMIT", 0)
    if mode == "prepared":
        monkeypatch.setattr(binder, "_PACKED_REPLAY_LIMIT", 300)
    cone = binder.training_cone(_dense_grid(6), ((), (), tuple(range(36))), 4)
    assert cone is not None
    if family == "xyz":
        ops = tuple(
            replace(op, name=("rx", "ry", "rz")[i % 3]) if op.name == "ry" else op
            for i, op in enumerate(cone.program.instructions)
        )
    elif family == "mixed":
        # One RX surrounded by RY rotations must retain complex storage
        # even if the first producer is real.
        ops = tuple(
            replace(op, name="rx") if i == 1 else op
            for i, op in enumerate(cone.program.instructions)
        )
    else:
        ops = tuple(
            replace(op, name=family) if op.name == "ry" else op
            for op in cone.program.instructions
        )
    cone = replace(cone, program=replace(cone.program, instructions=ops))
    params = tuple(op.params["theta"] for op in ops if op.params)
    plan, k = cone.bind_expectation()
    batch = cone.angle_batch(params)
    assert batch is not None
    grid = batch.grid
    if family == "mixed":
        assert ops[grid.order[0]].name == "ry"
        assert len(grid.rotations[1]) == 1
        assert not grid.real_rotations
    assert bool(grid.initial) == (mode != "prepared")
    assert bool(grid.groups[-1]) == (mode != "traced")
    # Slice both halves and the last traced target. Each step must use
    # the updated angles, even though packing was planned on the first.
    labels = (
        plan.nodes[0].labels[-1],
        plan.nodes[k].labels[-1],
        plan.nodes[-1].labels[-1],
    )
    row = tuple((label, i % 2) for i, label in enumerate(dict.fromkeys(labels)))
    rows = (row, tuple((label, 1 - value) for label, value in row))
    packing = _GridPacking.build(grid, plan, rows)
    with torch.no_grad():
        for i, p in enumerate(params):
            p.fill_((i % 17 - 8) / 5)
    bound = batch.bind(cone)
    assert bound is not None
    fresh, _, angles = bound
    # A capture reuses only the gather map, even if its old buffer changes.
    packing.constants.zero_()
    packing = _GridPacking.build(grid, fresh, (), packing.indices)
    # RY packing can share the real ket and bra. The ordinary binder and
    # traced target products retain the original complex arithmetic.
    blocks, traces = grid.blocks(cone.program, cone.device, angles, packing=True)
    dtype = torch.float64 if family == "ry" else torch.complex128
    assert all(t.dtype == dtype for t in blocks)
    assert traces.dtype == torch.complex128
    assert all(n.tensor.dtype == torch.complex128 for n in fresh.nodes)
    assert (packing.rotations is not None) == (family in ("mixed", "xyz"))
    actual = packing.pack(grid, cone, angles)
    assert actual.dtype == torch.complex128
    expected = _pack_expectation_slices(fresh.nodes, rows, k)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    t = torch.arange(actual.numel(), dtype=torch.float64)
    seed = torch.complex(t.sin(), t.cos())
    torch.testing.assert_close(
        torch.autograd.grad(torch.vdot(seed, actual.flatten()).real, angles),
        torch.autograd.grad(torch.vdot(seed, expected.flatten()).real, angles),
        atol=1e-12,
        rtol=1e-12,
    )

    if family == "xyz":
        from flagquantum.runtime.executors.tensor_network import grid_replay

        # Run both capture bodies on CPU, including an intervening forward
        # with different angles before consuming the first cotangent.
        monkeypatch.setattr(grid_replay, "_warmup", Mock())
        monkeypatch.setattr(grid_replay, "cuda_warmup_stream", lambda _: nullcontext())

        def capture(
            device: torch.device,
            inputs: tuple[torch.Tensor, ...],
            execute: Callable[[], torch.Tensor],
            *,
            warmed: bool,
        ) -> Mock:
            assert device == angles.device and warmed

            def replay(*, upload: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
                target, source = upload
                assert target is inputs[0]
                target.copy_(source)
                return execute()

            return Mock(replay=replay)

        monkeypatch.setattr(grid_replay, "capture_cuda_graph", capture)
        single = replace(packing, indices=packing.indices[:1])
        graphs = grid_replay._GateGraphs.capture(single, grid, cone, angles)
        assert graphs is not None
        first = graphs.pack(angles)
        second = graphs.pack(angles + 0.2)
        assert not torch.equal(first, second)
        for values, result, cotangent in (
            (angles, first, seed[: first.numel()]),
            (angles + 0.2, second, seed[first.numel() :]),
        ):
            eager = single.pack(grid, cone, values)
            torch.testing.assert_close(result, eager)
            (gradient,) = torch.autograd.grad(
                torch.vdot(cotangent, eager.flatten()).real, values
            )
            torch.testing.assert_close(
                graphs.vjp(values, cotangent), gradient, atol=1e-12, rtol=1e-12
            )
        monkeypatch.setattr(
            grid_replay, "capture_cuda_graph", Mock(side_effect=[Mock(), None])
        )
        assert grid_replay._GateGraphs.capture(single, grid, cone, angles) is None


@pytest.mark.parametrize("world", [2, 4])
def test_grid_replay_fallback_rebinds_current_angles(
    monkeypatch: pytest.MonkeyPatch,
    world: int,
) -> None:
    from flagquantum.runtime.distributed import placement
    from flagquantum.runtime.executors.tensor_network import (
        distributed_sliced_reverse as reverse,
    )
    from flagquantum.runtime.executors.tensor_network.grid_replay import _GridReplay
    from flagquantum.runtime.executors.tensor_network.sliced_tasks import (
        plan_distributed_tn_slice_tasks,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(6), ((), (), tuple(range(36))), 4)
    assert cone is not None
    params = tuple(op.params["theta"] for op in cone.program.instructions if op.params)
    initial, k = cone.bind_expectation()
    batch = cone.angle_batch(params)
    assert batch is not None
    labels = training._default_sliced_labels(initial, slice_count=2, world_size=4)
    cuts = automatic_training_cuts(initial, labels, materialize=True)
    tasks = plan_distributed_tn_slice_tasks(
        cuts, world_size=world, local_world_size=world
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: world)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "all_reduce", Mock())
    monkeypatch.setattr(reverse, "_resolve_process_group", lambda group: group)
    monkeypatch.setattr(placement, "resolve_local_world_size", lambda size: world)
    run = reverse.execute_distributed_sliced_tn_explicit_reverse
    before = run(initial, cuts, tasks, params, _ket_count=k)
    replay = _GridReplay.prepare(
        cone,
        batch.grid,
        initial,
        cuts,
        tuple(t.assignments for t in tasks.tasks if t.owner_rank == 0),
        placement=(0, world),
    )
    assert replay is not None
    cached = _GridReplay.cached(batch.grid, 0, world, cone.device)
    assert cached is not None and cached.slicing is cuts
    assert _GridReplay.cached(batch.grid, 1, world, cone.device) is None
    assert _GridReplay.cached(batch.grid, 0, world * 2, cone.device) is None
    assert _GridReplay.cached(batch.grid, 0, world, torch.device("meta")) is None
    assert _GridReplay.cached(replace(batch.grid), 0, world, cone.device) is None
    # A warm call must reject unrelated schedules before packing new angles.
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        _last_schedule,
    )

    assignments = tuple(t.assignments for t in tasks.tasks if t.owner_rank == 0)
    for invalid in (
        replace(replay.schedule, objective="external_cotengra"),
        replace(
            replay.schedule,
            layout=replace(replay.schedule.layout, elements=262145),
        ),
    ):
        token = _last_schedule.set(invalid)
        try:
            assert _GridReplay.cached(batch.grid, 0, world, cone.device) is None
            assert (
                _GridReplay.prepare(cone, batch.grid, initial, cuts, assignments)
                is None
            )
        finally:
            _last_schedule.reset(token)
    assert len(replay.packing.indices) == 4 // world
    assert bool(replay.shared) == (world == 2)
    with torch.no_grad():
        for p in params:
            p.add_(0.08)
    bound = batch.bind(cone)
    assert bound is not None
    fresh, _, angles = bound
    # Explicit preparation still rebuilds constants from its arguments.
    warm = _GridReplay.prepare(cone, batch.grid, fresh, cuts, assignments)
    assert warm is not None
    rebound = cached.bind(replace(cone))
    assert rebound.cone is not cone and rebound.packing is replay.packing
    torch.testing.assert_close(
        rebound.packing.pack(batch.grid, rebound.cone, angles),
        warm.packing.pack(batch.grid, cone, angles),
        rtol=0,
        atol=0,
    )
    assert warm.packing.indices is replay.packing.indices
    assert warm.packing.constants is not replay.packing.constants
    other = tuple(t.assignments for t in tasks.tasks if t.owner_rank == 1)
    moved = _GridReplay.prepare(cone, batch.grid, fresh, cuts, other)
    assert moved is not None
    assert moved.packing.indices is not warm.packing.indices
    assert not torch.equal(moved.packing.indices[0], warm.packing.indices[0])
    rebuilt = _GridReplay.prepare(cone, batch.grid, fresh, cuts, assignments)
    assert rebuilt is not None
    assert rebuilt.packing.indices is not moved.packing.indices
    torch.testing.assert_close(
        warm.packing.pack(batch.grid, cone, angles),
        rebuilt.packing.pack(batch.grid, cone, angles),
        rtol=0,
        atol=0,
    )
    expected = run(
        fresh, cuts, tasks, params, _ket_count=k, _angle_batch=(angles, batch.indices)
    )
    assert not torch.equal(before.value, expected.value)
    # CPU cannot use a CUDA graph. The stale initial plan must never
    # supply the values or the backward graph in this fallback.
    actual = run(
        initial,
        cuts,
        tasks,
        params,
        _ket_count=k,
        _angle_batch=(angles, batch.indices),
        _grid_replay=replay,
    )
    torch.testing.assert_close(actual.value, expected.value)
    torch.testing.assert_close(actual.parameter_gradients, expected.parameter_gradients)

    if world == 2:
        from flagquantum.runtime.executors.tensor_network import grid_replay
        from flagquantum.runtime.executors.tensor_network.slice_replay import _Snapshot

        # Supply CPU snapshots for both streaming and batched replay.
        sch = replay.schedule.compact or replay.schedule
        snapshot = _Snapshot(
            sch.layout.keys, sch.layout.shapes, torch.Size(sch.dag.values[-1].shape)
        )
        monkeypatch.setattr(grid_replay, "_replay_enabled", lambda *args: True)
        for width in (1, 2):
            with torch.no_grad():
                rows = replay.packing.pack(batch.grid, cone, angles)
                results = [snapshot.execute(sch.dag, sch.reverse, row) for row in rows]
            packed = Mock(return_value=(snapshot, results, False, width))
            monkeypatch.setattr(grid_replay, "_run_packed", packed)
            bound = batch.bind(cone)
            assert bound is not None
            actual = run(
                initial,
                cuts,
                tasks,
                params,
                _ket_count=k,
                _angle_batch=(bound[2], batch.indices),
                _grid_replay=replay,
            )
            assert packed.call_args.args[-1] == replay.shared
            assert actual.local_cuda_graph_replays == 2 // width
            assert (
                actual.local_forward_operation_count
                == expected.local_forward_operation_count
            )
            assert (
                actual.local_reverse_operation_count
                == expected.local_reverse_operation_count
            )
            torch.testing.assert_close(actual.value, expected.value)
            torch.testing.assert_close(
                actual.parameter_gradients, expected.parameter_gradients
            )


def test_grid_replay_reverse_budget_tracks_row_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import compiled_execution as ce
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _compile_validated_reverse,
        compile_tn_reverse_schedule,
    )
    from flagquantum.runtime.executors.tensor_network.reverse_dag import (
        plan_explicit_tn_reverse_dag,
    )
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _pack_local_slices,
        _ReplayLayout,
        _Snapshot,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(16, 4), ((), (), tuple(range(256))), 4)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=4)
    cuts = automatic_training_cuts(plan, labels, materialize=True)
    dag = _sliced_tn_dag(plan, cuts, None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    single = _compile_validated_reverse(dag, reverse, 1)
    ordinary = compile_tn_reverse_schedule(dag, reverse)
    four = _compile_validated_reverse(dag, reverse, 4)
    assert single.kernel_launch_count < four.kernel_launch_count
    assert four == ordinary
    assert _compile_validated_reverse(dag, reverse, 1) is single
    # Give a single row the same tight budget. Splitting oversized height
    # buckets should preserve the savings from all the smaller buckets.
    with monkeypatch.context() as patch:
        patch.setattr(ce, "_REVERSE_SCHEDULE_CACHE", {})
        patch.setattr(ce, "_STACK_BYTES", ce._STACK_BYTES // 4)
        split = _compile_validated_reverse(dag, reverse, 1)
        assert (
            single.kernel_launch_count
            < split.kernel_launch_count
            < four.kernel_launch_count
        )
    layout = _ReplayLayout.from_dag(dag)
    snapshot = _Snapshot(
        layout.keys, layout.shapes, torch.Size(dag.values[-1].shape), single
    )
    with torch.no_grad():
        assignments = [tuple((key, 0) for key in cuts.sliced_labels)]
        row = _pack_local_slices(plan.nodes, assignments)[0].real.contiguous()
        expected = replace(snapshot, schedule=None).execute(dag, reverse, row)
        for schedule in (single, split):
            actual = replace(snapshot, schedule=schedule).execute(dag, reverse, row)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("side", [20, 22])
def test_grid_stages_bound_peak_and_cover_each_binary_assignment(
    monkeypatch: pytest.MonkeyPatch,
    world: int,
    side: int,
) -> None:
    from flagquantum.runtime.executors.tensor_network.staged_cuts import (
        staged_training_cuts,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(side), ((), (), tuple(range(side**2))), world)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=world)
    original = automatic_training_cuts(plan, labels, materialize=True)
    staged = staged_training_cuts(plan, original, world)
    assert staged is not None
    peak = max(step.intermediate_size for step in staged.path)
    cost = sum(step.estimated_cost for step in staged.path)
    if side == 22:
        assert len(staged.groups) == 3 and len(staged.reductions) == 2
        assert staged.projection is None
        assert peak <= original.peak_size // 4
        assert cost < original.per_slice_cost // 2
    else:
        assert len(staged.groups) == 5 and len(staged.reductions) == 4
        assert staged.projection is not None
        assert len(staged.projection.selectors) == 4
        assert peak <= original.peak_size // 2
        # Include the forward and reverse copies at all four boundaries.
        before = sum(step.intermediate_size for step in original.contraction_path)
        after = sum(step.intermediate_size for step in staged.path)
        boundaries = sum(staged.path[i].intermediate_size for i in staged.reductions)
        assert boundaries == 4 * (1 << 20)
        assert after + 2 * boundaries < 0.75 * before
        assert cost < 0.6 * original.per_slice_cost
    for group in staged.groups:
        assert len(group) == world.bit_length() - 1
        assert (
            len(
                {
                    tuple(dict(staged.assignment(r))[k] for k in group)
                    for r in range(world)
                }
            )
            == world
        )
    # Four independent slices can be redistributed as two staged rows.
    # An eight-slice plan still cannot be used by two workers.
    two = staged_training_cuts(plan, original, 2)
    assert (two is not None) == (world == 4)
    assert (
        staged_training_cuts(
            plan, replace(original, sliced_labels=(labels[0],) * len(labels)), world
        )
        is None
    )


@pytest.mark.parametrize("side,groups", [(18, 5), (20, 3), (22, 3)])
def test_two_ranks_compare_both_independent_grid_rows(
    monkeypatch: pytest.MonkeyPatch, side: int, groups: int
) -> None:
    from flagquantum.runtime.executors.tensor_network.staged_cuts import (
        staged_training_cuts,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(
        _dense_grid(side, mixed=True), ((), (), tuple(range(side**2))), 2
    )
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=2)
    original = automatic_training_cuts(plan, labels, materialize=True)
    assert original.n_slices == 4
    staged = staged_training_cuts(plan, original, 2)
    assert staged is not None
    assert len(staged.groups) == groups
    assert len(staged.reductions) == groups - 1
    assert all(len(group) == 1 for group in staged.groups)
    for rank in range(2):
        assert staged.assignment(rank) == tuple(
            (group[0], rank) for group in staged.groups
        )
    # Rows execute serially, so compare peak against one row and charge
    # boundary writes to both the forward and reverse.
    assert max(s.intermediate_size for s in staged.path) <= original.peak_size
    assert sum(s.estimated_cost for s in staged.path) < original.per_slice_cost
    traffic = 2 * sum(staged.path[i].intermediate_size for i in staged.reductions)
    assert sum(s.intermediate_size for s in staged.path) + traffic < sum(
        s.intermediate_size for s in original.contraction_path
    )
    assert staged_training_cuts(plan, replace(original, slice_shape=(4,)), 2) is None
    assert staged_training_cuts(plan, replace(original, per_slice_cost=1), 2) is None


def test_wide_grid_checks_fallback_and_staged_tapes_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cuts as cuts
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _SINGLE_REAL_TAPE_LIMIT,
    )
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        _slice_schedule,
    )
    from flagquantum.runtime.executors.tensor_network.staged_cuts import (
        staged_training_cuts,
    )
    from flagquantum.runtime.executors.tensor_network.staged_replay import (
        _bounded_wide_grid,
        _stage_link_budget_ms,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.simulation.tensor_network.contraction import _slice_nodes

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(24), ((), (), tuple(range(576))), 8)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=8)
    fallback = automatic_training_cuts(plan, labels, materialize=True)
    assert fallback.n_slices == 1024 and fallback.peak_size <= 1 << 25
    assert len(plan.nodes) > 4096
    staged = staged_training_cuts(plan, fallback, 8)
    assert staged is not None
    assert _bounded_wide_grid(staged)
    assert not _bounded_wide_grid(replace(staged, reductions=staged.reductions * 2))
    for index, limit in ((staged.reductions[0], 1 << 24), (0, 1 << 25)):
        modified = list(staged.path)
        modified[index] = replace(modified[index], intermediate_size=limit)
        assert _bounded_wide_grid(replace(staged, path=tuple(modified)))
        modified[index] = replace(modified[index], intermediate_size=limit + 1)
        assert not _bounded_wide_grid(replace(staged, path=tuple(modified)))
    assert _stage_link_budget_ms(fallback, staged, 8) == 128.0
    assert _stage_link_budget_ms(
        fallback, staged, 8, element_bytes=16
    ) == pytest.approx(
        (128 * fallback.per_slice_cost - sum(p.estimated_cost for p in staged.path))
        / (192 * 2_000_000_000)
    )
    assert _stage_link_budget_ms(replace(fallback, n_slices=8), staged, 8) == 1.0
    assert _stage_link_budget_ms(replace(fallback, per_slice_cost=1), staged, 8) == 1.0
    assert _stage_link_budget_ms(
        replace(fallback, n_slices=128), staged, 8
    ) == pytest.approx(
        (16 * fallback.per_slice_cost - sum(p.estimated_cost for p in staged.path))
        / (96 * 2_000_000_000)
    )
    assert len(staged.groups) == 4 and len(staged.reductions) == 3
    assert sum(p.estimated_cost for p in staged.path) < 120_000_000_000
    assert max(p.intermediate_size for p in staged.path) <= 1 << 24
    for assignment, path in (
        (dict.fromkeys(fallback.sliced_labels, 0), fallback.contraction_path),
        (dict(staged.assignment(7)), staged.path),
    ):
        local = replace(plan, nodes=_slice_nodes(plan.nodes, assignment), path=())
        sch = _slice_schedule(local, path, 1, "quality_multistart")
        assert sch.layout.tape_bytes <= _SINGLE_REAL_TAPE_LIMIT
        assert sch.layout.elements <= 65536
        assert max(len(v.shape) for v in (sch.compact or sch).dag.values) <= 25
    four = staged_training_cuts(plan, fallback, 4)
    assert four is not None
    assert len(four.groups) == 4 and len(four.reductions) == 3
    assert all(len(group) == 2 for group in four.groups)
    assert len({four.assignment(r) for r in range(4)}) == 4
    assert sum(p.estimated_cost for p in four.path) < 240_000_000_000
    assert max(p.intermediate_size for p in four.path) == 1 << 25
    local = replace(
        plan, nodes=_slice_nodes(plan.nodes, dict(four.assignment(3))), path=()
    )
    sch = _slice_schedule(local, four.path, 1, "quality_multistart")
    assert 12 * 1024**3 < sch.layout.tape_bytes <= 16 * 1024**3
    assert sch.compact is not None
    assert max(len(v.shape) for v in sch.compact.dag.values) <= 25
    paired = staged_training_cuts(plan, fallback, 2)
    assert paired is not None and paired.local_rows == 2
    assert paired.groups == four.groups and paired.path == four.path
    assert paired.reductions == four.reductions
    assert paired.assignments(0) == (four.assignment(0), four.assignment(1))
    assert paired.assignments(1) == (four.assignment(2), four.assignment(3))
    assert (
        staged_training_cuts(
            plan, replace(fallback, canonicalize_unit_extent_labels=True), 8
        )
        is None
    )
    assert (
        staged_training_cuts(plan, replace(fallback, slice_shape=(4,) * 5), 8) is None
    )
    monkeypatch.setattr(cuts, "_SINGLE_REAL_TAPE_LIMIT", 1)
    assert cuts._grid_cuts(plan, labels) is None


@pytest.mark.parametrize("include_omitted", [False, True])
def test_only_gathered_omissions_can_reuse_the_finite_check(
    monkeypatch: pytest.MonkeyPatch, include_omitted: bool
) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(6), ((), (), tuple(range(36))), 4)
    assert cone is not None and cone.omitted
    cone.bind_expectation()
    live = tuple(op.params["theta"] for op in cone.program.instructions if op.params)
    params = (*cone.omitted, *reversed(live)) if include_omitted else live
    batch = cone.angle_batch(params)
    assert batch is not None
    values = torch.stack(params).detach() + 0.25
    expected = batch.angles(cone, values)
    assert expected is not None
    with torch.no_grad():
        cone.omitted[0].fill_(float("nan"))
    # Initial binding must still validate the original leaves. On later steps
    # only a checked gather can supersede those stale leaves.
    with pytest.raises(ValueError, match="nonfinite rotation"):
        batch.angles(cone)
    if not include_omitted:
        with pytest.raises(ValueError, match="nonfinite rotation"):
            batch.gathered_angles(cone, values)
    else:
        actual = batch.gathered_angles(cone, values)
        assert actual.is_leaf and actual.requires_grad
        torch.testing.assert_close(actual, expected)


def test_eight_rank_sweep_closes_last_heavy_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        _slice_schedule,
    )
    from flagquantum.runtime.executors.tensor_network.staged_cuts import (
        staged_training_cuts,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.simulation.tensor_network.contraction import _slice_nodes

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit = _dense_grid(26, mixed=True)
    axes = ((), (), tuple(range(676)))
    cone = training_cone(circuit, axes, 8)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=8)
    slicing = automatic_training_cuts(plan, labels, materialize=True)
    cuts = staged_training_cuts(plan, slicing, 8)
    assert cuts is not None and len(cuts.groups) == 5
    assert len(cuts.reductions) == 4 and cuts.local_rows == 1
    assert all(len(group) == 3 for group in cuts.groups)
    assert len({cuts.assignment(rank) for rank in range(8)}) == 8
    assert max(step.intermediate_size for step in cuts.path) <= 1 << 26
    assert sum(step.estimated_cost for step in cuts.path) < 640_000_000_000
    local = replace(
        plan, nodes=_slice_nodes(plan.nodes, dict(cuts.assignment(7))), path=()
    )
    schedule = _slice_schedule(local, cuts.path, 1, "quality_multistart")
    assert schedule.compact is not None
    assert max(len(v.shape) for v in schedule.compact.dag.values) == 26
    assert schedule.layout.tape_bytes <= 38 * 1024**3
    assert staged_training_cuts(plan, slicing, 4) is None
    assert (
        staged_training_cuts(
            plan, replace(slicing, canonicalize_unit_extent_labels=True), 8
        )
        is None
    )
    smaller = training_cone(circuit, axes, 4)
    assert smaller is not None and smaller._grid() is None


def test_product_first_projection_on_random_chords() -> None:
    import random

    from flagquantum.simulation.tensor_network.models import (
        TensorNetworkExpectationPlan,
        TensorNetworkNode,
    )

    size = 96
    labels: list[list[int]] = [[] for _ in range(size)]
    ring = list(range(size))
    chords = ring.copy()
    random.Random(0).shuffle(chords)
    edges = list(zip(ring, ring[1:] + ring[:1], strict=True))
    edges.extend(zip(chords[::2], chords[1::2], strict=True))
    for k, (u, v) in enumerate(edges):
        labels[u].append(k)
        labels[v].append(k)
    # Every leaf supplies an independent scalar multiplier. The closed
    # graph sums 2**144 equal entries, so the value and all derivatives
    # have an analytic reference even with parallel bonds.
    values = [
        torch.full((2, 2, 2), 0.5, dtype=torch.float64, requires_grad=True)
        for _ in ring
    ]
    nodes = tuple(
        TensorNetworkNode(x, tuple(labels[i]), str(i)) for i, x in enumerate(values)
    )
    plan = TensorNetworkExpectationPlan(size, 1, nodes, (), (), ())
    chosen = automatic_training_cuts(plan, (0, 1))
    assert chosen.n_slices == 4
    assert chosen.peak_size <= 4096 and chosen.per_slice_cost < 300000
    out = execute_sliced_tn_explicit_reverse(plan, chosen, values)
    assert out.value.item() == 2**48
    for g in out.parameter_gradients:
        assert g is not None
        torch.testing.assert_close(g, torch.full_like(g, 2**46), atol=0, rtol=0)


@pytest.mark.parametrize("rank_bits,expected", [(2, (2, 3, 1, 4)), (3, (2, 1, 3, 4))])
def test_group_local_cuts_preserves_expensive_branches(
    rank_bits: int, expected: tuple[int, ...]
) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cuts import (
        _group_local_cuts,
    )
    from flagquantum.simulation.tensor_network.models import (
        PairContractionStep,
        TensorNetworkNode,
    )

    # Each leaf has a cut and an uncut bond. Either member of a pair
    # invalidates its entire branch. Keep the expensive pair fixed.
    nodes = tuple(
        TensorNetworkNode(torch.ones(2, 2), (k, 10 + k), str(k)) for k in range(1, 5)
    )
    path = (
        PairContractionStep(0, "1", "4", (11,), (14,), (11, 14), (2, 2), 1000, 4),
        PairContractionStep(1, "2", "3", (12,), (13,), (12, 13), (2, 2), 10, 4),
        PairContractionStep(2, "(1,4)", "(2,3)", (11, 14), (12, 13), (), (), 100, 1),
    )
    ordered, cost, shared = _group_local_cuts(nodes, path, (1, 2, 3, 4), rank_bits)
    assert ordered == expected and shared
    assert cost == 1032 + (42 + 108) * (1 << (4 - rank_bits))

    # If the common branch is too small to capture, charge it for every row.
    expensive_root = (*path[:2], replace(path[2], estimated_cost=20000))
    _, cost, shared = _group_local_cuts(nodes, expensive_root, (1, 2, 3, 4), rank_bits)
    assert not shared
    assert cost == (1032 + 42 + 20008) * (1 << (4 - rank_bits))


def test_annealed_orders_share_only_the_starting_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import (
        training_rotations as rotations,
    )
    from flagquantum.simulation.tensor_network.contraction import (
        _pair_steps_from_dynamic_path,
    )
    from flagquantum.simulation.tensor_network.models import (
        DEFAULT_WRITE_WEIGHT,
        TensorNetworkNode,
    )
    from flagquantum.simulation.tensor_network.path_search import _path_score

    # Rank-eight inputs allow annealing moves even on this small ring.
    nodes = tuple(
        TensorNetworkNode(
            torch.empty((2,) * 8), tuple((4 * i + j) % 24 for j in range(8)), str(i)
        )
        for i in range(6)
    )
    specs = tuple((node.name, node.labels, tuple(node.tensor.shape)) for node in nodes)
    path = _pair_steps_from_dynamic_path(nodes, (), [(0, 1)] * 5)
    prepare = Mock(wraps=rotations._rotation_tree)
    monkeypatch.setattr(rotations, "_rotation_tree", prepare)
    orders = list(rotations._annealed_orders(path, specs, ()))
    prepare.assert_called_once()
    assert len(orders) == 4
    # Exact scores must follow the rotated links, including trees where
    # parents no longer have larger slots than all their descendants.
    scores = []

    def reject(peak: int, cost: int, writes: int) -> bool:
        scores.append((peak, cost, writes))
        return False

    emit = Mock(wraps=rotations._emit_path)
    monkeypatch.setattr(rotations, "_emit_path", emit)
    assert not list(rotations._annealed_orders(path, specs, (), accept=reject))
    emit.assert_not_called()
    assert scores == [_path_score(order) for order in orders]
    # A binary output bond cannot be cancelled by the XOR shortcut.
    explicit = list(rotations._annealed_orders(path, specs, (0,), accept=reject))
    assert len(explicit) == emit.call_count == 4
    assert len(scores) == 4
    for seed, order in enumerate(orders):
        assert order == next(
            rotations._annealed_orders(path, specs, (), ((seed, DEFAULT_WRITE_WEIGHT),))
        )


def test_grid_projection_rejects_marginal_work_or_larger_tape() -> None:
    from flagquantum.runtime.executors.tensor_network.training_cuts import (
        _prefer_grid_projection,
    )

    current = (64, 1000, 256)
    assert _prefer_grid_projection(current, (64, 950, 256))
    assert not _prefer_grid_projection(current, (32, 999, 200))
    assert not _prefer_grid_projection(current, (128, 800, 200))
    assert not _prefer_grid_projection(current, (32, 800, 257))


def _sparse_grid(side: int, depth: int, seed: int, drop: float) -> fq.Circuit:
    import random

    rng = random.Random(seed)
    circuit = fq.Circuit(side**2, device="cpu", dtype=torch.complex128)
    for layer in range(depth):
        for i in range(side**2):
            angle = torch.tensor(
                rng.uniform(-0.24, 0.24), dtype=torch.float64, requires_grad=True
            )
            rng.choice((circuit.rx, circuit.ry, circuit.rz))(i, theta=angle)
        for line in range(side):
            for j in range((layer // 2) % 2, side - 1, 2):
                if layer not in (0, depth - 1) and rng.random() < drop:
                    continue
                start = j * side + line if layer % 2 else line * side + j
                circuit.cx(start, start + (side if layer % 2 else 1))
    return circuit


@pytest.mark.parametrize(
    "side, depth, seed, drop, world, peak_bits, products, writes",
    [
        (8, 12, 103, 0.3, 16, 23, 4_600_000_000, 125_000_000),
        (8, 12, 23, 0.3, 16, 23, 5_900_000_000, 79_000_000),
        (10, 10, 7, 0.2, 16, 24, 13_000_000_000, 115_000_000),
        (10, 10, 33, 0.25, 16, 23, 8_150_000_000, 55_000_000),
        (13, 6, 29, 0.0, 4, 18, 86_000_000, 2_900_000),
        (13, 6, 29, 0.0, 8, 18, 70_000_000, 2_500_000),
        (13, 6, 29, 0.0, 16, 17, 59_000_000, 2_200_000),
        (12, 7, 81, 0.1, 16, 19, 323_000_000, 4_000_000),
        (12, 7, 33, 0.1, 16, 21, 2_030_000_000, 14_000_000),
        (12, 7, 81, 0.1, 8, 19, 560_000_000, 5_000_000),
        (12, 7, 33, 0.1, 8, 21, 3_000_000_000, 19_000_000),
    ],
)
def test_single_assignment_grid_projection(
    side: int,
    depth: int,
    seed: int,
    drop: float,
    world: int,
    peak_bits: int,
    products: int,
    writes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit = _sparse_grid(side, depth, seed, drop)
    cone = training_cone(circuit, ((), (), tuple(range(side**2))), world)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=world)
    result = automatic_training_cuts(plan, labels, materialize=True)
    assert result.n_slices == world
    assert result.peak_size <= 1 << peak_bits
    assert result.per_slice_cost <= products
    assert sum(s.intermediate_size for s in result.contraction_path) <= writes
    assert result.total_estimated_cost == world * sum(
        s.estimated_cost for s in result.contraction_path
    )
    dag = _sliced_tn_dag(plan, result, tuple((k, 1) for k in result.sliced_labels))
    dag.validate()


def test_fourth_grid_cut_preserves_shared_subtrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.runtime.executors.tensor_network.training_cuts import (
        _dependent_pairs,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(
        _sparse_grid(10, 9, 398, 0.25), ((), (), tuple(range(100))), 16
    )
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=16)
    result = automatic_training_cuts(plan, labels, materialize=True)
    cuts, path = result.sliced_labels, result.contraction_path
    assert len(set(cuts)) == 4 and result.n_slices == 16
    assert _dependent_pairs(plan.nodes, cuts, path) <= 70
    assert result.peak_size <= 1 << 19
    assert result.per_slice_cost <= 390_000_000
    assert sum(s.intermediate_size for s in path) <= 6_700_000
    _sliced_tn_dag(plan, result, tuple((k, 1) for k in cuts)).validate()


def test_four_local_rows_keep_a_shared_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.runtime.executors.tensor_network.training_cuts import (
        _grid_cuts,
        _group_local_cuts,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_sparse_grid(8, 12, 21, 0.3), ((), (), tuple(range(64))), 4)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=4)
    result = _grid_cuts(plan, labels)
    assert result is not None and result.n_slices == 16
    _, _, shared = _group_local_cuts(
        plan.nodes, result.contraction_path, result.sliced_labels, 2
    )
    assert shared
    assert result.per_slice_cost < 8_300_000_000


@pytest.mark.parametrize(
    "depth, seed, drop, world, slices, max_cost, tape_gib",
    [
        (10, 29, 0.0, 16, 32, 104_000_000_000, 5),
        (12, 103, 0.3, 16, 16, 5_000_000_000, 3),
        (12, 59, 0.3, 16, 16, 7_200_000_000, 1),
        (12, 29, 0.3, 16, 32, 3_500_000_000, 2),
        (11, 41, 0.2, 4, 32, 42_000_000_000, 2),
        (12, 21, 0.3, 8, 16, 4_600_000_000, 1),
        (12, 23, 0.3, 8, 16, 5_900_000_000, 2),
        (12, 103, 0.3, 4, 16, 4_600_000_000, 2),
        (12, 103, 0.3, 8, 16, 4_600_000_000, 2),
        (12, 59, 0.3, 8, 8, 24_000_000_000, 2),
        (12, 59, 0.3, 4, 16, 22_000_000_000, 2),
        (12, 29, 0.3, 4, 32, 8_000_000_000, 2),
        (12, 47, 0.3, 4, 32, 7_000_000_000, 5),
        (11, 59, 0.2, 4, 32, 8_000_000_000, 3),
        (11, 77, 0.2, 4, 64, 4_000_000_000, 2),
        (12, 90, 0.3, 4, 64, 9_000_000_000, 4),
        (12, 90, 0.3, 8, 64, 9_000_000_000, 4),
        (12, 74, 0.3, 4, 128, 16_000_000_000, 5),
        (12, 19, 0.3, 8, 512, 19_000_000_000, 5),
        (11, 60, 0.2, 4, 256, 30_000_000_000, 4),
        (11, 19, 0.2, 8, 1024, 120_000_000_000, 3),
        (11, 74, 0.2, 4, 1024, 94_000_000_000, 5),
    ],
)
def test_sparse_grid_cuts_bound_work_and_tape(
    monkeypatch: pytest.MonkeyPatch,
    depth: int,
    seed: int,
    drop: float,
    world: int,
    slices: int,
    max_cost: int,
    tape_gib: int,
) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.runtime.executors.tensor_network.training_cuts import _grid_cuts

    # The optimized training cone is unavailable in deterministic mode.
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit = _sparse_grid(8, depth, seed, drop)
    cone = training_cone(circuit, ((), (), tuple(range(64))), world)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=world)
    result = _grid_cuts(plan, labels)
    assert result is not None and result.n_slices == slices
    assert result.peak_size <= 1 << 25 and result.per_slice_cost < max_cost
    inputs = sum(n.tensor.numel() for n in plan.nodes)
    writes = sum(step.intermediate_size for step in result.contraction_path)
    assert (inputs + writes) * result.element_size_bytes <= tape_gib * 1024**3
    rows = slices // world
    assert rows <= 256 and (rows <= 16 or rows % 16 == 0)
    assert min(rows, 16) * inputs <= 262144


@pytest.mark.parametrize("inputs, max_bits", [(16384, 6), (16385, 5)])
def test_grid_search_never_executes_oversized_seed(
    inputs: int, max_bits: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cut_search as cuts
    from flagquantum.simulation.tensor_network.models import PairContractionStep

    step = PairContractionStep(0, "a", "b", (), (), (), (), 1, 1)
    oversized = replace(step, intermediate_size=1 << 26)
    # Only the temporary search tree fits. Reprojection onto the allowed
    # number of rows must pass the peak check again before it can run.
    project = Mock(
        side_effect=[
            *(((), (oversized,)) for _ in range(5, max_bits + 1)),
            (tuple(range(max_bits + 1)), (step,)),
            (tuple(range(max_bits)), (oversized,)),
        ]
    )
    monkeypatch.setattr(cuts, "_project_cuts", project)
    monkeypatch.setattr(cuts, "_annealed_orders", Mock(return_value=()))
    monkeypatch.setattr(cuts, "_restore_bonds", Mock(return_value=(step,)))
    assert cuts._recover_grid_cuts(
        [((step,), 8)], (), (), frozenset(range(7)), 1 << 25, inputs, 16, 2
    ) == ((), ())
    assert [c.args[4] for c in project.call_args_list] == [
        *range(5, max_bits + 2),
        max_bits,
    ]


def test_streamed_grid_requires_space_for_a_complete_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cut_search as cuts
    from flagquantum.simulation.tensor_network.models import PairContractionStep

    step = PairContractionStep(0, "a", "b", (), (), (), (), 1, 1)
    project = Mock(return_value=(tuple(range(7)), (step,)))
    monkeypatch.setattr(cuts, "_project_cuts", project)
    assert cuts._recover_grid_cuts(
        [((step,), 8)],
        (),
        (),
        frozenset(range(10)),
        1 << 25,
        16385,
        16,
        2,
        mode="streamed",
    ) == ((), ())
    project.assert_not_called()


@pytest.mark.parametrize("writes", [1125, 1126])
def test_streamed_grid_bounds_writes_after_search(
    monkeypatch: pytest.MonkeyPatch, writes: int
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cut_search as cuts
    from flagquantum.simulation.tensor_network.models import PairContractionStep

    step = PairContractionStep(0, "a", "b", (), (), (), (), 100000, 1000)
    labels = tuple(range(7))
    temporary = replace(step, estimated_cost=50000, intermediate_size=1800)
    final = replace(step, estimated_cost=20000, intermediate_size=writes)
    monkeypatch.setattr(cuts, "_project_cuts", Mock(return_value=(labels, (step,))))
    search = Mock(side_effect=(((temporary,),), ((final,),)))
    monkeypatch.setattr(cuts, "_annealed_orders", search)
    monkeypatch.setattr(cuts, "_restore_bonds", Mock(return_value=()))
    result = cuts._recover_grid_cuts(
        [((step,), 8)],
        (),
        (),
        frozenset(labels),
        1 << 25,
        1024,
        16,
        2,
        mode="streamed",
    )
    assert search.call_args.args[0] == (temporary,)
    assert result == (labels, (final if writes == 1125 else step,))


def test_failed_bond_restoration_reuses_the_first_streamed_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_cut_search as cuts
    from flagquantum.simulation.tensor_network.models import PairContractionStep

    step = PairContractionStep(0, "a", "b", (), (), (), (), 1, 1)
    labels = tuple(range(7))
    oversized = replace(step, intermediate_size=1 << 26)
    project = Mock(
        side_effect=[
            ((), (oversized,)),
            ((), (oversized,)),
            (labels, (step,)),
            (labels[:-1], (oversized,)),
        ]
    )
    monkeypatch.setattr(cuts, "_project_cuts", project)
    monkeypatch.setattr(cuts, "_annealed_orders", Mock(return_value=()))
    monkeypatch.setattr(cuts, "_restore_bonds", Mock(return_value=(step,)))
    assert cuts._recover_grid_cuts(
        [((step,), 8)], (), (), frozenset(labels), 1 << 25, 8192, 16, 2, mode="adaptive"
    ) == (labels, (step,))
    assert [c.args[4] for c in project.call_args_list] == [5, 6, 7, 6]


def test_compact_grid_row_keeps_original_peak_volume_and_work_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import (
        training_rotations as rotations,
    )
    from flagquantum.simulation.tensor_network.models import PairContractionStep

    step = PairContractionStep(0, "a", "b", (), (), (), (), 1000, 32)
    path = (step, step)
    # A large write penalty alone could trade too much work for fewer
    # writes. A cheaper tree must also respect the largest intermediate.
    more_work = (replace(step, estimated_cost=2600, intermediate_size=2),)
    more_space = (replace(step, estimated_cost=1, intermediate_size=33),)
    more_writes = (replace(step, estimated_cost=1, intermediate_size=22),) * 3
    search = Mock(return_value=[more_work, more_space, more_writes])
    monkeypatch.setattr(rotations, "_annealed_orders", search)
    assert rotations._compact_grid_row(path, (), (), (2, 3)) == path
    assert search.call_args.kwargs["cut"] == frozenset((2, 3))


def test_single_grid_row_rejects_higher_peak_work_or_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_rotations as cuts
    from flagquantum.simulation.tensor_network.models import PairContractionStep

    step = PairContractionStep(0, "a", "b", (), (), (), (), 1000, 32)
    original = (0, 1, 2, 3), (step, step)
    labels = (0, 1, 2)
    candidate = (replace(step, intermediate_size=22, estimated_cost=700),) * 3
    monkeypatch.setattr(cuts, "_restore_bonds", Mock(return_value=original[1]))
    monkeypatch.setattr(cuts, "_project_cuts", Mock(return_value=(labels, candidate)))
    search = Mock(
        return_value=[
            (replace(step, intermediate_size=33, estimated_cost=1),),
            (replace(step, intermediate_size=1, estimated_cost=3200),),
            (replace(step, intermediate_size=22, estimated_cost=1),) * 3,
        ]
    )
    monkeypatch.setattr(cuts, "_annealed_orders", search)
    assert cuts._single_grid_row(original, (), (), 32) == original
    search.assert_called_once()
    assert cuts._single_grid_row(original, (), (), 1 << 27) == original
    search.assert_called_once()


@pytest.mark.parametrize(
    "side,depth,slices,max_work,max_mib",
    [
        (6, 10, 8, 2_600_000_000, 390),
        (10, 8, 32, 13_300_000_000, 1700),
        (12, 7, 32, 26_500_000_000, 1160),
    ],
)
def test_retuned_grid_preserves_partition_and_bounds_replay_storage(
    monkeypatch: pytest.MonkeyPatch,
    side: int,
    depth: int,
    slices: int,
    max_work: int,
    max_mib: int,
) -> None:
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.runtime.executors.tensor_network.training_cuts import _grid_cuts

    # The optimized training cone is unavailable in deterministic mode.
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    axes = ((), (), tuple(range(side**2)))
    cone = training_cone(_dense_grid(side, depth, mixed=True), axes, 4)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=4)
    result = _grid_cuts(plan, labels)
    assert result is not None and result.n_slices == slices
    assert result.per_slice_cost <= max_work and result.peak_size <= 1 << 23
    assert (
        sum(s.estimated_cost for s in result.contraction_path) == result.per_slice_cost
    )
    writes = sum(s.intermediate_size for s in result.contraction_path)
    assert writes * result.element_size_bytes <= max_mib * 1024**2


def test_retuning_rejects_oversized_or_compute_heavy_rotations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_rotations
    from flagquantum.simulation.tensor_network.models import PairContractionStep

    step = PairContractionStep(0, "a", "b", (), (), (), (), 1000, 32)
    path = (step, step)
    trials = [
        (replace(step, intermediate_size=33),),
        (replace(step, intermediate_size=1, estimated_cost=2251),),
        (replace(step, estimated_cost=1),) * 2,
    ]
    monkeypatch.setattr(
        training_rotations, "_annealed_orders", Mock(return_value=trials)
    )
    assert training_rotations._retune_grid_row(path, (), (), (1, 2, 3)) == path


def test_single_grid_stops_after_recovering_products(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_rotations as tr
    from flagquantum.simulation.tensor_network.models import PairContractionStep

    step = PairContractionStep(0, "a", "b", (), (), (), (), 1000, 32)
    path = (step, step)
    heavy = (replace(step, estimated_cost=1200, intermediate_size=16),) * 2
    balanced = (replace(step, intermediate_size=24),) * 2
    candidates = iter((path, heavy, path))
    search = Mock(side_effect=[candidates, iter((balanced,))])
    monkeypatch.setattr(tr, "_annealed_orders", search)
    monkeypatch.setattr(tr, "_rotate_binary_path", Mock(return_value=heavy))

    assert tr._retune_grid_row(path, (), (), (1, 2, 3, 4)) == balanced
    assert list(candidates) == [path]
    assert search.call_count == 2


def test_gate_capture_reserves_contraction_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import grid_replay as gr
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _PACKED_TAPE_LIMIT,
    )

    replay = Mock(stages=None)
    replay.packing.indices = (Mock(),)
    cache = gr._GridCache(
        replay.grid,
        replay.schedule,
        (),
        12,
        replay.packing,
        Mock(),
        frozenset(),
        (0, 4),
    )
    angles = Mock(is_cuda=True, dtype=torch.float64)
    free = Mock()
    capture = Mock(return_value=None)
    monkeypatch.setattr(gr, "cuda_current_stream_handle", lambda _: 12)
    monkeypatch.setattr(gr, "cuda_free_bytes", free)
    monkeypatch.setattr(gr, "cuda_graph_device", lambda *_: nullcontext())
    monkeypatch.setattr(gr._GateGraphs, "capture", capture)
    monkeypatch.setattr(gr, "_last_grid_cache", ContextVar("test_cache", default=cache))
    limit = _PACKED_TAPE_LIMIT
    run = gr._GridReplay._gate_graphs
    assert run(replay, angles, limit + 1) is None
    free.assert_not_called()
    free.return_value = 64 * limit + 256 * 1024**2 - 1
    assert run(replay, angles, limit) is None
    capture.assert_not_called()
    free.return_value += 1
    assert run(replay, angles, limit) is None
    capture.assert_called_once_with(replay.packing, replay.grid, replay.cone, angles)


def test_single_grid_replay_batches_across_unit_axes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _compile_validated_forward,
        _compile_validated_reverse,
    )
    from flagquantum.runtime.executors.tensor_network.slice_replay import _Snapshot
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        _slice_schedule,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
    from flagquantum.simulation.tensor_network.contraction import _slice_nodes

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    cone = training_cone(_dense_grid(16, 6, mixed=True), ((), (), tuple(range(256))), 8)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = training._default_sliced_labels(plan, slice_count=2, world_size=8)
    cuts = automatic_training_cuts(plan, labels, materialize=True)
    nodes = _slice_nodes(plan.nodes, dict.fromkeys(cuts.sliced_labels, 0))
    local = replace(plan, nodes=nodes, path=())
    args = (local, cuts.contraction_path, 1, "quality_multistart")
    original = _slice_schedule(*args)
    replay = _slice_schedule(*args, single_grid=True)
    compact = replay.compact
    assert compact is not None and compact.outputs == ()
    assert original.outputs == replay.outputs == (0,)
    assert compact.layout.keys == replay.layout.keys
    assert _slice_schedule(*args, single_grid=True) is replay
    assert _slice_schedule(*args) is not replay
    packed = torch.cat([x.tensor.detach().flatten() for x in nodes])
    results = []
    launches = []
    for sch in (original, compact):
        dag, reverse = sch.dag, sch.reverse
        fwd = _compile_validated_forward(dag)
        rev = _compile_validated_reverse(dag, reverse, 1)
        launches.append(fwd.kernel_launch_count + rev.kernel_launch_count)
        snapshot = _Snapshot(
            sch.layout.keys, sch.layout.shapes, torch.Size(dag.values[-1].shape), rev
        )
        results.append(snapshot.execute(dag, reverse, packed))
    assert launches[1] < launches[0]
    torch.testing.assert_close(results[0], results[1], atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("reject", ["none", "peak", "work", "writes", "small", "early"])
def test_large_three_cut_retry_requires_cheaper_tape(
    monkeypatch: pytest.MonkeyPatch, reject: str
) -> None:
    from flagquantum.runtime.executors.tensor_network import training_rotations as tr
    from flagquantum.simulation.tensor_network.models import PairContractionStep

    size = 1 << 24
    step = PairContractionStep(0, "a", "b", (), (), (), (), 1000, size)
    path = (step,) * (3 if reject == "small" else 4)
    candidate = (replace(step, intermediate_size=7 * size // 8),) * 4
    refined = (replace(step, intermediate_size=3 * size // 4),) * 4
    if reject == "peak":
        refined = (replace(step, intermediate_size=size + 1),) + (
            replace(step, intermediate_size=size // 2),
        ) * 3
    elif reject == "work":
        refined = (replace(refined[0], estimated_cost=1001), *refined[1:])
    elif reject == "writes":
        refined = (replace(refined[0], intermediate_size=size), *refined[1:])
    search = Mock(side_effect=[(candidate,) if reject == "early" else (), (candidate,)])
    rotate = Mock(return_value=refined)
    monkeypatch.setattr(tr, "_annealed_orders", search)
    monkeypatch.setattr(tr, "_rotate_binary_path", rotate)
    result = tr._retune_grid_row(path, (), (), (1, 2, 3))
    if reject in ("small", "early"):
        search.assert_called_once()
        rotate.assert_not_called()
        assert result == (candidate if reject == "early" else path)
    else:
        assert search.call_count == 2
        rotate.assert_called_once()
        assert result == (refined if reject == "none" else path)
