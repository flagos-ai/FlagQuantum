"""The packed graph payload must reproduce the explicit reverse on fresh gates."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network.compiled_execution import (
    execute_compiled_tn_forward_with_tape,
)
from flagquantum.runtime.executors.tensor_network.reverse_dag import (
    execute_explicit_tn_reverse_dag,
    plan_explicit_tn_reverse_dag,
)
from flagquantum.runtime.executors.tensor_network.slice_replay import (
    _replay_slice,
    _Snapshot,
)
from flagquantum.runtime.executors.tensor_network.sliced_reverse import _sliced_tn_dag
from flagquantum.simulation.tensor_network.contraction import _slice_nodes
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_slice_snapshot_matches_eager_on_fresh_inputs(dtype: torch.dtype) -> None:
    circuit = fq.Circuit(5, device="cpu", dtype=dtype)
    for _ in range(3):
        for i in range(5):
            circuit.rx(i, theta=0.31 + i * 0.1)
            circuit.cx(i, (i + 1) % 5)
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = plan.slicing_plan(sliced_labels=(6, 7))
    dag = _sliced_tn_dag(plan, slicing, None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    snapshot = None
    for i in range(4):
        nodes = _slice_nodes(plan.nodes, {6: i // 2, 7: i % 2})
        inputs = {f"input:{j}": n.tensor.detach() for j, n in enumerate(nodes)}
        assert _replay_slice(dag, reverse, inputs) is None
        tape = execute_compiled_tn_forward_with_tape(dag, inputs)
        expected = execute_explicit_tn_reverse_dag(dag, reverse, tape)
        if snapshot is None:
            snapshot = _Snapshot(
                tuple(inputs),
                tuple(t.shape for t in inputs.values()),
                tape[dag.output_value_id].shape,
            )
        packed = torch.cat([v.reshape(-1) for v in inputs.values()])
        result = snapshot.execute(dag, reverse, packed)
        output, actual = snapshot.unpack(reverse, result)
        torch.testing.assert_close(output, tape[dag.output_value_id])
        torch.testing.assert_close(actual.input_cotangents, expected.input_cotangents)
        assert actual.executed_reverse_ids == expected.executed_reverse_ids
        assert actual.nonfinite_cotangent_count == 0
        assert (
            actual.accumulated_cotangent_count == expected.accumulated_cotangent_count
        )
        result[output.numel() : output.numel() + snapshot.shapes[0].numel()] = float(
            "inf"
        )
        result[-1] = float("nan")
        assert snapshot.unpack(reverse, result)[1].nonfinite_cotangent_count == 2


@pytest.mark.parametrize("gate", ["ry", "rx"])
@pytest.mark.parametrize("dtype", [torch.complex128, torch.complex64])
def test_staged_replay_preserves_leaf_gradients(gate: str, dtype: torch.dtype) -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        compile_tn_reverse_schedule,
    )
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _replay_payload,
    )

    circuit = fq.Circuit(6, device="cpu", dtype=dtype)
    for layer in range(4):
        for wire in range(6):
            getattr(circuit, gate)(wire, theta=0.07 * (wire + layer + 1))
            circuit.cx(wire, (wire + 1) % 6)
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = plan.slicing_plan(sliced_labels=(7, 8))
    dag = _sliced_tn_dag(plan, slicing, None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    schedule = compile_tn_reverse_schedule(dag, reverse)
    assert schedule.kernel_launch_count < 2 * len(reverse.records)
    for i in range(4):
        nodes = _slice_nodes(plan.nodes, {7: i // 2, 8: i % 2})
        inputs = {f"input:{j}": n.tensor.detach() for j, n in enumerate(nodes)}
        tape = execute_compiled_tn_forward_with_tape(dag, inputs)
        expected = execute_explicit_tn_reverse_dag(dag, reverse, tape)
        snapshot = _Snapshot(
            tuple(inputs),
            tuple(t.shape for t in inputs.values()),
            tape[dag.output_value_id].shape,
            schedule,
        )
        packed = torch.cat([v.reshape(-1) for v in inputs.values()])
        payload = _replay_payload(packed, dag)
        assert payload.is_complex() == (gate == "rx" or dtype == torch.complex64)
        result = snapshot.execute(dag, reverse, payload).to(dtype)
        output, actual = snapshot.unpack(reverse, result)
        torch.testing.assert_close(output, tape[dag.output_value_id])
        torch.testing.assert_close(actual.input_cotangents, expected.input_cotangents)
        assert sorted(actual.executed_reverse_ids) == sorted(
            expected.executed_reverse_ids
        )
        assert actual.nonfinite_cotangent_count == 0
        if not payload.is_complex():
            assert payload.dtype == torch.float64 and payload.is_contiguous()
            for value in (complex(0.0, 1e-100), float("inf"), float("nan")):
                packed[-1] = packed.new_tensor(value)
                assert _replay_payload(packed, dag) is packed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.gpu
@pytest.mark.distributed_accel
def test_replay_replaces_real_capture_on_complex_inputs() -> None:
    from contextvars import copy_context

    from flagquantum.runtime.executors.tensor_network.slice_replay import _last

    circuit = fq.Circuit(5, device="cuda", dtype=torch.complex128)
    for _ in range(4):
        for i in range(5):
            circuit.ry(i, theta=0.23 + i * 0.1)
            circuit.cx(i, (i + 1) % 5)
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = plan.slicing_plan(sliced_labels=(6, 7))
    dag = _sliced_tn_dag(plan, slicing, None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    nodes = _slice_nodes(plan.nodes, {6: 0, 7: 0})
    inputs = {f"input:{j}": n.tensor.detach() for j, n in enumerate(nodes)}
    context = copy_context()
    context.run(_last.set, None)
    original = inputs["input:0"]
    for phase, expect_real in ((1, True), (1j, False), (1, False)):
        inputs["input:0"] = original * phase
        tape = execute_compiled_tn_forward_with_tape(dag, inputs)
        expected = execute_explicit_tn_reverse_dag(dag, reverse, tape)
        replay = context.run(_replay_slice, dag, reverse, inputs)
        assert replay is not None
        output, actual, real = replay
        assert real is expect_real
        torch.testing.assert_close(output, tape[dag.output_value_id])
        torch.testing.assert_close(actual.input_cotangents, expected.input_cotangents)


@pytest.mark.parametrize("gate", ["rx", "ry"])
@pytest.mark.parametrize("count", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("share", [False, True])
@pytest.mark.parametrize("paired", [False, True])
def test_shared_slice_blocks_match_independent_pullbacks(
    gate: str, count: int, share: bool, paired: bool
) -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _execute_validated_forward,
        compile_tn_reverse_schedule,
    )
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _pack_expectation_slices,
        _pack_local_slices,
        _packed_pullback,
        _replay_payload,
        _shared_output_bytes,
    )
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        execute_sliced_tn_explicit_reverse,
    )

    circuit = fq.Circuit(6, device="cpu", dtype=torch.complex128)
    shared = torch.tensor(0.29, dtype=torch.float64, requires_grad=True)
    independent = torch.tensor(-0.18, dtype=torch.float64, requires_grad=True)
    unused = torch.tensor(0.73, dtype=torch.float64, requires_grad=True)
    for _ in range(3):
        for wire in range(6):
            getattr(circuit, gate)(wire, theta=independent if wire == 0 else shared)
            circuit.cx(wire, (wire + 1) % 6)
    params = (shared, independent, unused)
    plan = build_tensor_network_expectation(circuit, z=[0])
    cuts = (7, 8, 9) if count == 8 else (7, 8)
    slicing = plan.slicing_plan(sliced_labels=cuts)
    dag = _sliced_tn_dag(plan, slicing, None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    schedule = compile_tn_reverse_schedule(dag, reverse)
    tasks = [tuple((k, (i >> j) & 1) for j, k in enumerate(cuts)) for i in range(count)]
    expected = execute_sliced_tn_explicit_reverse(
        plan, slicing, params, _task_assignments=tasks
    )
    packed = (
        _pack_expectation_slices(plan.nodes, tasks, 6 + 3 * 6 * 2)
        if paired
        else _pack_local_slices(plan.nodes, tasks)
    )
    for i, task in enumerate(tasks):
        nodes = _slice_nodes(plan.nodes, dict(task))
        torch.testing.assert_close(
            packed[i], torch.cat([n.tensor.reshape(-1) for n in nodes])
        )
    snapshot = _Snapshot(
        tuple(f"input:{i}" for i in range(len(nodes))),
        tuple(n.tensor.shape for n in nodes),
        torch.Size(dag.values[-1].shape),
        schedule,
        frozenset(
            f"input:{i}"
            for i, node in enumerate(plan.nodes)
            if share and set(cuts).isdisjoint(node.labels)
        ),
    )
    payload = _replay_payload(packed.detach(), dag)
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _compile_validated_forward,
        _OperandStacks,
    )

    outputs = {op.operation_id: op.output_value_id for op in dag.operations}
    stacks: _OperandStacks = {
        tuple(outputs[k] for k in reversed(bucket.operation_ids)): None
        for stage in _compile_validated_forward(dag).stages
        for bucket in stage
        if len(bucket.operation_ids) > 1
    }
    tape = _execute_validated_forward(
        dag,
        snapshot.inputs(payload[:2]),
        slice_axis=True,
        shared_inputs=snapshot.shared_inputs,
        stacks=stacks,
    )
    assert stacks
    for ids, operands in stacks.items():
        assert operands is not None
        operations = {op.output_value_id: op for op in dag.operations}
        for side, operand in enumerate(operands):
            # Merging the operation and slice axes must not copy shared gates.
            assert operand.is_contiguous()
            assert operand.shape[:2] == (len(ids), min(count, 2))
            torch.testing.assert_close(
                operand,
                torch.stack([tape[operations[k].input_value_ids[side]] for k in ids]),
            )
    assert any(
        value.stride(0) == 0
        for key, value in tape.items()
        if key not in snapshot.shared_inputs
    ) == (share and count > 1)
    if count > 1:
        expanded = sum(
            v.nbytes
            for v in dag.values
            if v.producer_id is not None and tape[v.value_id].stride(0) == 0
        )
        assert _shared_output_bytes(dag, snapshot.shared_inputs) == expanded
    assert payload.is_complex() == (gate == "rx")
    results = [snapshot.execute(dag, reverse, row) for row in payload.unbind()]
    if gate == "ry" and count in (1, 8):
        eager = replace(snapshot, schedule=None)
        for row, result in zip(payload, results, strict=True):
            torch.testing.assert_close(eager.execute(dag, reverse, row), result)
    grouped = [
        row
        for chunk in torch.split(payload, 2)
        for row in snapshot.execute_rows(dag, reverse, chunk).unbind()
    ]
    torch.testing.assert_close(grouped, results)
    if count == 4:
        grouped = list(snapshot.execute_rows(dag, reverse, payload).unbind())
        torch.testing.assert_close(grouped, results)
    value, gradients, nonfinite, bad_gradients, vector = _packed_pullback(
        snapshot, grouped, packed, params
    )
    torch.testing.assert_close(value, expected.value)
    torch.testing.assert_close(gradients, expected.parameter_gradients)
    assert gradients[-1] is None and nonfinite == bad_gradients == 0
    assert vector is not None and vector[-1] == 0
    torch.testing.assert_close(vector[:-1].unbind(), gradients[:-1])
    for row in results:
        row[-1] = float("nan")
        row[snapshot.output_shape.numel()] = float("inf")
    assert _packed_pullback(snapshot, results, packed, params)[2] == 2 * count


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_mixed_conjugate_runs_preserve_values_and_gradients(dtype: torch.dtype) -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _pack_local_slices,
    )
    from flagquantum.simulation.tensor_network.models import TensorNetworkNode

    source = torch.randn(8, 3, 2, dtype=dtype, requires_grad=True)
    nodes = tuple(
        TensorNetworkNode(
            tensor=(t.conj() if i in {0, 1, 3, 4, 5, 7} else t).T,
            labels=(0 if i == 4 else 1, 2),
        )
        for i, t in enumerate(source.unbind())
    )
    tasks = (((0, 0),), ((0, 1),))
    packed = _pack_local_slices(nodes, tasks)
    expected = torch.stack(
        [
            torch.cat([n.tensor.reshape(-1) for n in _slice_nodes(nodes, dict(task))])
            for task in tasks
        ]
    )
    torch.testing.assert_close(packed, expected)
    seed = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, source, seed, retain_graph=True)
    actual = torch.autograd.grad(packed, source, seed)
    torch.testing.assert_close(actual, reference)


def test_capture_width_bounds_combined_tape(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay

    mib = 1024**2
    width = slice_replay._capture_width
    rows = torch.ones(4, 7, dtype=torch.float64)
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", lambda device: 4096 * mib)
    assert width(rows, 64 * mib) == 2
    assert width(rows[:3], mib) == 1
    assert width(rows[:1], mib) == 1
    assert width(rows.to(torch.complex64), mib) == 1
    assert width(rows.to(torch.complex128), 32 * mib) == 1
    assert width(rows.to(torch.complex128), 33 * mib) == 1
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", lambda device: 0)
    assert width(rows, 33 * mib) == 0
    assert width(rows.to(torch.complex128), 17 * mib) == 1


def test_warmup_stream_is_thread_and_device_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import slice_replay

    runtime = Mock()
    runtime.stream.side_effect = lambda device: Mock(device=device)
    monkeypatch.setattr(slice_replay, "CUDAPlatformRuntime", lambda: runtime)
    cache = slice_replay._Warmup()
    first = torch.device("cuda", 0)
    other = torch.device("cuda", 1)
    stream = cache.for_device(first)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(cache.for_device, first).result() is not stream
    assert cache.for_device(first) is stream
    assert cache.for_device(other).device == other
    assert runtime.stream.call_count == 3


def test_single_replay_rejects_differentiable_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay

    circuit = fq.Circuit(3, device="cpu", dtype=torch.complex128)
    circuit.ry(0, theta=torch.tensor(0.2, requires_grad=True))
    circuit.cx(0, 1)
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = plan.slicing_plan(sliced_labels=(4,))
    dag = _sliced_tn_dag(plan, slicing, None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    inputs = {
        f"input:{i}": node.tensor
        for i, node in enumerate(_slice_nodes(plan.nodes, {4: 0}))
    }
    assert any(t.requires_grad for t in inputs.values())
    monkeypatch.setattr(slice_replay, "_can_replay", lambda dag, inputs: True)
    assert _replay_slice(dag, reverse, inputs) is None


def test_paired_packing_with_bra_and_observable_cuts() -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _pack_expectation_slices,
        _pack_local_slices,
    )
    from flagquantum.simulation.tensor_network.local import (
        ensure_local_tensor_network_plan,
    )

    circuit = fq.Circuit(4, device="cpu", dtype=torch.complex128)
    angle = torch.tensor(0.32, dtype=torch.float64, requires_grad=True)
    for wire in range(4):
        circuit.rx(wire, theta=angle)
        circuit.ry(wire, theta=angle)
    ket = ensure_local_tensor_network_plan(circuit, training=True)
    nodes = build_tensor_network_expectation(ket, y=[3]).nodes
    size = len(ket.nodes)
    bra_label = nodes[size + 4].labels[-1]
    ket_label = nodes[-1].labels[-1]
    tasks = [((bra_label, i), (ket_label, j)) for i in range(2) for j in range(2)]
    expected = _pack_local_slices(nodes, tasks)
    actual = _pack_expectation_slices(nodes, tasks, size)
    torch.testing.assert_close(actual, expected)
    seed = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, angle, seed, retain_graph=True)
    torch.testing.assert_close(torch.autograd.grad(actual, angle, seed), reference)


@pytest.mark.parametrize("width", [None, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_pack_cotangents_keeps_gate_and_slice_order(
    width: int | None, dtype: torch.dtype
) -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _pack_cotangents,
    )

    prefix = torch.Size(()) if width is None else torch.Size((width,))
    tensors = [torch.randn((*prefix, 1), dtype=dtype)]
    for rank, count in ((4, 8), (2, 5), (3, 3), (4, 2), (5, 4)):
        shape = (*prefix, *((2,) * rank))
        for i in range(count):
            x = torch.randn(shape, dtype=dtype)
            if i % 3 == 0:
                x = x.transpose(-1, -rank).conj()
            if i % 3 == 1:
                x = x[..., :1].expand(shape)
            tensors.append(x)
    expected = torch.cat([x.reshape(*prefix, -1) for x in tensors], dim=-1)
    actual = _pack_cotangents(tensors, prefix)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_slice_planning_validates_the_forward_dag_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import (
        distributed_dag,
        reverse_dag,
    )
    from flagquantum.runtime.executors.tensor_network.distributed_dag import (
        DistributedTNContractionDAG,
    )
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        _last_schedule,
        _slice_schedule,
    )

    circuit = fq.Circuit(3)
    circuit.ry(0, theta=0.31).cx(0, 1)
    plan = build_tensor_network_expectation(circuit, z=[0])

    forward_hash = Mock(wraps=distributed_dag._dag_identity)
    reverse_hash = Mock(wraps=reverse_dag._reverse_identity)
    monkeypatch.setattr(distributed_dag, "_dag_identity", forward_hash)
    monkeypatch.setattr(reverse_dag, "_reverse_identity", reverse_hash)
    validate = DistributedTNContractionDAG._validate_structure
    calls = []

    def counted(dag: DistributedTNContractionDAG) -> None:
        calls.append(dag.operations)
        validate(dag)

    monkeypatch.setattr(DistributedTNContractionDAG, "_validate_structure", counted)
    token = _last_schedule.set(None)
    try:
        schedule = _slice_schedule(plan, None, 1, "quality_multistart")
        dag, reverse = schedule.dag, schedule.reverse
        assert calls == [dag.operations]
        assert forward_hash.call_count == reverse_hash.call_count == 1
        reverse.validate(dag)
        assert forward_hash.call_count == reverse_hash.call_count == 2
        with pytest.raises(ValueError, match="already has an identity"):
            dag._finalize()
        with pytest.raises(ValueError, match="duplicate value ids"):
            replace(dag, identity="", values=dag.values * 2)._finalize()
        assert reverse == plan_explicit_tn_reverse_dag(dag)
        broken = replace(dag, identity="invalid")
        with pytest.raises(ValueError, match="identity does not match"):
            plan_explicit_tn_reverse_dag(broken)
        with pytest.raises(ValueError, match="identity does not match"):
            reverse.validate(broken)
        with pytest.raises(ValueError, match="identity does not match"):
            replace(reverse, identity="invalid").validate(dag)
    finally:
        _last_schedule.reset(token)


@pytest.mark.parametrize("finite", [True, False])
def test_pullback_diagnostics_keep_counts_separate(finite: bool) -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _pullback_diagnostics,
    )

    seed = torch.tensor(finite)
    bad = torch.tensor(float("inf"))
    nan = torch.tensor(float("nan"))
    assert _pullback_diagnostics(seed, [None, bad, torch.zeros(()), nan]) == (finite, 2)
    assert _pullback_diagnostics(seed, [bad.expand(4), None, nan]) == (finite, 2)
    assert _pullback_diagnostics(seed, [None]) == (finite, 0)
    assert _pullback_diagnostics(seed, [bad] * 1025) == (finite, 1025)


def test_replay_layout_tracks_sliced_inputs_and_precision() -> None:
    from dataclasses import replace

    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        _slice_schedule,
    )

    previous = None
    for dtype in (torch.complex64, torch.complex128):
        circuit = fq.Circuit(3, dtype=dtype)
        circuit.ry(0, theta=0.27).cx(0, 1)
        plan = build_tensor_network_expectation(circuit, z=[1])
        template = replace(plan, nodes=_slice_nodes(plan.nodes, {4: 0}), path=())
        schedule = _slice_schedule(template, None, 1, "quality_multistart")
        layout = schedule.layout
        assert schedule is not previous
        assert layout.keys == tuple(f"input:{i}" for i in range(len(template.nodes)))
        assert layout.shapes == tuple(n.tensor.shape for n in template.nodes)
        assert layout.elements == sum(n.tensor.numel() for n in template.nodes)
        assert layout.input_bytes == sum(n.tensor.nbytes for n in template.nodes)
        assert layout.tape_bytes == sum(v.nbytes for v in schedule.dag.values)
        other = replace(template, nodes=_slice_nodes(plan.nodes, {4: 1}))
        assert _slice_schedule(other, None, 1, "quality_multistart") is schedule
        previous = schedule


def test_reverse_groups_independent_gates_across_root_depths() -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        compile_tn_reverse_schedule,
    )
    from flagquantum.runtime.executors.tensor_network.training_cuts import (
        automatic_training_cuts,
    )

    circuit = fq.Circuit(10, device="cpu", dtype=torch.complex128)
    for layer in range(5):
        for wire in range(10):
            circuit.ry(wire, theta=0.07 * (wire + layer + 1))
        for wire in range(10):
            circuit.cx(wire, (wire + 1) % 10)
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = automatic_training_cuts(plan, (11, 12))
    dag = _sliced_tn_dag(plan, slicing, None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    schedule = compile_tn_reverse_schedule(dag, reverse)
    depths = {dag.output_value_id: 0}
    records = {r.reverse_id: r for r in reverse.records}
    for record in reverse.records:
        for key in record.input_value_ids:
            depths[key] = depths[record.output_value_id] + 1

    ready = {dag.output_value_id}
    mixed = False
    for stage in schedule.stages:
        produced: set[str] = set()
        for bucket in stage:
            outputs = [records[k].output_value_id for k in bucket.reverse_ids]
            assert ready.issuperset(outputs)
            mixed |= len({depths[k] for k in outputs}) > 1
            for key in bucket.reverse_ids:
                produced.update(records[key].input_value_ids)
        ready.update(produced)
    assert mixed
    assert ready == {v.value_id for v in dag.values}

    nodes = _slice_nodes(plan.nodes, dict.fromkeys(slicing.sliced_labels, 0))
    inputs = {f"input:{i}": n.tensor.detach() for i, n in enumerate(nodes)}
    tape = execute_compiled_tn_forward_with_tape(dag, inputs)
    expected = execute_explicit_tn_reverse_dag(dag, reverse, tape)
    snapshot = _Snapshot(
        tuple(inputs),
        tuple(t.shape for t in inputs.values()),
        tape[dag.output_value_id].shape,
        schedule,
    )
    packed = torch.cat([v.reshape(-1) for v in inputs.values()])
    _, actual = snapshot.unpack(reverse, snapshot.execute(dag, reverse, packed))
    torch.testing.assert_close(actual.input_cotangents, expected.input_cotangents)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_pack_gate_run_matches_flat_views_and_pullback(dtype: torch.dtype) -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import _pack_gate_run

    gate = torch.randn((2, 3), dtype=dtype, requires_grad=True)
    fixed = torch.randn((3, 2), dtype=dtype)
    shared = [gate.T, gate.T.conj(), fixed, gate.T, gate.T]
    for inputs in (shared, [gate[0, 0], *shared, gate, gate], [fixed] * 5 + [gate]):
        expected = torch.cat([v.reshape(-1) for v in inputs])
        actual = _pack_gate_run(inputs)
        torch.testing.assert_close(actual, expected)
        seed = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, gate, seed, retain_graph=True),
            torch.autograd.grad(expected, gate, seed),
        )


@pytest.mark.parametrize("kind", ["expanded", "sliced", "transposed", "empty"])
def test_replay_stack_preserves_gate_axes_and_strides(kind: str) -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _stack_replay,
    )

    block = torch.randn(5, 2, 3, 2, 2, 2, dtype=torch.complex128)
    if kind == "expanded":
        block = block[:, :1].expand_as(block)
    elif kind == "sliced":
        block = block[:, :, ::2]
    elif kind == "transposed":
        block = block.transpose(-1, -2)
    else:
        block = block[:, :0]
    gates = list(block.unbind())
    actual = _stack_replay(gates)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, torch.stack(gates), rtol=0, atol=0)


@pytest.mark.parametrize("prefix", [(), (2,), (2, 1, 2, 2), (3, 2, 2)])
def test_strided_replay_stack_keeps_gate_and_slice_order(
    prefix: tuple[int, ...],
) -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _stack_replay,
    )

    values = torch.randn((7, *prefix, 2, 2, 2, 2), dtype=torch.complex128)
    gates = [
        gate.transpose(-1, -2) if i % 2 else gate.transpose(-4, -1).conj()
        for i, gate in enumerate(values.unbind())
    ]
    actual = _stack_replay(gates)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, torch.stack(gates), rtol=0, atol=0)


def test_four_rows_budget_shared_outputs_and_reverse_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay

    fits = slice_replay._four_rows_fit
    device = torch.device("cpu")
    mib = 1024**2
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", lambda device: 2560 * mib)
    assert fits(device, 16 * mib, 0)
    assert not fits(device, 16 * mib + 1, 0)
    assert fits(device, 20 * mib, 6 * mib)
    assert not fits(device, 20 * mib, 5 * mib)
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", lambda device: 2560 * mib - 1)
    assert not fits(device, 20 * mib, 6 * mib)
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", lambda device: 0)
    assert not fits(device, mib, 0)


@pytest.mark.parametrize("admitted", [True, False])
def test_replay_reconsiders_width_once_when_more_slices_become_local(
    monkeypatch: pytest.MonkeyPatch, admitted: bool
) -> None:
    from contextlib import nullcontext
    from contextvars import copy_context
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import slice_replay
    from flagquantum.runtime.executors.tensor_network.cpu_pair import _grid_three_m

    dag = Mock(identity="forward")
    reverse = Mock(identity="reverse")
    snapshot = Mock(shared_inputs=frozenset(), keys=(), shapes=(), batches=())
    graph = Mock()
    graph.replay.side_effect = lambda upload: upload[1].clone()
    context = copy_context()
    context.run(slice_replay._last.set, None)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    monkeypatch.setattr(slice_replay, "cuda_graph_device", lambda *_: nullcontext())
    rows = torch.arange(8, dtype=torch.float64).to(torch.complex128).view(8, 1)

    def entry(count: int, width: int) -> slice_replay._Entry:
        return slice_replay._Entry(
            (dag.identity, reverse.identity, rows.device),
            rows[:width].clone(),
            graph,
            snapshot,
            count,
        )

    capture = Mock(side_effect=[entry(2, 1), entry(4, 4 if admitted else 1)])
    monkeypatch.setattr(slice_replay, "_capture_slice", capture)
    monkeypatch.setattr(slice_replay, "_replay_payload", lambda packed, _: packed)
    for count in (2, 2, 4, 4, 8):
        result = context.run(
            slice_replay._run_packed, dag, reverse, (), (), rows[:count]
        )
        assert result is not None
        assert result[3] == (4 if admitted and count >= 4 else 1)
        torch.testing.assert_close(torch.stack(result[1]), rows[:count])
    assert capture.call_count == 2
    # Grid captures can specialize the arithmetic. Never share the resulting
    # graph with an unrestricted contraction even for identical DAG keys.
    capture.side_effect = [entry(8, 1), entry(8, 1)]
    for grid in (True, True, False):
        context.run(_grid_three_m.set, grid)
        context.run(slice_replay._run_packed, dag, reverse, (), (), rows)
    assert capture.call_count == 4


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_large_replay_uses_one_row_with_headroom(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay

    rows = torch.ones(4, 7, dtype=dtype)
    limit = 768 * 1024**2
    free = 64 * limit
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", lambda device: free)
    assert slice_replay._capture_width(rows, limit) == 1
    assert slice_replay._capture_width(rows, limit + 1) == 0
    assert slice_replay._capture_width(rows.to(torch.complex64), limit) == 0
    free -= 1
    assert slice_replay._capture_width(rows, limit) == 0


def test_single_real_replay_limits_physical_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay

    width = slice_replay._capture_width
    rows = torch.ones(2, 9, dtype=torch.float64)
    limit = 12 * 1024**3
    available = 6 * limit
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", lambda device: available)
    assert width(rows[:1], limit) == 1
    assert width(rows, limit) == 0
    assert width(rows[:1].to(torch.complex128), limit) == 0
    assert width(rows[:1], limit + 1) == 0
    available -= 1
    assert width(rows[:1], limit) == 0


def test_streamed_real_rows_use_one_buffer_and_validate_every_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from contextvars import copy_context
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    # Small actual operands, large logical tape. The mock graph echoes the
    # uploaded row to expose accidental aliasing and changes in slice order.
    tape = 4 * 1024**3
    dag = Mock(identity="forward", values=[Mock(nbytes=tape, shape=(1,) * 25)])
    reverse = Mock(identity="reverse", records=[Mock()])
    graph = Mock()
    graph.replay.side_effect = lambda upload: upload[1].clone()
    capture = Mock(return_value=graph)
    monkeypatch.setattr(replay, "cuda_graph_device", lambda *_: nullcontext())
    monkeypatch.setattr(replay, "cuda_warmup_stream", lambda *_: nullcontext())
    monkeypatch.setattr(replay, "_warmup", Mock())
    monkeypatch.setattr(replay, "capture_cuda_graph", capture)
    monkeypatch.setattr(
        replay, "_compile_validated_reverse", lambda *_: Mock(kernel_launch_count=1)
    )
    monkeypatch.setattr(
        replay._Snapshot, "execute_rows", lambda self, dag, reverse, rows: rows.clone()
    )
    available = 6 * tape
    monkeypatch.setattr(replay, "cuda_free_bytes", lambda _: available)
    context = copy_context()
    context.run(replay._last.set, None)
    rows = torch.arange(8 * 9000, dtype=torch.float64).to(torch.complex128).view(8, -1)
    for _ in range(2):
        result = context.run(replay._run_packed, dag, reverse, (), (), rows)
        assert result is not None
        snapshot, outputs, real, width = result
        assert real and width == 1 and snapshot.schedule is not None
        torch.testing.assert_close(torch.stack(outputs), rows.real)
        rows.add_(1)
    assert capture.call_count == 1 and graph.replay.call_count == 16
    assert capture.call_args.args[1][0].shape == (1, 9000)
    rows[-1, -1] = rows.new_tensor(1j)
    assert context.run(replay._run_packed, dag, reverse, (), (), rows) is None
    rows[-1, -1] = 0
    available -= 1
    assert context.run(replay._run_packed, dag, reverse, (), (), rows) is None
    assert capture.call_count == 1 and graph.replay.call_count == 16


def test_rank_25_replay_never_adds_a_slice_axis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    dag = Mock(identity="dag", values=[Mock(nbytes=512, shape=(1,) * 25)])
    reverse = Mock(identity="reverse", records=[Mock()])
    packed = torch.ones(4, 8, dtype=torch.complex128)
    payload = replay._replay_payload(packed, dag)
    assert payload.dtype == torch.float64
    monkeypatch.setattr(replay, "cuda_warmup_stream", lambda _: nullcontext())
    monkeypatch.setattr(replay, "_warmup", Mock())
    monkeypatch.setattr(replay, "capture_cuda_graph", Mock())
    monkeypatch.setattr(
        replay, "_compile_validated_reverse", lambda *_: Mock(kernel_launch_count=1)
    )
    monkeypatch.setattr(
        replay._Snapshot, "execute_rows", lambda self, dag, reverse, rows: rows.clone()
    )
    entry = replay._capture_slice(dag, reverse, (), (), payload, frozenset())
    assert entry is not None and entry.buffer.shape == (1, 8)
    dag.values[0].shape = (1,) * 26
    assert replay._replay_payload(packed, dag) is packed
    assert replay._replay_payload(packed, dag, extended=True) is packed
    row = packed[:1]
    assert replay._replay_payload(row, dag) is row
    assert replay._replay_payload(row, dag, extended=True).dtype == torch.float64
    dag.values[0].shape = (2,) * 27
    assert replay._replay_payload(row, dag, extended=True) is row


def test_pack_scalar_gradients_preserves_unused_and_nonfinite_slots() -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _pack_scalar_gradients,
    )

    value = torch.ones(1, dtype=torch.complex128)
    p = torch.ones((), dtype=torch.float64, requires_grad=True)
    grad = p.detach()
    pattern = (None, grad, grad.neg(), None, grad * torch.inf, grad * torch.nan)
    vector = _pack_scalar_gradients(value, (p,) * 2904, pattern * 484)
    assert vector is not None and not vector.requires_grad
    expected = torch.tensor([0, 1, -1, 0, torch.inf, torch.nan], dtype=p.dtype)
    torch.testing.assert_close(vector, expected.repeat(484), equal_nan=True)
    vector.zero_()
    assert grad.item() == 1
    assert _pack_scalar_gradients(value, (p.float(),), (None,)) is None
    assert _pack_scalar_gradients(value, (p,), (grad.view(1),)) is None
    assert _pack_scalar_gradients(value, (p,) * 16385, (grad,) * 16385) is None


def test_replay_sharing_is_scoped_to_batchable_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    angle = torch.tensor(0.27, dtype=torch.float64, requires_grad=True)
    circuit = fq.Circuit(3, device="cpu", dtype=torch.complex128)
    circuit.ry(0, theta=angle).cx(0, 1)
    plan = build_tensor_network_expectation(circuit, z=[1])
    dag = _sliced_tn_dag(plan, plan.slicing_plan(sliced_labels=(4,)), None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    layout = replay._ReplayLayout.from_dag(dag)
    expected = frozenset(
        key
        for key, node in zip(layout.keys, plan.nodes, strict=True)
        if 4 not in node.labels
    )
    assert 0 < len(expected) < len(layout.keys)
    run = Mock(return_value=None)
    monkeypatch.setattr(replay, "_replay_enabled", lambda *_: True)
    monkeypatch.setattr(replay, "_run_packed", run)
    rows = (((4, 0),), ((4, 1),))
    # An additional rank-owned cut is fixed even when other rows vary.
    fixed = next(k for node in plan.nodes for k in node.labels if 4 not in node.labels)
    local = tuple((*row, (fixed, 1)) for row in rows)
    assert replay._shared_slice_inputs(plan.nodes, layout, local) == expected
    changed = (*local, ((4, 0), (fixed, 0)))
    assert replay._shared_slice_inputs(plan.nodes, layout, changed) < expected
    large = replace(layout, tape_bytes=replay._LARGE_ROW_LIMIT)
    second = tuple((*row, (fixed, 0)) for row in rows)
    groups = local * 2 + second * 2
    assert replay._shared_slice_inputs(plan.nodes, large, groups) == expected
    # Four consecutive uploads may each fix a different cut. A change
    # inside even the last upload must disable sharing for that operand.
    assert replay._shared_slice_inputs(plan.nodes, large, groups * 2) == expected
    assert (
        replay._shared_slice_inputs(plan.nodes, large, (groups * 2)[:-1] + local[:1])
        < expected
    )
    assert not replay._shared_slice_inputs(plan.nodes, large, groups * 3)
    assert (
        replay._shared_slice_inputs(plan.nodes, large, groups[:-1] + local[:1])
        < expected
    )
    assert replay._shared_slice_inputs(plan.nodes, large, groups[:2]) == expected
    oversized = replace(large, tape_bytes=replay._LARGE_ROW_LIMIT + 1)
    assert not replay._shared_slice_inputs(plan.nodes, oversized, groups)
    streamed = replace(layout, tape_bytes=replay._PACKED_TAPE_LIMIT + 1)
    for current, count in ((layout, 1), (layout, 2), (streamed, 2)):
        run.reset_mock()
        replay._replay_local_slices(
            dag, reverse, plan.nodes, current, rows[:count], (angle,)
        )
        run.assert_called_once()
        assert run.call_args.args[-1] == (expected if count == 2 else frozenset())


def test_real_capture_reuses_only_the_rank_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from contextvars import copy_context
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    dag = Mock(identity="forward", values=[Mock(shape=(2, 2))])
    reverse = Mock(identity="reverse")
    graph = Mock()
    graph.replay.side_effect = lambda upload: upload[1].clone()
    snapshot = Mock(shared_inputs=frozenset(), keys=(), shapes=(), batches=())
    monkeypatch.setattr(replay, "cuda_graph_device", lambda *_: nullcontext())
    rows = torch.ones(1, 4, dtype=torch.complex128)
    entry = replay._Entry(
        (dag.identity, reverse.identity, rows.device),
        rows.real.clone(),
        graph,
        snapshot,
        1,
    )
    capture = Mock(side_effect=[entry, None])
    monkeypatch.setattr(replay, "_capture_slice", capture)
    context = copy_context()
    context.run(replay._last.set, None)
    run = replay._run_packed
    assert context.run(run, dag, reverse, (), (), rows) is not None
    # A matching capture must not traverse the DAG a second time.
    del dag.values
    rows.add_(2)
    result = context.run(run, dag, reverse, (), (), rows)
    assert result is not None
    torch.testing.assert_close(result[1][0], rows[0].real)
    rows[0, 0] = rows.new_tensor(1j)
    assert context.run(run, dag, reverse, (), (), rows) is None
    assert capture.call_args.args[4] is rows
    assert graph.replay.call_count == 2
    for value in (float("inf"), float("nan")):
        rows[0, 0] = value
        assert replay._replay_payload(rows, None) is rows
    oversized = rows.new_ones((1, 65537))
    assert replay._replay_payload(oversized, None) is oversized


@pytest.mark.parametrize("finite", [True, False])
def test_single_vector_pullback_diagnostics(finite: bool) -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _pullback_diagnostics,
    )

    seed = torch.tensor(finite)
    gradient = torch.ones(1024, dtype=torch.float64)
    assert _pullback_diagnostics(seed, (None, gradient)) == (finite, 0)
    gradient[::2] = float("inf")
    assert _pullback_diagnostics(seed, (gradient,)) == (finite, 1)


def test_staged_real_tape_requires_full_capture_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay

    width = slice_replay._capture_width
    gib = 1024**3
    rows = torch.ones(2, 9, dtype=torch.float64)
    available = 72 * gib
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", lambda device: available)
    assert width(rows[:1], 16 * gib, staged=True) == 1
    assert width(rows[:1], 16 * gib) == 0
    assert width(rows[:1], 16 * gib + 1, staged=True) == 0
    assert width(rows, 16 * gib, staged=True) == 0
    assert width(rows[0], 16 * gib, staged=True) == 0
    assert width(rows[:1].to(torch.complex128), 16 * gib, staged=True) == 0
    complex_rows = rows.to(torch.complex128)
    assert width(complex_rows[:1], 6 * gib, staged=True) == 1
    assert width(complex_rows[:1], 6 * gib) == 0
    assert width(complex_rows, 6 * gib, staged=True) == 0
    assert width(complex_rows[:1], 6 * gib + 1, staged=True) == 0
    assert width(complex_rows[:1], 16 * gib, staged=True, wide=True) == 1
    assert width(complex_rows[:1], 16 * gib + 1, staged=True, wide=True) == 0
    assert width(complex_rows, 16 * gib, staged=True, wide=True) == 0
    assert width(complex_rows[:1], 16 * gib, wide=True) == 0
    available -= 1
    assert width(complex_rows[:1], 8 * gib, staged=True, wide=True) == 0
    assert width(complex_rows[:1], 6 * gib, staged=True) == 0
    assert width(rows[:1], 12 * gib + 1, staged=True) == 0
    assert width(rows[:1], 16 * gib, staged=True) == 0


@pytest.mark.parametrize(
    ("dtype", "logical_gib", "free_gib"),
    [
        (torch.complex128, 16, 36),
        (torch.complex128, 8, 20),
        (torch.float64, 16, 20),
        (torch.float64, 8, 12),
    ],
)
def test_isolated_wide_replay_budgets_physical_tapes(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    logical_gib: int,
    free_gib: int,
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay

    gib = 1024**3
    available = free_gib * gib
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", lambda device: available)
    row = torch.ones(1, 9, dtype=dtype)
    width = slice_replay._capture_width
    tape = logical_gib * gib
    assert width(row, tape, staged=True, wide=True, isolate_warmup=True) == 1
    assert width(row, tape, staged=True, wide=True) == 0
    assert width(row, tape, staged=True, isolate_warmup=True) == 0
    assert width(row, tape, wide=True, isolate_warmup=True) == 0
    assert (
        width(row.expand(2, -1), tape, staged=True, wide=True, isolate_warmup=True) == 0
    )
    available -= 1
    assert width(row, tape, staged=True, wide=True, isolate_warmup=True) == 0


def test_reverse_batches_charge_each_split_and_keep_record_order() -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _reverse_batches,
        _reverse_cost,
        _ReverseGroups,
    )

    ids = list("abcdef")
    sizes = dict(zip(ids, (4, 4, 4, 8, 2, 6), strict=True))
    assert list(_reverse_batches(ids, sizes, 8)) == [
        ["a", "b"],
        ["c"],
        ["d"],
        ["e", "f"],
    ]
    groups: _ReverseGroups = {0: {("ij,jk->ik", "ij,jk->ik", (2,), (2,), (2,)): ids}}
    assert _reverse_cost(groups, sizes) == (5, 28)
    assert _reverse_cost(groups, sizes, 8) == (14, 8)


def test_streamed_complex_row_preserves_memory_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    rows = torch.empty(2, 10, dtype=torch.complex128)
    limit = replay._STREAMED_COMPLEX_LIMIT
    free = 32 * limit
    monkeypatch.setattr(replay, "cuda_free_bytes", lambda device: free)
    assert replay._capture_width(rows[:1], limit) == 1
    assert replay._capture_width(rows, limit) == 0
    assert replay._capture_width(rows[:1], limit + 1) == 0
    free -= 1
    assert replay._capture_width(rows[:1], limit) == 0
    free = 64 * replay._PACKED_TAPE_LIMIT - 1
    assert replay._capture_width(rows[:1], replay._PACKED_TAPE_LIMIT + 1) == 0


def test_large_row_needs_single_buffer_and_free_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    rows = torch.empty(2, 8, dtype=torch.complex128)
    limit = replay._LARGE_ROW_LIMIT
    free = 64 * 1024**3
    monkeypatch.setattr(replay, "cuda_free_bytes", lambda device: free)
    assert replay._capture_width(rows[:1], limit) == 0
    assert replay._capture_width(rows[:1], limit, large_row=True) == 1
    assert replay._capture_width(rows, limit, large_row=True) == 0
    assert replay._capture_width(rows[:1], limit + 1, large_row=True) == 0
    free -= 1
    assert replay._capture_width(rows[:1], limit, large_row=True) == 0


@pytest.mark.parametrize("width", [2, 4])
@pytest.mark.parametrize("batch_shared", [False, True])
def test_stream_shared_tree_matches_summed_leaf_pullback(
    width: int, batch_shared: bool
) -> None:
    from flagquantum.runtime.executors.tensor_network.matrix_replay import (
        plan_matrix_batches,
        shared_matrix_batches,
    )

    circuit = fq.Circuit(5, device="cpu", dtype=torch.complex128)
    for _ in range(3):
        for i in range(5):
            circuit.rx(i, theta=0.31 + i * 0.1)
            circuit.cx(i, (i + 1) % 5)
    plan = build_tensor_network_expectation(circuit, z=[0])
    dag = _sliced_tn_dag(plan, plan.slicing_plan(sliced_labels=(6, 7)), None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    rows = []
    for i in range(width):
        nodes = _slice_nodes(plan.nodes, {6: i // 2, 7: i % 2})
        rows.append(torch.cat([node.tensor.flatten() for node in nodes]))
    keys = tuple(f"input:{i}" for i in range(len(nodes)))
    shared = frozenset(
        k
        for k, n in zip(keys, plan.nodes, strict=True)
        if ({7} if width == 2 else {6, 7}).isdisjoint(n.labels)
    )
    snapshot = _Snapshot(
        keys,
        tuple(n.tensor.shape for n in nodes),
        torch.Size(dag.values[-1].shape),
        shared_inputs=shared,
        shared_batches=(
            shared_matrix_batches(plan_matrix_batches(dag, reverse), shared)
            if batch_shared
            else ()
        ),
    )
    if batch_shared:
        assert any(len(batch.pairs) > 1 for batch in snapshot.shared_batches)
    assert 0 < len(shared) < len(keys)
    for scale in (1.0, 0.98):
        packed = torch.stack(rows) * scale
        expected = torch.stack([snapshot.execute(dag, reverse, row) for row in packed])
        actual = snapshot.execute_shared(dag, reverse, packed)
        torch.testing.assert_close(actual[:, 0], expected[:, 0])
        for k, a, b in zip(
            keys,
            snapshot.inputs(actual[:, 1:]).values(),
            snapshot.inputs(expected[:, 1:]).values(),
            strict=True,
        ):
            if k in shared:
                torch.testing.assert_close(a[0], b.sum(0))
                assert not a[1:].count_nonzero()
            else:
                torch.testing.assert_close(a, b)


def test_stream_reuse_accounts_for_one_shared_copy_per_group() -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _reuse_streamed_tree,
    )

    circuit = fq.Circuit(3, device="cpu", dtype=torch.complex128)
    circuit.ry(0, theta=0.5).cx(0, 1)
    plan = build_tensor_network_expectation(circuit, z=[1])
    dag = _sliced_tn_dag(plan, plan.slicing_plan(sliced_labels=(4,)), None)
    first, second = dag.operations[:2]
    # A common tenth of the work saves 5% in pairs and 7.5% in fours.
    common = replace(first, estimated_cost=92, intermediate_elements=1)
    other = replace(second, estimated_cost=892, intermediate_elements=1)
    dag = replace(dag, operations=(common, other))
    shared = frozenset(common.input_value_ids)
    assert not _reuse_streamed_tree(dag, shared, 2)
    assert _reuse_streamed_tree(dag, shared, 4)
    assert not _reuse_streamed_tree(dag, frozenset(), 4)


def test_chunked_replay_reduces_each_slice_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    angle = torch.tensor(0.27, dtype=torch.float64, requires_grad=True)
    unused = angle.detach().clone().requires_grad_()
    circuit = fq.Circuit(3, device="cpu", dtype=torch.complex128)
    circuit.ry(0, theta=angle).cx(0, 1)
    plan = build_tensor_network_expectation(circuit, z=[1])
    dag = _sliced_tn_dag(plan, plan.slicing_plan(sliced_labels=(4,)), None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    layout = replay._ReplayLayout.from_dag(dag)
    snap = _Snapshot(layout.keys, layout.shapes, torch.Size(dag.values[-1].shape))
    calls = []

    def execute(*args: object) -> tuple[_Snapshot, list[torch.Tensor], bool, int]:
        packed = args[4]
        assert isinstance(packed, torch.Tensor)
        calls.append(len(packed))
        return snap, [snap.execute(dag, reverse, row) for row in packed], False, 1

    monkeypatch.setattr(replay, "_replay_enabled", lambda *_: True)
    monkeypatch.setattr(replay, "_run_packed", execute)
    rows = (((4, 0),),) * 16 + (((4, 1),),) * 16
    args = (dag, reverse, plan.nodes, layout, rows, (angle, unused))
    result = replay._replay_chunked_slices(*args)
    assert result is not None and calls == [16, 16]
    value, gradients, bad, bad_grad, _, width, vector = result
    assert (bad, bad_grad, width) == (0, 0, 1)
    torch.testing.assert_close(value.real.squeeze(), 16 * angle.cos())
    torch.testing.assert_close(gradients[0], -16 * angle.sin())
    assert gradients[1] is None
    torch.testing.assert_close(
        vector, torch.stack((-16 * angle.sin(), angle.new_zeros(())))
    )
    monkeypatch.setattr(
        replay, "_replay_local_slices", Mock(side_effect=(result, None))
    )
    assert replay._replay_chunked_slices(*args) is None


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_large_rows_use_one_capture_buffer(
    monkeypatch: pytest.MonkeyPatch,
    count: int,
) -> None:
    from contextlib import nullcontext
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    dag = Mock(
        identity="dag",
        operations=[None] * 1024,
        values=[Mock(nbytes=replay._LARGE_ROW_LIMIT, shape=(8,))],
    )
    reverse = Mock(identity="reverse", records=[Mock()])
    rows = torch.ones(count, 8, dtype=torch.complex128)
    free = 64 * 1024**3
    monkeypatch.setattr(replay, "cuda_free_bytes", lambda _: free)
    monkeypatch.setattr(replay, "cuda_warmup_stream", lambda _: nullcontext())
    monkeypatch.setattr(replay, "_warmup", Mock())
    monkeypatch.setattr(replay, "capture_cuda_graph", Mock())
    monkeypatch.setattr(
        replay, "_compile_validated_reverse", lambda *_: Mock(kernel_launch_count=1)
    )
    monkeypatch.setattr(
        replay._Snapshot, "execute_rows", lambda self, dag, reverse, rows: rows.clone()
    )
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    planner = Mock(return_value=())
    monkeypatch.setattr(replay, "plan_matrix_batches", planner)
    entry = replay._capture_slice(dag, reverse, (), (), rows, frozenset())
    assert entry is not None and entry.buffer.shape == (1, 8)
    assert planner.call_count == int(count in (1, 2, 4))
    planner.reset_mock()
    if count == 2:
        monkeypatch.setattr(replay, "_reuse_streamed_tree", lambda *_: True)
        monkeypatch.setattr(
            replay._Snapshot,
            "execute_shared",
            lambda self, dag, reverse, rows: rows.clone(),
        )
        shared = frozenset(("input:0",))
        entry = replay._capture_slice(dag, reverse, (), (), rows, shared)
        assert entry is not None and entry.buffer.shape == rows.shape
        planner.assert_called_once_with(dag, reverse)
        planner.reset_mock()
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        entry = replay._capture_slice(dag, reverse, (), (), rows, shared)
        assert entry is not None and not entry.snapshot.shared_batches
        planner.assert_not_called()
    free -= 1
    assert replay._capture_slice(dag, reverse, (), (), rows, frozenset()) is None


def test_large_matrix_batches_preserve_pair_order_and_small_groups() -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network.matrix_replay import (
        MatrixBatch,
        split_large_matrix_batches,
    )

    pairs = (Mock(), Mock())
    small = MatrixBatch((1, 256, 256, 256), pairs)
    for shape in ((1, 512, 256, 1), (1, 1, 512, 256), (2, 256, 1, 256)):
        large = MatrixBatch(shape, pairs)
        split = tuple(MatrixBatch(shape, (pair,)) for pair in pairs)
        assert split_large_matrix_batches((small, large, small)) == (
            small,
            *split,
            small,
        )
        assert split_large_matrix_batches(split) == split


def test_only_private_replay_releases_consumed_operands() -> None:
    from flagquantum.runtime.executors.tensor_network.compiled_execution import (
        _execute_validated_forward,
        _propagate_compiled_cotangents,
        compile_tn_reverse_schedule,
    )

    circuit = fq.Circuit(6, device="cpu", dtype=torch.complex128)
    for layer in range(4):
        for wire in range(6):
            circuit.rx(wire, theta=0.07 * (wire + layer + 1))
            circuit.cx(wire, (wire + 1) % 6)
    plan = build_tensor_network_expectation(circuit, z=[0])
    dag = _sliced_tn_dag(plan, plan.slicing_plan(sliced_labels=(7, 8)), None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    schedule = compile_tn_reverse_schedule(dag, reverse)
    sizes = [len(bucket.reverse_ids) for stage in schedule.stages for bucket in stage]
    assert min(sizes) == 1 and max(sizes) > 1
    nodes = _slice_nodes(plan.nodes, {7: 0, 8: 1})
    inputs = {f"input:{i}": node.tensor.detach() for i, node in enumerate(nodes)}
    public = execute_compiled_tn_forward_with_tape(dag, inputs)
    saved = public.copy()
    expected, _, _ = _propagate_compiled_cotangents(dag, reverse, public)
    assert public == saved
    private = _execute_validated_forward(dag, inputs, matrix_tape=True, stacks={})
    actual, _, _ = _propagate_compiled_cotangents(
        dag, reverse, private, schedule=schedule, cpu_bmm=True, stacks={}
    )
    assert set(private) == {dag.output_value_id}
    assert set(inputs) == set(expected)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_matrix_replay_matches_explicit_leaf_pullbacks(dtype: torch.dtype) -> None:
    from flagquantum.runtime.executors.tensor_network.matrix_replay import (
        plan_matrix_batches,
    )

    circuit = fq.Circuit(5, device="cpu", dtype=torch.complex128)
    for _ in range(3):
        for i in range(5):
            circuit.rx(i, theta=0.31 + i * 0.1)
            circuit.cx(i, (i + 1) % 5)
    plan = build_tensor_network_expectation(circuit, z=[0])
    slicing = plan.slicing_plan(sliced_labels=(6, 7))
    dag = _sliced_tn_dag(plan, slicing, None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    batches = plan_matrix_batches(dag, reverse)
    assert any(len(batch.pairs) > 1 for batch in batches)
    assert any(pair.flip for batch in batches for pair in batch.pairs)
    # Compare against batching equal matrix shapes strictly within a level.
    depth = {v.value_id: 0 for v in dag.values if v.producer_id is None}
    for op in dag.operations:
        depth[op.output_value_id] = 1 + max(depth[v] for v in op.input_value_ids)
    level_groups = {
        (depth[pair.record.output_value_id], batch.shape)
        for batch in batches
        for pair in batch.pairs
    }
    assert len(batches) < len(level_groups)
    available = {key for key, level in depth.items() if level == 0}
    for batch in batches:
        for pair in batch.pairs:
            for key in pair.record.input_value_ids:
                available.remove(key)
        available.update(pair.record.output_value_id for pair in batch.pairs)
    assert available == {dag.output_value_id}
    nodes = _slice_nodes(plan.nodes, {6: 0, 7: 1})
    snapshot = _Snapshot(
        tuple(f"input:{j}" for j in range(len(nodes))),
        tuple(node.tensor.shape for node in nodes),
        torch.Size(dag.values[-1].shape),
        batches=batches,
    )
    generator = torch.Generator().manual_seed(42)
    for _ in range(2):
        packed = (
            torch.randn(
                sum(shape.numel() for shape in snapshot.shapes),
                dtype=dtype,
                generator=generator,
            )
            * 0.7
        )
        tape = execute_compiled_tn_forward_with_tape(dag, snapshot.inputs(packed))
        expected = execute_explicit_tn_reverse_dag(dag, reverse, tape)
        output, actual = snapshot.unpack(
            reverse, snapshot.execute(dag, reverse, packed)
        )
        torch.testing.assert_close(output, tape[dag.output_value_id])
        torch.testing.assert_close(actual.input_cotangents, expected.input_cotangents)
        assert sorted(actual.executed_reverse_ids) == sorted(
            expected.executed_reverse_ids
        )
        assert actual.executed_reverse_ids == tuple(
            pair.record.reverse_id
            for batch in reversed(batches)
            for pair in batch.pairs
        )
    first = reverse.records[0]
    wrong = replace(first, input_value_ids=first.input_value_ids[::-1])
    assert not plan_matrix_batches(
        dag, replace(reverse, records=(wrong, *reverse.records[1:]))
    )
    assert not plan_matrix_batches(dag, replace(reverse, records=reverse.records[1:]))


def test_matrix_batches_selected_only_for_single_row_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from contextvars import copy_context
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import slice_replay as replay

    circuit = fq.Circuit(5, device="cpu", dtype=torch.complex128)
    for _ in range(60):
        for i in range(5):
            circuit.rx(i, theta=0.31 + i * 0.1)
            circuit.cx(i, (i + 1) % 5)
    plan = build_tensor_network_expectation(circuit, z=[0])
    dag = _sliced_tn_dag(plan, plan.slicing_plan(sliced_labels=(6, 7)), None)
    reverse = plan_explicit_tn_reverse_dag(dag)
    nodes = _slice_nodes(plan.nodes, {6: 0, 7: 1})
    keys = tuple(f"input:{j}" for j in range(len(nodes)))
    shapes = tuple(node.tensor.shape for node in nodes)
    packed = torch.cat([node.tensor.detach().reshape(-1) for node in nodes])[None]
    monkeypatch.setattr(replay, "cuda_warmup_stream", lambda _: nullcontext())
    monkeypatch.setattr(replay, "_warmup", Mock())
    monkeypatch.setattr(replay, "capture_cuda_graph", Mock())
    monkeypatch.setattr(replay, "_capture_width", lambda *args, **kwargs: 1)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    entry = replay._capture_slice(dag, reverse, keys, shapes, packed, frozenset())
    assert entry is not None and entry.snapshot.batches
    entry = replay._capture_slice(
        dag, reverse, keys, shapes, packed.expand(2, -1), frozenset()
    )
    assert entry is not None and entry.snapshot.batches and len(entry.buffer) == 1
    for rows in (packed.expand(3, -1), packed.to(torch.complex64)):
        entry = replay._capture_slice(dag, reverse, keys, shapes, rows, frozenset())
        assert entry is not None and not entry.snapshot.batches
    # Model a large tape on CPU. The number of local assignments can
    # increase without widening the captured graph or its scratch storage.
    with monkeypatch.context() as limits:
        limits.setattr(replay, "_PACKED_TAPE_LIMIT", 1)
        limits.setattr(replay, "_SMALL_TAPE_LIMIT", 1)
        limits.setattr(replay, "cuda_graph_device", lambda *_: nullcontext())
        limits.setattr(replay, "_replay_payload", lambda payload, _: payload)
        graph = Mock()
        graph.replay.side_effect = lambda upload: upload[1].clone()
        capture_graph = Mock(return_value=graph)
        limits.setattr(replay, "capture_cuda_graph", capture_graph)
        context = copy_context()
        context.run(replay._last.set, None)
        for count in (2, 4, 4, 8):
            rows = packed.expand(count, -1)
            result = context.run(replay._run_packed, dag, reverse, keys, shapes, rows)
            assert result is not None and result[3] == 1
            assert bool(result[0].batches) == (count <= 4)
            torch.testing.assert_close(torch.stack(result[1]), rows)
        assert capture_graph.call_count == 3
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    entry = replay._capture_slice(dag, reverse, keys, shapes, packed, frozenset())
    assert entry is not None and not entry.snapshot.batches
    context = copy_context()
    context.run(replay._last.set, entry)
    monkeypatch.setattr(replay, "cuda_graph_device", lambda *_: nullcontext())
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    capture = Mock(return_value=None)
    monkeypatch.setattr(replay, "_capture_slice", capture)
    assert context.run(replay._run_packed, dag, reverse, keys, shapes, packed) is None
    capture.assert_called_once()
