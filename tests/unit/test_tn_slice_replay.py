"""The packed graph payload must reproduce the explicit reverse on fresh gates."""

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
