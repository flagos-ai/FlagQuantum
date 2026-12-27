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
