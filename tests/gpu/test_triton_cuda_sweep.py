"""Exercise consecutive requests in the Triton CUDA parameter sweep example."""

import io
import json
import math

import pytest
import torch

import flagquantum as fq
from examples.simulation.triton_cuda_sweep import serve

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.triton,
    pytest.mark.integration,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def test_demo_recovers_after_invalid_requests() -> None:
    requests = io.StringIO(
        '{"theta":0}\nnot-json\n{"theta":true}\n{"theta":1e999}\n'
        '{"wrong":1}\n{"theta":3.14159265}\n{"theta":0}\n'
    )
    output = io.StringIO()
    serve(None, 3, requests, output)
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(rows) == 7
    assert all("error" in row for row in rows[1:5])
    assert [rows[i]["probability"] for i in (0, 5, 6)] == pytest.approx(
        [0, 1, 0], abs=2e-5
    )


def test_sweep_replays_saved_plan_with_multiple_parameters() -> None:
    circuit = fq.Circuit(3).ry(0, fq.Parameter("x")).ry(2, fq.Parameter("y"))
    options = fq.ExecutionOptions(
        backend="triton",
        device="cuda:0",
        method="statevector",
        require_gradients=False,
        allow_backend_fallback=False,
        precision="complex64",
    )
    first = fq.run(circuit, options=options, inputs={"x": 0.0, "y": 0.0})
    plan = fq.ExecutionPlan.from_dict(json.loads(json.dumps(first.plan.to_dict())))
    output = io.StringIO()
    with pytest.raises(ValueError, match="Basis index"):
        serve(plan, 8, io.StringIO(), output)
    requests = io.StringIO('{"x":0.5,"y":1}\n{"x":0.2}\n{"y":0,"x":0.5}\n')
    serve(plan, 5, requests, output)
    a, error, b = map(json.loads, output.getvalue().splitlines())
    assert a["probability"] == pytest.approx(
        (math.sin(0.25) * math.sin(0.5)) ** 2, abs=2e-6
    )
    assert "error" in error
    assert b["probability"] == pytest.approx(0, abs=2e-6)
