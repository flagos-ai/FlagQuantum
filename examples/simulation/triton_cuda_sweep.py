"""Stream scalar parameter bindings through one local Triton CUDA plan."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, TextIO

import torch

import flagquantum as fq


def demo(theta: float) -> fq.ExecutionResult:
    """Run a circuit with P(11) = sin(theta / 2)**2."""
    circuit = fq.Circuit(2).ry(0, fq.Parameter("theta")).cx(0, 1)
    return fq.run(
        circuit,
        inputs={"theta": theta},
        options=fq.ExecutionOptions(
            backend="triton",
            device="cuda:0",
            method="statevector",
            precision="complex64",
            require_gradients=False,
            allow_backend_fallback=False,
        ),
    )


def bindings(line: str) -> dict[str, float]:
    """Accept only finite real scalars from a JSON object."""
    values = json.loads(line)
    if not isinstance(values, dict) or not values:
        raise ValueError("Expected a nonempty JSON object")
    inputs = {}
    for key, value in values.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Expected a finite number for {key!r}")
        inputs[key] = float(value)
    return inputs


def parameter_names(plan: fq.ExecutionPlan) -> set[str]:
    """Check the serialized plan once, before processing requests."""
    payload: dict[str, Any] = plan.to_dict()
    decision = payload["decision"]
    extensions = payload["extensions"]
    if (
        plan.backend != "triton"
        or plan.device.split(":")[0] != "cuda"
        or plan.method != "statevector"
        or plan.is_distributed
        or plan.batch_size != 1
        or decision["require_gradients"]
        or not extensions
        or extensions[0]["kind"] != "runtime_inputs"
    ):
        raise ValueError(
            "Expected a symbolic single-device forward Triton CUDA statevector plan"
        )
    return set(extensions[0]["payload"]["parameters"])


@torch.no_grad()
def serve(
    plan: fq.ExecutionPlan | None, index: int, source: TextIO, output: TextIO
) -> None:
    """Return one basis probability per request without retaining result tensors."""
    if plan is None:
        names, width = {"theta"}, 2
    else:
        names = parameter_names(plan)
        if plan.analysis is None:
            raise ValueError("Expected a statevector circuit")
        width = plan.analysis.n_qubits
    if not 0 <= index < 1 << width:
        raise ValueError("Basis index outside the statevector")
    for line in source:
        try:
            inputs = bindings(line)
            if inputs.keys() != names:
                raise ValueError(f"Expected parameters {sorted(names)}")
        except (ValueError, OverflowError) as exc:
            print(json.dumps({"error": str(exc)}), file=output, flush=True)
            continue
        if plan is None:
            result = demo(inputs["theta"])
            plan = result.plan
        else:
            result = fq.run(plan, inputs=inputs)
        state = result.statevector()
        if state.device.type != "cuda":
            raise RuntimeError("Expected a CUDA statevector")
        # Read one complex scalar and avoid two separate GPU pointwise launches.
        probability = abs(state.reshape(-1)[index].item()) ** 2
        del result, state
        print(
            json.dumps({"probability": probability}, allow_nan=False),
            file=output,
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, help="Trusted symbolic ExecutionPlan JSON")
    parser.add_argument("--index", type=int, default=3, help="Flat basis index")
    args = parser.parse_args()
    plan = (
        None
        if args.plan is None
        else fq.ExecutionPlan.from_dict(
            json.loads(args.plan.read_text(encoding="utf-8"))
        )
    )
    serve(plan, args.index, sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
