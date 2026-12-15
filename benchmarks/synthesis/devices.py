"""Single-device synthesis probe. Run with python -m benchmarks.synthesis.devices."""

import argparse
import json
import platform
from statistics import median
from time import perf_counter_ns
from typing import Literal

import torch

import flagquantum as fq
from flagquantum import synth
from flagquantum.compute.local import get_platform_runtime
from flagquantum.runtime.execution_plan_contract import ExecutionPlanContractError

Device = Literal["cpu", "cuda", "flagos"]
DEVICES: tuple[Device, ...] = ("cpu", "cuda", "flagos")


def polynomial(x: int, y: int) -> int:
    return x * x + y


def probe(
    program: synth.Program,
    bits: int,
    device: Device,
    precision: Literal["complex64", "complex128"],
) -> dict[str, object]:
    try:
        bound = program.to_device(device, precision=precision)
    except ExecutionPlanContractError as exc:
        if exc.reason_code != "backend_unavailable":
            raise
        return {"status": "unavailable", "reason": str(exc)}
    tolerance = 1e-6 if precision == "complex64" else 1e-10
    plan = bound.execution
    runtime = get_platform_runtime(device)
    # Logical target without routing. All workspace bits must finish at zero.
    size = 1 << bits
    y_size = 1 << len(program.registers["y"])
    expected = torch.zeros(1 << program.circuit.n_wires, dtype=torch.complex128)
    joint = {}
    for x in range(size):
        for y in range(y_size):
            value = polynomial(x, y)
            key = (x, y, value)
            joint[key] = 1 / (size * y_size)
            index = 0
            for name, word in zip(("x", "y", "result"), key, strict=True):
                wires = program.registers[name]
                for bit, wire in enumerate(reversed(wires)):
                    index |= ((word >> bit) & 1) << (program.circuit.n_wires - 1 - wire)
            expected[index] = (size * y_size) ** -0.5
    durations = []
    error = 0.0
    target = torch.device(plan.device)
    for trial in range(6):
        runtime.synchronize(target)
        start = perf_counter_ns()
        result = fq.run(bound)
        runtime.synchronize(target)
        elapsed = perf_counter_ns() - start
        if trial:
            durations.append(elapsed / 1e6)
        observed = bound.probabilities(result, registers=("x", "y", "result"))
        if observed.keys() != joint.keys() or any(
            abs(observed[k] - v) > tolerance for k, v in joint.items()
        ):
            raise ValueError("joint distribution differs from the classical polynomial")
        state = result.statevector().detach().cpu().reshape(-1)
        torch.testing.assert_close(
            state.to(torch.complex128), expected, rtol=0, atol=tolerance
        )
        error = max(error, float((state - expected).abs().max()))
    return {
        "status": "verified",
        "device": str(result.statevector().device),
        "precision": plan.precision,
        "qubits": program.circuit.n_wires,
        "input_bits": [bits, len(program.registers["y"])],
        "state_bytes": plan.state_bytes,
        "plan": plan.identity,
        "max_amplitude_error": error,
        "samples_ms": durations,
        "median_run_ms": median(durations),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", choices=DEVICES, action="append", default=["cpu"])
    parser.add_argument(
        "--precision", choices=("complex64", "complex128"), default="complex128"
    )
    parser.add_argument("--device", choices=DEVICES, action="append")
    parser.add_argument(
        "--large",
        action="store_true",
        help="Include a 22-qubit state with three x bits and one y bit.",
    )
    args = parser.parse_args()
    devices = tuple(dict.fromkeys([*(args.device or DEVICES), *args.require]))
    cases = {}
    for bits in ((1, 2, 3) if args.large else (1, 2)):
        program = synth.synthesize(
            polynomial,
            inputs={"x": synth.UInt(bits), "y": synth.UInt(1 if bits == 3 else bits)},
            input_state=synth.InputState.uniform(),
            max_qubits=22 if bits == 3 else 18,
        )
        cases[bits] = {
            device: probe(program, bits, device, args.precision) for device in devices
        }
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "python": platform.python_version(),
                "machine": platform.machine(),
                "threads": torch.get_num_threads(),
                "cases": cases,
            },
            indent=2,
        )
    )
    if any(
        row[d]["status"] != "verified" for row in cases.values() for d in args.require
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
