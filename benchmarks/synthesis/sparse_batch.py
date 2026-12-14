"""Paired warm CUDA probe. Only the mask kernel switch changes between samples."""

import json
import math
import os
from importlib.util import find_spec
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import torch

from benchmarks.synthesis.interference import build
from flagquantum.simulation.statevector.reversible_support import apply_network


def check_kernel() -> None:
    masks = [(0, 1 << 49), (1 << 49, 2), (3, 1 << 48), (1, 4), (6, 1 << 47)] * 23
    for n in (1, 63, 64, 65, 4096, 65536):
        cpu = torch.arange(n, dtype=torch.int64)
        expected = apply_network(cpu.clone(), masks)
        for switch in ("0", "1"):
            with patch.dict(os.environ, FLAGQUANTUM_SPARSE_TRITON=switch):
                actual = apply_network(cpu.cuda(), masks)
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def measure(x: int, y: int) -> dict[str, object]:
    program = build(x, y, 0.73).to_device("cuda")
    samples: dict[str, list[float]] = {"0": [], "1": []}
    # The parity phase and final pair of Hadamards leave only equal high bits.
    reference: dict[tuple[int, ...], float] = {}
    for high, factor in enumerate((math.cos(0.73 / 2), math.sin(0.73 / 2))):
        weight = factor**2 / (1 << (x + y - 2))
        for a in range(high << (x - 1), (high + 1) << (x - 1)):
            for b in range(high << (y - 1), (high + 1) << (y - 1)):
                key = (a * a + b,)
                reference[key] = reference.get(key, 0.0) + weight
    for trial in range(7):
        for switch in ("01" if trial % 2 == 0 else "10"):
            with patch.dict(os.environ, FLAGQUANTUM_SPARSE_TRITON=switch):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                observed = program.auto_probabilities(registers=("result",))
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns() - start) / 1e6
            if observed.keys() != reference.keys() or any(
                not math.isclose(observed[k], reference[k], rel_tol=0, abs_tol=1e-12)
                for k in observed
            ):
                raise ValueError("marginal mismatch")
            if trial:
                samples[switch].append(elapsed)
    return {
        "width": program.circuit.n_wires,
        "plan": program.execution.identity,
        "keys": len(observed),
        "path": observed.diagnostics["execution_path"],
        "samples_ms": samples,
        "median_ms": {k: median(v) for k, v in samples.items()},
    }


def main() -> None:
    if not torch.cuda.is_available() or find_spec("triton") is None:
        raise RuntimeError("CUDA and Triton required for paired probe")
    check_kernel()
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "cases": [measure(5, 5), measure(6, 7)],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
