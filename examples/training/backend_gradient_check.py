"""Verify one identical analytic training workload across explicit execution routes."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import time
from typing import Any

import torch

import flagquantum as fq

_ENGINES = {
    "torch": "pytorch_statevector",
    "jax": "jax_statevector",
    "triton": "triton_cuda_statevector",
}


def check(backend: str, device: str, *, repeats: int = 3) -> dict[str, Any]:
    """Return measured values, derivatives, route evidence and wall-clock observations."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if (
        backend not in _ENGINES
        or device not in ("cpu", "cuda")
        or (backend == "triton" and device != "cuda")
    ):
        raise ValueError("unsupported backend and device pair")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    options = fq.ExecutionOptions(
        backend=backend,
        device=device,
        method="statevector",
        precision="complex64",
        allow_backend_fallback=False,
    )
    a, b = 0.32, -0.47
    expected = [
        math.cos(a) * math.cos(b),
        -math.sin(a) * math.cos(b),
        -math.cos(a) * math.sin(b),
    ]
    readings = []
    for _ in range(2 + repeats):
        start = time.perf_counter()
        # The JAX and Triton bridges consume CPU scalar parameters.
        angles = torch.tensor(
            [a, b],
            device=device if backend == "torch" else "cpu",
            dtype=torch.float32,
            requires_grad=True,
        )
        c = fq.Circuit(2, dtype=torch.complex64, device=angles.device)
        c.ry(0, angles[0]).cx(0, 1).ry(1, angles[1])
        result = fq.run(c, options=options, outputs=fq.expectation(fq.Z(1)))
        value = result.expectation().reshape(())
        (gradient,) = torch.autograd.grad(value, angles)
        actual = [value.detach().item(), *gradient.detach().cpu().tolist()]
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        engine = result.runtime.get("simulation_engine")
        reported = str(result.runtime.get("device"))
        if engine != _ENGINES[backend] or reported.split(":")[0] != device:
            raise RuntimeError(f"unexpected execution route: {engine} on {reported}")
        if not all(
            math.isclose(x, y, abs_tol=2e-6, rel_tol=2e-5)
            for x, y in zip(actual, expected, strict=True)
        ):
            raise RuntimeError(f"numerical mismatch: {actual} versus {expected}")
        readings.append({"seconds": elapsed, "value_and_gradient": actual})

    return {
        "backend": backend,
        "device": reported,
        "engine": engine,
        "precision": "complex64",
        "batch_size": 1,
        "method": "statevector",
        "gradient_method": "torch.autograd.grad",
        "qubits": 2,
        "parameters": [a, b],
        "seed": None,
        "shots": None,
        "reference": expected,
        "first_call": readings[0],
        "warmup": readings[1],
        "repetitions": readings[2:],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "flagquantum": fq.__version__,
        "backend_version": importlib.metadata.version(backend),
        "hardware": (
            torch.cuda.get_device_name() if device == "cuda" else platform.machine()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=tuple(_ENGINES), default="torch")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(
        json.dumps(
            check(args.backend, args.device, repeats=args.repeats),
            indent=2,
            allow_nan=False,
        )
    )
