"""End-to-end MPS VQE: exact local Adam steps with trainable Triton rotations."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import flagquantum as fq  # noqa: E402
from flagquantum.algorithms.many_body.spin import zz_chain_hamiltonian  # noqa: E402
from flagquantum.simulation.mps.training_rotations import _training_launcher  # noqa: E402


def _build_module(
    initial: torch.Tensor,
    *,
    n_wires: int,
    layers: int,
    batch_size: int,
) -> fq.Module:
    def ansatz(parameters: torch.Tensor) -> fq.Circuit:
        circuit = fq.Circuit(n_wires, bsz=batch_size, device=parameters.device)
        for layer in range(layers):
            for wire in range(n_wires):
                circuit.ry(wire, theta=parameters[:, layer, wire, 0])
                circuit.rz(wire, theta=parameters[:, layer, wire, 1])
            parity = layer % 2
            for wire in range(parity, n_wires - 1, 2):
                circuit.cx(wire, wire + 1)
        return circuit

    return fq.Module(
        ansatz,
        tuple(initial.shape),
        init=initial.detach().clone(),
        device=initial.device,
        hamiltonian=zz_chain_hamiltonian(n_wires, coupling=-1.0, field=0.1),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend="pytorch", method="mps"),
            observable="hamiltonian",
        ),
    )


def _select(backend: str) -> None:
    os.environ["FQ_MPS_TRAINING_ROTATIONS"] = "triton" if backend == "triton" else "off"
    os.environ["FQ_MPS_TRAINING_Z_ZZ"] = "1" if backend == "triton" else "0"


def _step(module: fq.Module, optimizer: torch.optim.Optimizer) -> tuple[float, float]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss = module().mean()
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000, float(loss.detach())


def _run(args: argparse.Namespace) -> dict[str, object]:
    torch.manual_seed(23)
    initial = 0.3 * torch.randn(
        args.batch_size, args.layers, args.n_wires, 2, device="cuda"
    )
    selected = ("eager", "triton") if args.backend == "both" else (args.backend,)
    modules = {
        name: _build_module(
            initial,
            n_wires=args.n_wires,
            layers=args.layers,
            batch_size=args.batch_size,
        )
        for name in selected
    }
    optimizers = {
        name: torch.optim.Adam(module.parameters(), lr=args.learning_rate)
        for name, module in modules.items()
    }
    for name, module in modules.items():
        _select(name)
        result = module.execute()
        if (
            result.runtime["executor"] != "pytorch_native_mps"
            or result.runtime["truncation_steps"]
        ):
            raise RuntimeError("Expected exact native MPS execution")
        torch.testing.assert_close(result.value, module())
        del result

    timings: dict[str, list[float]] = {name: [] for name in selected}
    energies: dict[str, list[float]] = {name: [] for name in selected}
    deltas = []
    before = _training_launcher.cache_info()
    for i in range(args.iterations + args.warmup):
        for name in selected if i % 2 == 0 else selected[::-1]:
            _select(name)
            duration, energy = _step(modules[name], optimizers[name])
            if i >= args.warmup:
                timings[name].append(duration)
            energies[name].append(energy)
        if args.backend == "both":
            ref, actual = (next(modules[name].parameters()) for name in selected)
            if ref.grad is None or actual.grad is None:
                raise RuntimeError("Missing VQE parameter gradient")
            delta = {
                "step": i + 1,
                "energy": abs(energies["eager"][-1] - energies["triton"][-1]),
                "gradient": (actual.grad - ref.grad).abs().max().item(),
                "parameter": (actual.detach() - ref.detach()).abs().max().item(),
            }
            deltas.append(delta)
            torch.testing.assert_close(actual.grad, ref.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                energies["triton"][-1], energies["eager"][-1], atol=1e-5, rtol=1e-5
            )
    after = _training_launcher.cache_info()
    calls = after.hits + after.misses - before.hits - before.misses
    if calls != (args.iterations + args.warmup if "triton" in selected else 0):
        raise RuntimeError("Unexpected number of Triton rotation dispatches")
    medians = {k: statistics.median(v) for k, v in timings.items()}
    return {
        "benchmark": "flagquantum_mps_vqe_triton_runtime",
        "benchmark_evidence_class": "local",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "distribution_semantics": "single_device_fast_path",
        "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "executor": "pytorch_native_mps",
        "task": "end_to_end_mps_vqe_training",
        "n_wires": args.n_wires,
        "layers": args.layers,
        "batch_size": args.batch_size,
        "max_bond": None,
        "cutoff": 0.0,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "learning_rate": args.learning_rate,
        "hamiltonian": "-sum ZZ + 0.1 sum Z",
        "triton_rotation_dispatches": calls,
        "energies_including_warmup": energies,
        "absolute_deltas": deltas,
        "step_ms": timings,
        "median_ms": medians,
        "speedup_eager_over_triton": medians["eager"] / medians["triton"]
        if args.backend == "both"
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-wires", type=int, default=8)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument(
        "--backend", choices=("triton", "eager", "both"), default="both"
    )
    parser.add_argument("--json-output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if (
        min(args.iterations, args.batch_size, args.layers) < 1
        or args.n_wires < 2
        or args.warmup < 0
    ):
        parser.error(
            "Expected positive dimensions and iterations, at least two wires and nonnegative warmup"
        )
    payload = _run(args)
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
