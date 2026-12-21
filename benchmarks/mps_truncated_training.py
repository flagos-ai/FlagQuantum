"""Single-device projected MPS gradients at matched inputs, with SGD updates."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flagquantum as fq
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.svd_dispatch import _projection_launcher


def _stamp() -> float:
    torch.cuda.synchronize()
    return time.perf_counter() * 1000


def _energy(p: torch.Tensor, cap: int) -> tuple[torch.Tensor, int]:
    depth, n, _ = p.shape
    circuit = fq.Circuit(n, device=p.device)
    for layer in range(depth):
        for i in range(n):
            circuit.ry(i, theta=p[layer, i, 0]).rz(i, theta=p[layer, i, 1])
        for i in range(layer % 2, n - 1, 2):
            circuit.cx(i, i + 1)
    state = run_mps(circuit, max_bond=cap, truncated_gradient="projected_stop_subspace")
    count = sum(r.kept_rank < r.original_rank for r in state.truncation_records)
    energy = state.expectation_z_zz_chain(
        z_coefficients=dict.fromkeys(range(n), 0.1),
        zz_coefficients=dict.fromkeys(range(n - 1), -1.0),
    ).mean()
    return energy, count


def _benchmark(n: int, depth: int, cap: int, iterations: int) -> dict[str, object]:
    torch.manual_seed(23)
    start = 0.8 * torch.randn(depth, n, 2, device="cuda")
    modes = ["baseline", "batched", "triton"]
    records = []
    for step in range(iterations + 1):
        results = {}
        for mode in modes[step % 3 :] + modes[: step % 3]:
            os.environ["FQ_MPS_SVD_PROJECTION"] = {
                "baseline": "off",
                "batched": "torch",
                "triton": "triton",
            }[mode]
            os.environ["FQ_MPS_TRAINING_ROTATIONS"] = (
                "off" if mode == "baseline" else "triton"
            )
            os.environ["FQ_MPS_TRAINING_Z_ZZ"] = "0" if mode == "baseline" else "1"
            param = torch.nn.Parameter(start.clone())
            opt = torch.optim.SGD([param], lr=0.01)
            before = _projection_launcher.cache_info()
            t = _stamp()
            opt.zero_grad(set_to_none=True)
            loss, count = _energy(param, cap)
            f = _stamp()
            loss.backward()
            b = _stamp()
            opt.step()
            end = _stamp()
            after = _projection_launcher.cache_info()
            calls = after.hits + after.misses - before.hits - before.misses
            if not count or (calls > 0) != (mode == "triton"):
                raise RuntimeError(
                    "Expected active truncation and matching projection dispatch"
                )
            results[mode] = (
                param.detach(),
                param.grad,
                loss.detach(),
                count,
                calls,
                f - t,
                b - f,
                end - t,
            )
        start, ref_grad, ref_loss, ref_count = results["baseline"][:4]
        for name, (
            params,
            grad,
            value,
            count,
            calls,
            forward,
            backward,
            total,
        ) in results.items():
            if count != ref_count:
                raise RuntimeError("Truncation counts differ")
            for actual, expected in (
                (value, ref_loss),
                (grad, ref_grad),
                (params, start),
            ):
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            records.append(
                dict(
                    mode=name,
                    step=step,
                    truncations=count,
                    triton_projections=calls,
                    loss=value.item(),
                    loss_delta=abs((value - ref_loss).item()),
                    grad_delta=(grad - ref_grad).abs().max().item(),
                    update_delta=(params - start).abs().max().item(),
                    forward_ms=forward,
                    backward_ms=backward,
                    total_ms=total,
                )
            )
    return dict(
        benchmark="mps_truncated_training",
        benchmark_evidence_class="local",
        non_release_evidence=True,
        release_gate_allowed=False,
        distribution_semantics="single_device_fast_path",
        device=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        n_wires=n,
        layers=depth,
        max_bond=cap,
        cutoff=0.0,
        gradient="projected_stop_subspace",
        optimizer="SGD",
        lr=0.01,
        warmup=1,
        matched_inputs=True,
        records=records,
        medians={
            name: {
                key: statistics.median(
                    r[key] for r in records if r["step"] and r["mode"] == name
                )
                for key in ("forward_ms", "backward_ms", "total_ms")
            }
            for name in modes
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-wires", type=int, default=32)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--max-bond", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    if min(args.iterations, args.layers, args.n_wires, args.max_bond) < 1:
        parser.error("Expected positive dimensions and iterations")
    print(
        json.dumps(
            _benchmark(args.n_wires, args.layers, args.max_bond, args.iterations)
        )
    )
