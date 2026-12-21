"""Compare serial and concurrent gesvd in native local MPS training."""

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
from flagquantum.simulation.mps.svd_streams import _workers


def _stamp() -> float:
    torch.cuda.synchronize()
    return time.perf_counter() * 1000


def _energy(p: torch.Tensor, cap: int) -> tuple[torch.Tensor, int, int]:
    layers, n, _ = p.shape
    c = fq.Circuit(n, device=p.device)
    for layer in range(layers):
        for i in range(n):
            c.ry(i, theta=p[layer, i, 0]).rz(i, theta=p[layer, i, 1])
        for i in range(layer % 2, n - 1, 2):
            c.cx(i, i + 1)
    state = run_mps(c, max_bond=cap, truncated_gradient="projected_stop_subspace")
    energy = state.expectation_z_zz_chain(
        z_coefficients=dict.fromkeys(range(n), 0.1),
        zz_coefficients=dict.fromkeys(range(n - 1), -1.0),
    ).mean()
    return (
        energy,
        max(state.bond_dims),
        sum(r.kept_rank < r.original_rank for r in state.truncation_records),
    )


def compare(
    n: int, cap: int, iterations: int, *, auto: bool = False
) -> dict[str, object]:
    torch.manual_seed(23)
    depth = cap.bit_length() + 1
    initial = 0.8 * torch.randn(depth, n, 2, device="cuda")
    names = ("baseline", "auto") if auto else ("serial", "streams")
    params = {k: torch.nn.Parameter(initial.clone()) for k in names}
    opts = {k: torch.optim.SGD([p], lr=0.01) for k, p in params.items()}
    os.environ.update(
        FQ_MPS_TRAINING_ROTATIONS="triton",
        FQ_MPS_SVD_PROJECTION="torch",
        FQ_MPS_TRAINING_Z_ZZ="1",
        FQ_MPS_SPATIAL_BUCKET="1",
        FQ_MPS_SVD_STATS="0",
    )
    if auto:
        for flag in (
            "FQ_MPS_TRAINING_ROTATIONS",
            "FQ_MPS_SVD_PROJECTION",
            "FQ_MPS_TRAINING_Z_ZZ",
            "FQ_MPS_SVD_STREAMS",
        ):
            os.environ.pop(flag, None)
    records = []
    for i in range(iterations + 1):
        losses = {}
        for name in names if i % 2 == 0 else names[::-1]:
            if auto:
                os.environ["FQ_MPS_AUTO"] = str(int(name == "auto"))
            else:
                os.environ["FQ_MPS_SVD_STREAMS"] = str(int(name == "streams"))
            p = params[name]
            opt = opts[name]
            before = _workers.cache_info()
            torch.cuda.reset_peak_memory_stats()
            t = _stamp()
            opt.zero_grad(set_to_none=True)
            loss, bond, truncations = _energy(p, cap)
            f = _stamp()
            loss.backward()
            b = _stamp()
            opt.step()
            end = _stamp()
            after = _workers.cache_info()
            tasks = after.hits + after.misses - before.hits - before.misses
            if bond != cap or not truncations or (tasks > 0) != (name == names[1]):
                raise RuntimeError(
                    f"Unexpected execution: {bond=}, {truncations=}, {tasks=}"
                )
            losses[name] = loss.detach()
            records.append(
                dict(
                    mode=name,
                    step=i,
                    energy=loss.item(),
                    max_bond=bond,
                    truncations=truncations,
                    worker_tasks=tasks,
                    forward_ms=f - t,
                    backward_ms=b - f,
                    total_ms=end - t,
                    allocated_bytes=torch.cuda.memory_allocated(),
                    peak_bytes=torch.cuda.max_memory_allocated(),
                )
            )
        for key, values in (
            ("loss", losses),
            ("grad", {k: p.grad for k, p in params.items()}),
            ("params", params),
        ):
            ref, actual = values[names[0]], values[names[1]]
            torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
            records[-1][key + "_max_abs_delta"] = (
                (actual.detach() - ref.detach()).abs().max().item()
            )
    return dict(
        benchmark="mps_large_bond_training",
        benchmark_evidence_class="local",
        non_release_evidence=True,
        release_gate_allowed=False,
        distribution_semantics="single_device_fast_path",
        device=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        n_wires=n,
        layers=depth,
        max_bond=cap,
        warmup=1,
        auto=auto,
        gradient="projected_stop_subspace",
        optimizer="SGD",
        lr=0.01,
        records=records,
        median_ms={
            k: statistics.median(
                r["total_ms"] for r in records if r["step"] and r["mode"] == k
            )
            for k in names
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-wires", type=int, default=256)
    parser.add_argument("--max-bond", type=int, choices=(32, 64, 128), default=32)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Compare baseline with opt-in A800 automatic routing",
    )
    args = parser.parse_args()
    if args.n_wires < 32 or args.iterations < 1:
        parser.error("Expected at least 32 wires and a positive iteration count")
    print(
        json.dumps(
            compare(args.n_wires, args.max_bond, args.iterations, auto=args.auto)
        )
    )
