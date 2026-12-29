"""Profile the same pair split as MPSState, including validation and truncation."""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from benchmarks.src.flagquantum_benchmarks.contract import write_json_atomic
from flagquantum.simulation.mps.factorization import (
    _split_pair_matrix,
    mps_svd_fallback_stats,
)
from flagquantum.simulation.mps.models import MPSConfig


@torch.no_grad()
def measure(matrix: torch.Tensor, config: MPSConfig, repeats: int) -> dict[str, object]:
    _, m, n = matrix.shape

    def sync() -> None:
        if matrix.is_cuda:
            torch.cuda.synchronize(matrix.device)

    times = []
    peak = 0
    before = mps_svd_fallback_stats().copy()
    for i in range(repeats + 1):
        sync()
        if matrix.is_cuda:
            torch.cuda.reset_peak_memory_stats(matrix.device)
            baseline = torch.cuda.memory_allocated(matrix.device)
        start = time.perf_counter()
        left, right, info = _split_pair_matrix(
            matrix, left_dim=m // 2, right_dim=n // 2, config=config
        )
        sync()
        if i:
            times.append((time.perf_counter() - start) * 1000)
            if matrix.is_cuda:
                peak = max(
                    peak, torch.cuda.max_memory_allocated(matrix.device) - baseline
                )
        if i != repeats:
            del left, right

    after = mps_svd_fallback_stats()
    rank = info["rank"]
    q = left.reshape(m, rank)
    residual = matrix[0] - q @ right.reshape(rank, n)
    identity = torch.eye(rank, device=q.device, dtype=q.dtype)
    return dict(
        rows=m,
        columns=n,
        driver=config.svd_driver,
        method=info["method"],
        median_ms=statistics.median(times),
        peak_extra_bytes=peak if matrix.is_cuda else None,
        rank=rank,
        discarded_weight=info["discarded_weight"],
        squared_error=float(torch.linalg.vector_norm(residual).square()),
        orthogonality_error=float(torch.linalg.vector_norm(q.mH @ q - identity)),
        fallbacks={key: value - before[key] for key, value in after.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--precision", choices=("complex64", "complex128"), default="complex128"
    )
    parser.add_argument("--bonds", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1715)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.bonds) < 1:
        parser.error("repeats and bonds must be positive")
    torch.manual_seed(args.seed)
    rows = []
    drivers = ("gesvd", "gesvdj") if args.device == "cuda" else (None,)
    for bond in args.bonds:
        width = 2 * bond
        matrix = torch.randn(
            1, width, width, device=args.device, dtype=getattr(torch, args.precision)
        )
        matrix /= torch.linalg.vector_norm(matrix)
        for driver in drivers:
            config = MPSConfig(max_bond=bond, cutoff=1e-12, svd_driver=driver)
            row = measure(matrix, config, args.repeats)
            print(json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
    write_json_atomic(
        args.output,
        dict(
            runner="benchmark_mps_svd",
            schema="flagquantum.mps_svd.v1",
            device=args.device,
            hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
            torch_version=str(torch.__version__),
            seed=args.seed,
            precision=args.precision,
            warmup=1,
            repeats=args.repeats,
            cutoff=1e-12,
            distribution_semantics="single_device_fast_path",
            scalability_claim_allowed=False,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
