"""Single-device, fixed-shape TFIM microbenchmarks. Run as a module from source."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable

import torch

from benchmarks.src.flagquantum_benchmarks.contract import write_json_atomic
from flagquantum.simulation.mps.effective import effective_hamiltonian
from flagquantum.simulation.mps.mpo import MPOEnvironment, local_mpo
from flagquantum.simulation.numerics.matrix_free.lanczos import (
    RitzPair,
    lowest_ritz_pair,
)


def _chain(n: int, bond: int, like: torch.Tensor) -> MPOEnvironment:
    # Reuse a canonical isometry at repeated shapes to isolate contraction
    # costs. This synthetic chain is not a memory estimate for a DMRG run.
    half: list[torch.Tensor] = []
    dim = 1
    for _ in range(n // 2):
        target = min(2 * dim, bond)
        if dim == target and half and half[-1].shape[1] == dim:
            half.append(half[-1])
        else:
            matrix = like.new_empty((2 * dim, target)).normal_()
            q, _ = torch.linalg.qr(matrix, mode="reduced")
            half.append(q.reshape(1, dim, 2, target))
        dim = target
    sites = half + [t.transpose(1, 3) for t in reversed(half)]
    terms = [(-0.7, ((i, "x"),)) for i in range(n)]
    cores, _ = local_mpo(
        terms + [(-1.0, ((i, "z"), (i + 1, "z"))) for i in range(n - 1)], n, like
    )
    return MPOEnvironment(sites, cores)


@torch.no_grad()
def measure(
    n: int, bond: int, like: torch.Tensor, repeats: int, iterations: int
) -> dict[str, object]:
    if n < 4 or n % 2 or bond < 1 or (bond - 1).bit_length() > n // 2 - 1:
        raise ValueError("Use an even chain capable of supporting both external bonds.")
    if like.is_cuda:
        torch.cuda.reset_peak_memory_stats(like.device)
    env = _chain(n, bond, like)
    i = n // 2 - 1
    one = effective_hamiltonian(env, i, 1)
    two = effective_hamiltonian(env, i, 2)
    theta = like.new_empty((bond, 2, 2, bond)).normal_()
    theta /= torch.linalg.vector_norm(theta)
    matrix = theta.reshape(2 * bond, 2 * bond)

    def update() -> None:
        env.invalidate(i, i + 1)
        env.outside(i + 1, i + 2)

    pair: RitzPair

    def solve() -> None:
        nonlocal pair
        pair = lowest_ritz_pair(two, theta, max_iterations=iterations, tolerance=1e-6)

    def sync() -> None:
        if like.is_cuda:
            torch.cuda.synchronize(like.device)

    def median_ms(fn: Callable[[], object]) -> float:
        fn()
        sync()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            sync()
            samples.append(1000 * (time.perf_counter() - start))
        return statistics.median(samples)

    timings = {
        "environment_update": median_ms(update),
        "one_site": median_ms(lambda: one(theta[:, :, 0, :])),
        "two_site": median_ms(lambda: two(theta)),
        "qr": median_ms(lambda: torch.linalg.qr(matrix)),
        "svd": median_ms(lambda: torch.linalg.svd(matrix, full_matrices=False)),
        "lanczos": median_ms(solve),
    }
    assert pair is not None
    return dict(
        sites=n,
        bond=bond,
        dtype=str(like.dtype),
        median_ms=timings,
        iterations=pair.iterations,
        residual=pair.residual,
        converged=pair.converged,
        peak_allocated_bytes=(
            torch.cuda.max_memory_allocated(like.device) if like.is_cuda else None
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sites", nargs="+", type=int, default=[32])
    parser.add_argument("--bonds", nargs="+", type=int, default=[32, 64])
    parser.add_argument(
        "--precision",
        choices=("complex64", "complex128"),
        nargs="+",
        default=["complex128"],
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1715)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if min(args.repeats, args.iterations) < 1:
        parser.error("repeats and iterations must be positive")
    torch.manual_seed(args.seed)
    rows = []
    for dtype in args.precision:
        like = torch.empty((), device=args.device, dtype=getattr(torch, dtype))
        for n in args.sites:
            for bond in args.bonds:
                row = measure(n, bond, like, args.repeats, args.iterations)
                rows.append(row)
                print(json.dumps(row), flush=True)
    write_json_atomic(
        args.output,
        dict(
            runner="mps_effective",
            schema="flagquantum.mps_effective.v1",
            device=args.device,
            hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
            torch_version=str(torch.__version__),
            threads=torch.get_num_threads(),
            seed=args.seed,
            warmup=1,
            repeats=args.repeats,
            max_iterations=args.iterations,
            distribution_semantics="single_device_fast_path",
            scalability_claim_allowed=False,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
