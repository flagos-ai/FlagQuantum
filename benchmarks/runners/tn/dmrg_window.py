"""Measure a single central TFIM window at a specified external bond size."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from functools import partial
from typing import TypeVar

import torch

from benchmarks.runners.tn.mps_effective import _chain
from benchmarks.src.flagquantum_benchmarks.contract import write_json_atomic
from flagquantum.simulation.mps.dmrg import _solve_window, _split_driver
from flagquantum.simulation.mps.factorization import _split_pair_matrix
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.mpo import MPOEnvironment, _advance
from flagquantum.simulation.numerics.matrix_free.lanczos import (
    validate_krylov_dim,
)

_T = TypeVar("_T")


@torch.no_grad()
def measure(
    bond: int,
    iterations: int,
    krylov_dim: int | None,
    driver: str,
    device: str,
    seed: int,
    solver: str = "lanczos",
    local_tolerance: float = 1e-5,
) -> dict[str, object]:
    """Time synchronized stages, with allocations measured above live inputs."""
    if bond < 2 or iterations < 1:
        raise ValueError("Expected a bond of at least two and positive iterations.")
    validate_krylov_dim(krylov_dim)
    if driver == "gram_eigh_fp64" and device != "cuda":
        raise ValueError("Gram window measurements require CUDA.")
    torch.manual_seed(seed)
    like = torch.empty((), device=device, dtype=torch.complex64)
    stages: dict[str, dict[str, float | int | None]] = {}

    def timed(name: str, fn: Callable[[], _T]) -> _T:
        if like.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        start = time.perf_counter()
        value = fn()
        if like.is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() if like.is_cuda else None
        stages[name] = dict(
            seconds=elapsed,
            peak_bytes=peak,
            extra_bytes=peak - base if peak is not None else None,
        )
        return value

    i = (bond - 1).bit_length()
    n = 2 * i + 2
    chain = _chain(n, bond, like)
    env = MPOEnvironment(
        chain.sites, tuple(t.to(torch.complex128) for t in chain.cores)
    )
    left, _ = timed("environments", lambda: env.outside(i, i + 2))
    site = env.sites[i].to(torch.complex128)
    core = env.cores[i]
    advanced = timed("update", partial(_advance, left, site, core))
    del advanced, site
    theta = torch.einsum("apc,cqd->apqd", env.sites[i][0], env.sites[i + 1][0])
    if theta.shape != (bond, 2, 2, bond):
        raise RuntimeError("The requested external dimensions were not reached.")
    theta = theta / theta.norm()
    pair = timed(
        solver,
        partial(
            _solve_window,
            env,
            i,
            theta,
            max_iterations=iterations,
            krylov_dim=krylov_dim,
            tolerance=local_tolerance,
            solver=solver,
        ),
    )
    hardware = torch.cuda.get_device_name() if like.is_cuda else "cpu"
    resolved = (
        _split_driver(hardware, like.dtype, 2 * bond, 2 * bond)
        if driver == "auto"
        else driver
    )
    matrix = pair.vector.reshape(1, 2 * bond, 2 * bond)
    config = MPSConfig(max_bond=bond, cutoff=0.0, svd_driver=resolved)
    u, v, info = timed(
        "split",
        lambda: _split_pair_matrix(
            matrix, left_dim=bond, right_dim=bond, config=config
        ),
    )
    u = u.reshape(2 * bond, -1).to(torch.complex128)
    v = v.reshape(-1, 2 * bond).to(torch.complex128)
    weight = float((u @ v - matrix[0]).norm().square())
    orth = float(
        (u.mH @ u - torch.eye(u.shape[1], device=device)).norm() / u.shape[1] ** 0.5
    )
    return dict(
        runner="dmrg_window",
        schema="flagquantum.dmrg_window.v1",
        device=device,
        hardware=torch.cuda.get_device_name() if like.is_cuda else "cpu",
        torch_version=str(torch.__version__),
        distribution_semantics="single_device_fast_path",
        scalability_claim_allowed=False,
        model="tfim",
        precision="complex64",
        local_tolerance=local_tolerance,
        solver=solver,
        sites=n,
        seed=seed,
        shape=list(theta.shape),
        max_iterations=iterations,
        krylov_dim=krylov_dim,
        iterations=pair.iterations,
        residual=pair.residual,
        converged=pair.converged,
        requested_driver=driver,
        split=info,
        reconstruction_weight=weight,
        orthogonality_error=orth,
        stages=stages,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bond", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--krylov-dim", type=int)
    parser.add_argument(
        "--solver", choices=("lanczos", "thick_restart", "davidson"), default="lanczos"
    )
    parser.add_argument("--local-tolerance", type=float)
    parser.add_argument(
        "--svd-driver", choices=("gesvd", "gram_eigh_fp64", "auto"), default="gesvd"
    )
    parser.add_argument("--seed", type=int, default=143)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = measure(
        args.bond,
        args.iterations,
        args.krylov_dim,
        args.svd_driver,
        args.device,
        args.seed,
        args.solver,
        args.local_tolerance if args.local_tolerance is not None else 1e-5,
    )
    write_json_atomic(args.output, result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
