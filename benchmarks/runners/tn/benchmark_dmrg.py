"""Run finite-chain DMRG and optionally compare against a small dense reference."""

from __future__ import annotations

import argparse
import json
import time

import torch

import flagquantum as fq
from benchmarks.src.flagquantum_benchmarks.contract import write_json_atomic
from flagquantum.algorithms.many_body.spin import (
    heisenberg_chain_hamiltonian,
    transverse_field_ising,
)
from flagquantum.simulation.mps.state import MPSState


def _initial_state(
    n: int, bond: int, device: str, dtype: torch.dtype, seed: int
) -> MPSState:
    """Build independent isometries with the requested middle bond."""
    if n < 2 or n % 2 or bond < 1 or (bond - 1).bit_length() > n // 2:
        raise ValueError("Use an even chain supporting the requested initial bond.")
    generator = torch.Generator(device=device).manual_seed(seed)
    sites = []
    for i in range(n):
        a = min(2 ** min(i, n - i), bond)
        d = min(2 ** min(i + 1, n - i - 1), bond)
        shape = (2 * a, d) if i < n // 2 else (2 * d, a)
        matrix = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        q = torch.linalg.qr(matrix, mode="reduced").Q
        sites.append(
            q.reshape(1, a, 2, d)
            if i < n // 2
            else q.reshape(1, d, 2, a).transpose(1, 3)
        )
    sites[n // 2] = sites[n // 2] / bond**0.5
    return MPSState(sites)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("tfim", "heisenberg"), default="tfim")
    parser.add_argument(
        "--svd-driver", choices=("gesvd", "gram_eigh_fp64", "auto"), default="gesvd"
    )
    parser.add_argument("--sites", type=int, default=8)
    parser.add_argument("--bond", type=int, default=16)
    parser.add_argument("--initial-bond", type=int)
    parser.add_argument(
        "--particles", type=int, help="Fix the number of computational-basis ones."
    )
    parser.add_argument("--initial-seed", type=int, default=143)
    parser.add_argument("--cutoff", type=float)
    parser.add_argument("--sweeps", type=int, default=6)
    parser.add_argument("--krylov-dim", type=int)
    parser.add_argument(
        "--solver", choices=("lanczos", "thick_restart", "davidson"), default="lanczos"
    )
    parser.add_argument("--local-tolerance", type=float)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--iterations", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument(
        "--precision", choices=("complex64", "complex128"), default="complex128"
    )
    parser.add_argument(
        "--exact",
        action="store_true",
        help="Run a separate CPU diagonalization for at most ten sites.",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.particles is not None:
        if args.model != "heisenberg":
            parser.error("Use --model heisenberg for a number-conserving benchmark.")
        if args.initial_bond is not None:
            parser.error("--initial-bond prepares a dense MPS without charge labels.")
    if args.exact and args.sites > 10:
        parser.error("--exact is limited to ten sites")
    h = (
        transverse_field_ising(args.sites, field=0.7)
        if args.model == "tfim"
        else heisenberg_chain_hamiltonian(args.sites)
    )
    single = args.precision == "complex64"
    dtype = torch.complex64 if single else torch.complex128
    initial: str | MPSState = "random"
    if args.initial_bond is not None:
        if args.initial_bond > args.bond:
            parser.error("--initial-bond exceeds --bond")
        initial = _initial_state(
            args.sites, args.initial_bond, args.device, dtype, args.initial_seed
        )
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = fq.experimental.simulation.run_dmrg(
        h,
        n_qubits=args.sites,
        max_bond=args.bond,
        n_particles=args.particles,
        max_sweeps=args.sweeps,
        max_iterations=args.iterations,
        krylov_dim=args.krylov_dim,
        solver=args.solver,
        adaptive=args.adaptive,
        seed=args.seed,
        svd_driver=args.svd_driver,
        device=args.device,
        initial_state=initial,
        dtype=dtype,
        cutoff=args.cutoff if args.cutoff is not None else (1e-6 if single else 1e-12),
        tolerance=1e-5 if single else 1e-8,
        local_tolerance=(
            args.local_tolerance
            if args.local_tolerance is not None
            else (1e-5 if single else 1e-10)
        ),
    )
    if args.device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    payload = dict(
        runner="benchmark_dmrg",
        schema="flagquantum.dmrg_benchmark.v1",
        model=args.model,
        torch_version=str(torch.__version__),
        hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        elapsed_seconds=seconds,
        initial_bond=args.initial_bond,
        initial_seed=args.initial_seed if args.initial_bond is not None else None,
        peak_allocated_bytes=(
            torch.cuda.max_memory_allocated() if args.device == "cuda" else None
        ),
        **result.to_dict(),
    )
    if args.exact:
        if args.particles is None:
            reference = h.ground_energy().item()
        else:
            indices = [
                i for i in range(1 << args.sites) if i.bit_count() == args.particles
            ]
            sector = h.matrix()[indices][:, indices]
            reference = torch.linalg.eigvalsh(sector)[0].item()
            payload.update(reference_dimension=len(indices))
        payload.update(
            reference_energy=reference, absolute_error=abs(result.energy - reference)
        )
    write_json_atomic(args.output, payload)
    print(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    main()
