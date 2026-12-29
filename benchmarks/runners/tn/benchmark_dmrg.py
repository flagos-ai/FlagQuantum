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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("tfim", "heisenberg"), default="tfim")
    parser.add_argument(
        "--svd-driver", choices=("gesvd", "gram_eigh_fp64"), default="gesvd"
    )
    parser.add_argument("--sites", type=int, default=8)
    parser.add_argument("--bond", type=int, default=16)
    parser.add_argument("--sweeps", type=int, default=6)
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
    if args.exact and args.sites > 10:
        parser.error("--exact is limited to ten sites")
    h = (
        transverse_field_ising(args.sites, field=0.7)
        if args.model == "tfim"
        else heisenberg_chain_hamiltonian(args.sites)
    )
    single = args.precision == "complex64"
    start = time.perf_counter()
    result = fq.experimental.simulation.run_dmrg(
        h,
        n_qubits=args.sites,
        max_bond=args.bond,
        max_sweeps=args.sweeps,
        max_iterations=args.iterations,
        seed=args.seed,
        svd_driver=args.svd_driver,
        device=args.device,
        dtype=torch.complex64 if single else torch.complex128,
        cutoff=1e-6 if single else 1e-12,
        tolerance=1e-5 if single else 1e-8,
        local_tolerance=1e-5 if single else 1e-10,
    )
    seconds = time.perf_counter() - start
    payload = dict(
        runner="benchmark_dmrg",
        schema="flagquantum.dmrg_benchmark.v1",
        model=args.model,
        torch_version=str(torch.__version__),
        hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        elapsed_seconds=seconds,
        **result.to_dict(),
    )
    if args.exact:
        reference = h.ground_energy().item()
        payload.update(
            reference_energy=reference, absolute_error=abs(result.energy - reference)
        )
    write_json_atomic(args.output, payload)
    print(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    main()
