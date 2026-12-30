"""Measure a half-filled Heisenberg window with full external charge spaces."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from functools import partial
from typing import TypeVar

import torch

from benchmarks.src.flagquantum_benchmarks.contract import write_json_atomic
from flagquantum.algorithms.many_body.spin import heisenberg_chain_hamiltonian
from flagquantum.simulation.mps import u1, u1_mpo
from flagquantum.simulation.mps.dmrg import _coefficient, run_dmrg
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.numerics.matrix_free.lanczos import lowest_ritz_pair

_T = TypeVar("_T")


def _initial_state(
    bond: int, device: str, dtype: torch.dtype, *, centered: bool = False
) -> u1.U1State:
    """Pair complementary charge spaces across a central 01."""
    if bond < 2 or bond & (bond - 1):
        raise ValueError("Expected a power-of-two bond of at least two.")

    def basis_matrix(d: int, scale: float = 1.0) -> torch.Tensor:
        if dtype != torch.float64:
            return torch.eye(d, device=device, dtype=dtype)
        # Paired reversal matrices cancel across the central bond. Sliding
        # views over a single impulse store a d-by-d reversal in 2*d-1 values.
        impulse = torch.zeros(2 * d - 1, device=device, dtype=dtype)
        impulse[d - 1] = scale
        return impulse.unfold(0, d, 1)

    depth = bond.bit_length() - 1
    particles = depth + 1
    half = [{q: math.comb(i, q) for q in range(i + 1)} for i in range(depth + 1)]
    left: list[u1.Site] = []
    right: list[u1.Site] = []
    for i in range(depth):
        first: u1.Site = {}
        last: u1.Site = {}
        for q, d in half[i + 1].items():
            basis = basis_matrix(d)
            scaled = (
                basis_matrix(d, 1 / math.sqrt(2)) if dtype == torch.float64 else None
            )
            start = 0
            for bit in (0, 1):
                width = half[i].get(q - bit, 0)
                if width:
                    # Alternate the reversed leg so adjacent permutations
                    # cancel on every internal bond, including unequal sectors.
                    offset = (
                        d - start - width if dtype == torch.float64 and i % 2 else start
                    )
                    block = basis[offset : offset + width]
                    if centered:
                        first[q - bit, bit] = block
                    elif scaled is not None:
                        first[q - bit, bit] = scaled[offset : offset + width]
                    else:
                        first[q - bit, bit] = block / math.sqrt(2)
                    last[particles - q, bit] = block.T
                    start += width
        left.append(first)
        right.append(last)
    center = {(q, 0): basis_matrix(d) for q, d in half[-1].items()}
    partner = {
        (q, 1): x if dtype == torch.float64 else x.clone()
        for (q, _), x in center.items()
    }
    if centered:
        center = {key: t / math.sqrt(bond) for key, t in center.items()}
    bonds = (
        half
        + [half[-1].copy()]
        + [{particles - q: d for q, d in b.items()} for b in reversed(half)]
    )
    return u1.U1State(
        left + [center, partner] + right[::-1],
        bonds,
        particles,
        MPSConfig(max_bond=bond, cutoff=0.0),
    )


@torch.no_grad()
def measure(
    bond: int,
    device: str,
    iterations: int = 8,
    seed: int = 143,
    dtype: torch.dtype = torch.complex128,
    driver: str = "gesvd",
) -> dict[str, object]:
    """Time real MPO environments, one normalized random window and its split."""
    if driver not in ("gram_eigh_fp64", "gesvd") or (
        driver == "gram_eigh_fp64" and device != "cuda"
    ):
        raise ValueError("Expected gesvd or CUDA gram_eigh_fp64.")
    if iterations < 1:
        raise ValueError("Expected a positive iteration budget.")
    state = _initial_state(bond, device, dtype, centered=True)
    i = bond.bit_length() - 1
    h = heisenberg_chain_hamiltonian(state.n_qubits)
    cores, _ = u1_mpo.compile_mpo(
        [(_coefficient(t.coefficient), t.ops) for t in h.terms], state.n_qubits
    )
    env = u1_mpo.Environments(state, cores)
    window = u1.Window(state.bonds[i], state.bonds[i + 2])
    if (
        sum(window.left.values()) != bond
        or sum(window.right.values()) != bond
        or window.size != math.comb(state.n_qubits, state.n_particles)
    ):
        raise RuntimeError("Incomplete central charge space.")
    generator = torch.Generator(device=device).manual_seed(seed)
    theta = torch.randn(window.size, device=device, dtype=dtype, generator=generator)
    theta = theta / theta.norm()
    stages: dict[str, dict[str, int | float | None]] = {}

    def timed(name: str, fn: Callable[[], _T]) -> _T:
        if theta.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        value = fn()
        if theta.is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() if theta.is_cuda else None
        stages[name] = dict(
            seconds=elapsed,
            peak_bytes=peak,
            extra_bytes=peak - before if peak is not None else None,
        )
        return value

    left, _ = timed("environments", lambda: env.outside(i))
    action = timed("bind", lambda: u1_mpo.Action(window, env, i))
    probe = timed("action", partial(action, theta))
    norm = float(probe.norm())
    del probe
    tolerance = 1e-5 if dtype == torch.complex64 else 1e-9
    pair = timed(
        "lanczos",
        partial(
            lowest_ritz_pair,
            action,
            theta,
            max_iterations=iterations,
            krylov_dim=8,
            tolerance=tolerance,
            verify=action if dtype == torch.complex64 else None,
        ),
    )
    del action
    counts: dict[str, int] = {}
    first, second, middle, loss = timed(
        "split",
        lambda: window.split(
            pair.vector, bond, 0.0, False, driver=driver, counts=counts
        ),
    )
    timed("update", lambda: u1_mpo.advance(left, first, cores[i], reverse=False))
    approximation = window.join(first, second)
    overlap = torch.vdot(
        approximation.to(torch.complex128), pair.vector.to(torch.complex128)
    )
    error = float((pair.vector - approximation * overlap).norm().square())
    return dict(
        runner="dmrg_u1_window",
        schema="flagquantum.dmrg_u1_window.v1",
        model="heisenberg",
        device=device,
        hardware=torch.cuda.get_device_name() if theta.is_cuda else "cpu",
        torch_version=str(torch.__version__),
        distribution_semantics="single_device_fast_path",
        scalability_claim_allowed=False,
        precision=str(dtype).removeprefix("torch."),
        seed=seed,
        sites=state.n_qubits,
        particles=state.n_particles,
        bond=bond,
        left_bond=sum(window.left.values()),
        right_bond=sum(window.right.values()),
        retained_bond=sum(middle.values()),
        packed_elements=window.size,
        dense_elements=4 * bond * bond,
        max_iterations=iterations,
        iterations=pair.iterations,
        krylov_dim=8,
        local_tolerance=tolerance,
        converged=pair.converged,
        residual=pair.residual,
        ritz_value=pair.value,
        action_norm=norm,
        requested_driver=driver,
        split_counts=counts,
        discarded_weight=loss,
        reconstruction_weight=error,
        stages=stages,
    )


@torch.no_grad()
def measure_sweeps(
    bond: int,
    device: str,
    iterations: int,
    sweeps: int,
    seed: int,
    dtype: torch.dtype,
    driver: str,
    *,
    group: torch.distributed.ProcessGroup | None = None,
    krylov_dim: int = 8,
) -> dict[str, object]:
    """Run both sweep directions with compatible charge labels and zero cutoff."""
    state = _initial_state(bond, device, dtype)
    h = heisenberg_chain_hamiltonian(state.n_qubits)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = run_dmrg(
        h,
        n_qubits=state.n_qubits,
        n_particles=state.n_particles,
        max_bond=bond,
        initial_state=state,
        device=device,
        dtype=dtype,
        cutoff=0.0,
        max_sweeps=sweeps,
        max_iterations=iterations,
        krylov_dim=krylov_dim,
        process_group=group,
        local_tolerance=1e-5 if dtype == torch.complex64 else 1e-9,
        seed=seed,
        svd_driver=driver,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    assert isinstance(result.state, u1.U1State)
    middle = state.n_particles
    return dict(
        final_center_bonds=[
            sum(b.values()) for b in result.state.bonds[middle - 1 : middle + 2]
        ],
        runner="dmrg_u1_sweeps",
        schema="flagquantum.dmrg_u1_sweeps.v1",
        model="heisenberg",
        initial_bond=bond,
        seconds=time.perf_counter() - start,
        peak_allocated_bytes=(
            torch.cuda.max_memory_allocated() if device == "cuda" else None
        ),
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        torch_version=str(torch.__version__),
        **result.to_dict(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bond", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--precision", choices=("complex64", "complex128"), default="complex128"
    )
    parser.add_argument(
        "--svd-driver", choices=("gesvd", "gram_eigh_fp64"), default="gesvd"
    )
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--sweeps", type=int, help="Time full sweeps instead of a central window."
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    dtype = getattr(torch, args.precision)
    if args.sweeps is None:
        result = measure(
            args.bond,
            args.device,
            args.iterations,
            143 if args.seed is None else args.seed,
            dtype,
            args.svd_driver,
        )
    else:
        result = measure_sweeps(
            args.bond,
            args.device,
            args.iterations,
            args.sweeps,
            0 if args.seed is None else args.seed,
            dtype,
            args.svd_driver,
        )
    write_json_atomic(args.output, result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
