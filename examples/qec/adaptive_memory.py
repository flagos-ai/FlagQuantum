"""Compare adaptive and full tensor train decoding on identical records."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from examples.qec.twin_predecoder import synthetic_twin
from flagquantum.qec import RotatedSurfaceCode, build_memory_circuit
from flagquantum.qec.adapters.stim import compile_stim_sampler, memory_to_stim_text
from flagquantum.qec.decoders.surface import AdaptiveParity, fold
from flagquantum.qec.execution.spacetime_memory import spacetime_dem
from flagquantum.qec.execution.twin_noise import memory_noise


def benchmark(
    decoder: AdaptiveParity, bits: torch.Tensor, truth: torch.Tensor
) -> dict[str, Any]:
    """Deduplicate once, time warmed decoder calls only, score every shot."""
    if bits.shape[1] <= 62:
        positions = torch.arange(bits.shape[1])
        keys = (bits.long() << positions).sum(1)
        ids, inverse = keys.unique(return_inverse=True)
        unique = ((ids[:, None] >> positions) & 1).to(torch.int8)
    else:
        unique, inverse = bits.unique(dim=0, return_inverse=True)
    # Use the same batches and alternate order to limit timing bias.
    batches = unique.split(2048)
    decoder.decode(batches[0])
    decoder.exact(batches[0])
    times: dict[str, list[float]] = {"full": [], "adaptive": []}
    for repeat in range(4):
        for mode in ("full", "adaptive") if repeat % 2 == 0 else ("adaptive", "full"):
            start = time.perf_counter()
            if mode == "full":
                full = torch.cat([decoder.exact(batch) for batch in batches])
            else:
                results = [decoder.decode(batch) for batch in batches]
                adaptive = torch.cat([x.predictions for x in results])
            times[mode].append(time.perf_counter() - start)
    refined = torch.cat([x.refined for x in results])
    coarse = torch.cat([x.coarse for x in results])
    if not torch.equal(full, adaptive):
        raise ArithmeticError("adaptive policy disagrees with full contraction")
    full_seconds = statistics.median(times["full"])
    adaptive_seconds = statistics.median(times["adaptive"])
    return dict(
        shots=len(bits),
        unique=len(unique),
        detectors=bits.shape[1],
        bond=decoder.small.peak_bond,
        marginal_bond=decoder.marginal.peak_bond,
        full_bond=decoder.full.peak_bond,
        retained_mass=decoder.small.retained_mass,
        refined_unique=int(refined.sum()),
        refined_shots=int(refined[inverse].sum()),
        coarse_failures=int((coarse[inverse] != truth).sum()),
        full_failures=int((full[inverse] != truth).sum()),
        adaptive_failures=int((adaptive[inverse] != truth).sum()),
        decisions_changed=int((adaptive[inverse] != coarse[inverse]).sum()),
        mismatches=int((adaptive[inverse] != full[inverse]).sum()),
        timings_seconds=times,
        median_full_seconds=full_seconds,
        median_adaptive_seconds=adaptive_seconds,
        speedup=full_seconds / adaptive_seconds,
    )


def run_memory(
    distance: int, rounds: int, shots: int, seed: int, bond: int
) -> dict[str, Any]:
    """Test independent X faults and noisy ancilla measurements through time."""
    if (distance, rounds) not in ((3, 3), (5, 2), (5, 3), (7, 2)):
        raise ValueError("choose a bounded surface memory layout")
    code = RotatedSurfaceCode(distance)
    memory = build_memory_circuit(code, rounds=rounds)
    twin = synthetic_twin(code.num_data_qubits + code.num_ancilla_qubits)
    noise = memory_noise(twin.noise_model, code, round_seconds=2e-6)
    dem, order = spacetime_dem(memory, noise)
    circuit = memory_to_stim_text(memory, noise=noise)
    with compile_stim_sampler(circuit, seed=seed) as sampler:
        sample = sampler.sample(shots=shots)
    decoder = AdaptiveParity(dem, bond=bond)
    return dict(
        distance=distance,
        rounds=rounds,
        seed=seed,
        snapshot=twin.snapshot.identity,
        raw_detectors=sample.detectors.shape[1],
        circuit_sha256=hashlib.sha256(circuit.encode()).hexdigest(),
        condition="noisy_memory",
        **benchmark(decoder, sample.detectors[:, order], sample.observables.flatten()),
    )


def replay(folder: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Replay all streams at their original sampling boundaries."""
    circuit = (folder / f"surface-{report['seed']}.stim").read_text()
    if hashlib.sha256(circuit.encode()).hexdigest() != report["circuit_sha256"]:
        raise ValueError("saved circuit digest mismatch")
    records = []
    truth = []
    for rank, seed in enumerate(report["test_seeds"]):
        n, remainder = divmod(report["shots"], report["world_size"])
        n += int(rank < remainder)
        with compile_stim_sampler(circuit, seed=seed) as sampler:
            for start in range(0, n, 16384):
                batch = sampler.sample(shots=min(16384, n - start))
                records.append(fold(batch.detectors, report["folded_detectors"]))
                truth.append(batch.observables.flatten())
    decoder = AdaptiveParity.from_surface_report(report, bond=report["compressed_bond"])
    result = benchmark(decoder, torch.cat(records), torch.cat(truth))
    if (
        result["shots"] != report["shots"]
        or result["full_failures"] != report["test"]["full_failures"]
        or result["coarse_failures"] != report["test"]["compressed_failures"]
        or result["decisions_changed"] != report["test"]["changed_by_compression"]
    ):
        raise ArithmeticError("saved candidate replay changed")
    return dict(
        distance=report["distance"],
        rounds=1,
        seed=report["seed"],
        condition="pair" if report["injected_pair"] else "control",
        raw_detectors=report["raw_detectors"],
        previous_policy_enabled=report["enabled"],
        **result,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase11", type=Path, help="Extracted Phase 11 archive directory"
    )
    parser.add_argument("--shots", type=int, default=32768)
    args = parser.parse_args()
    if args.phase11:
        for row in (args.phase11 / "results.jsonl").read_text().splitlines():
            print(
                json.dumps(replay(args.phase11, json.loads(row)), allow_nan=False),
                flush=True,
            )
    for d, r, b in ((5, 2, 32), (5, 3, 64), (7, 2, 64)):
        print(
            json.dumps(
                run_memory(d, r, args.shots, 12000 + d * 10 + r, b), allow_nan=False
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
