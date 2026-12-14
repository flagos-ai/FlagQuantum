"""Train on circuit samples with a fixed calibration-derived matching graph."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import torch

from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.adapters.stim import compile_stim_sampler, stim_circuit_to_dem_text
from flagquantum.qec.decoders._ai.hybrid_matching import HybridMatching
from flagquantum.qec.decoders._ai.logical_graph import LogicalGraph
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.qec.execution.device_memory import device_memory

from .hybrid_benchmark import HybridExperiment, _compare


def evaluate_device(
    snapshot: dict[str, Any],
    distance: int,
    *,
    burst: float,
    seed: int,
    independent: bool = False,
    steps: int = 150,
    validation_shots: int = 2048,
    shots: int = 8192,
    cells: int = 1,
) -> HybridExperiment:
    """Fit the graph on the actual simulated fault distribution, including bursts."""
    if any(
        type(n) is not int or n < 1 for n in (steps, shots, validation_shots, cells)
    ):
        raise ValueError("positive integer budgets required")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 4:
        raise ValueError("seed must allow three distinct streams")
    memory = device_memory(snapshot, distance, burst=burst, independent=independent)
    dem = DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(memory.reference))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = LogicalGraph(Predecoder(dem))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    with compile_stim_sampler(memory.experiment, seed=seed + 1) as sampler:
        for _ in range(steps):
            sample = sampler.sample(shots=64)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(sample.detectors), sample.observables.float()
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite logical loss")
            optimizer.zero_grad()
            torch.autograd.backward(loss)
            optimizer.step()
            losses.append(float(loss.detach()))
    matcher = HybridMatching(model.eval())
    with compile_stim_sampler(memory.experiment, seed=seed + 2) as sampler:
        validation = _compare(matcher, sampler.sample(shots=validation_shots))
    cutoff = 0.05 / cells
    enabled = (
        validation["wins"] > validation["losses"]
        and validation["paired_p_value"] < cutoff
    )
    with compile_stim_sampler(memory.experiment, seed=seed + 3) as sampler:
        test = _compare(matcher, sampler.sample(shots=shots))
    report = {
        "execution": "offline_stim",
        "device": snapshot["device"],
        "date": snapshot["date"],
        "source": snapshot["source"],
        "source_sha256": snapshot["sha256"],
        "calibration_sha256": hashlib.sha256(
            json.dumps(snapshot, sort_keys=True).encode()
        ).hexdigest(),
        "circuit_sha256": hashlib.sha256(memory.experiment.encode()).hexdigest(),
        "code": "RepetitionCode",
        "distance": distance,
        "rounds": 3,
        "physical_order": list(memory.physical_order),
        "injection": (
            "independent" if independent else ("correlated" if burst else "none")
        ),
        "marginal_x0_x2_per_round": burst,
        "seed": seed,
        "training_seed": seed + 1,
        "validation_seed": seed + 2,
        "test_seed": seed + 3,
        "steps": steps,
        "batch_size": 64,
        "logical_loss_first_last": [losses[0], losses[-1]],
        "validation": validation,
        "cutoff": cutoff,
        "enabled": enabled,
        "test": test,
        "selected_failures": test[
            "hybrid_failures" if enabled else "baseline_failures"
        ],
    }
    return HybridExperiment(matcher, enabled, report)
