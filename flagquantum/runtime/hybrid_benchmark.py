"""Validate confidence-weighted matching against paired circuit shots."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from flagquantum.errors import ValidationError
from flagquantum.qec import (
    DemSample,
    DetectorErrorModel,
    RepetitionCode,
    RotatedSurfaceCode,
    build_memory_circuit,
    sample_memory_circuit,
)
from flagquantum.qec.decoders._ai.assessment import paired_counts, paired_p_value
from flagquantum.qec.decoders._ai.hybrid_matching import HybridMatching
from flagquantum.qec.decoders._ai.logical_graph import LogicalGraph, fit_logical
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.qec.execution.twin_noise import memory_noise
from flagquantum.twin.model import QPUDigitalTwin


@dataclass(frozen=True)
class HybridExperiment:
    """A fixed policy with separate validation and test results."""

    matcher: HybridMatching
    enabled: bool
    report: dict[str, object]

    def decode(self, bits: torch.Tensor) -> torch.Tensor:
        return self.matcher.decode(bits, enabled=self.enabled)


def _compare(matcher: HybridMatching, sample: DemSample) -> dict[str, int | float]:
    bits = sample.detectors
    baseline = matcher.decode(bits, enabled=False)
    hybrid = matcher.decode(bits, enabled=True)
    counts = paired_counts(sample.observables, baseline, hybrid)
    # Direct neural prediction is a diagnostic only.
    graph = torch.cat([matcher.model.decode(block) for block in torch.split(bits, 128)])
    return {
        **asdict(counts),
        "paired_p_value": paired_p_value(counts.wins, counts.losses),
        "graph_failures": int((graph != sample.observables).any(1).sum()),
    }


def evaluate_hybrid(
    twin: QPUDigitalTwin,
    code: RepetitionCode | RotatedSurfaceCode,
    *,
    seed: int,
    round_seconds: float = 2e-6,
    steps: int = 150,
    shots: int = 4096,
    validation_shots: int = 1536,
    cells: int = 1,
) -> HybridExperiment:
    """Train with DEM samples and fix the policy before generating test shots."""
    if any(
        type(n) is not int or n < 1 for n in (steps, shots, validation_shots, cells)
    ):
        raise ValidationError("positive integer budgets required")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 4:
        raise ValidationError("seed must allow three disjoint streams")
    if twin.noise_model.identity != twin.snapshot.noise_model_identity:
        raise ValidationError("Frozen Twin noise model was modified")
    if (
        len(twin.snapshot.physical_qubits)
        != code.num_data_qubits + code.num_ancilla_qubits
    ):
        raise ValidationError("Twin width must match the memory circuit")
    noise = memory_noise(twin.noise_model, code, round_seconds=round_seconds)
    memory = build_memory_circuit(code, rounds=3)
    dem = DetectorErrorModel.from_memory_circuit(memory, noise=noise)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        source = Predecoder(dem)
    graph = LogicalGraph(source)
    losses = fit_logical(graph, source, steps=steps, batch_size=64, seed=seed + 1)
    matcher = HybridMatching(graph)
    validation = _compare(
        matcher,
        sample_memory_circuit(
            memory, noise=noise, shots=validation_shots, seed=seed + 2
        ),
    )
    cutoff = 0.05 / cells
    enabled = (
        validation["wins"] > validation["losses"]
        and validation["paired_p_value"] < cutoff
    )
    test = _compare(
        matcher, sample_memory_circuit(memory, noise=noise, shots=shots, seed=seed + 3)
    )
    report = {
        "code": type(code).__name__,
        "distance": code.distance,
        "rounds": 3,
        "round_seconds": round_seconds,
        "snapshot_identity": twin.snapshot.identity,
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
