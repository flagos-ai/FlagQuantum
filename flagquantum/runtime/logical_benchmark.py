"""Compare offline logical prediction and local predecoding on paired shots."""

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
    get_decoder,
    sample_memory_circuit,
)
from flagquantum.qec.decoders._ai.assessment import (
    baseline_decode,
    paired_counts,
    paired_p_value,
)
from flagquantum.qec.decoders._ai.logical_graph import LogicalGraph, fit_logical
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.qec.decoders._ai.training import Trainer
from flagquantum.qec.execution.twin_noise import memory_noise
from flagquantum.twin.model import QPUDigitalTwin


@dataclass(frozen=True)
class LogicalExperiment:
    """A fixed DEM, two trained candidates and a validation-selected policy."""

    local: Predecoder
    graph: LogicalGraph
    selected: str
    report: dict[str, object]

    def decode(self, bits: torch.Tensor) -> torch.Tensor:
        if self.selected == "graph":
            return self.graph.decode(bits)
        dem = DetectorErrorModel.from_stim_text(self.local.dem_text)
        backend = get_decoder("minimum_weight_matching", dem)
        if self.selected == "local":
            return self.local.decode(bits, backend, threshold=0.5)
        return baseline_decode(bits, backend, dem.num_observables)


def _score(
    sample: DemSample, local: Predecoder, graph: LogicalGraph, dem: DetectorErrorModel
) -> dict[str, dict[str, int | float]]:
    backend = get_decoder("minimum_weight_matching", dem)
    baseline = baseline_decode(sample.detectors, backend, dem.num_observables)
    predictions = {
        "local": local.decode(sample.detectors, backend, threshold=0.5),
        "graph": graph.decode(sample.detectors),
    }
    rows = {}
    for name, prediction in predictions.items():
        counts = paired_counts(sample.observables, baseline, prediction)
        rows[name] = {
            **asdict(counts),
            "ler": counts.hybrid_failures / counts.shots,
            "paired_p_value": paired_p_value(counts.wins, counts.losses),
        }
    return rows


def _choose(rows: dict[str, dict[str, int | float]], cutoff: float) -> str:
    eligible = [
        name
        for name, row in rows.items()
        if row["wins"] > row["losses"] and row["paired_p_value"] < cutoff
    ]
    return min(
        eligible, key=lambda name: rows[name]["hybrid_failures"], default="matching"
    )


def compare_logical_decoders(
    twin: QPUDigitalTwin,
    code: RepetitionCode | RotatedSurfaceCode,
    *,
    round_seconds: float,
    steps: int,
    shots: int = 1024,
    validation_shots: int = 512,
    seed: int = 71,
    cells: int = 1,
    batch_size: int = 64,
) -> LogicalExperiment:
    """Compare fixed candidates using separate validation and test circuits.

    Supply the planned number of cells for family-wise validation correction.
    The same seed across budgets reuses training prefixes and paired shots.
    """
    if any(
        type(x) is not int or x < 1
        for x in (steps, shots, validation_shots, cells, batch_size)
    ):
        raise ValidationError("positive integer budgets required")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 4:
        raise ValidationError("seed must leave room for three separate streams")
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
        local = Predecoder(dem)
    graph = LogicalGraph(local)
    physical = Trainer(local, seed=seed + 1).train(steps, batch_size=batch_size)
    local.eval()
    logical = fit_logical(
        graph, local, steps=steps, batch_size=batch_size, seed=seed + 1
    )
    validation = _score(
        sample_memory_circuit(
            memory, noise=noise, shots=validation_shots, seed=seed + 2
        ),
        local,
        graph,
        dem,
    )
    cutoff = 0.05 / (2 * cells)
    selected = _choose(validation, cutoff)
    test = _score(
        sample_memory_circuit(memory, noise=noise, shots=shots, seed=seed + 3),
        local,
        graph,
        dem,
    )
    baseline = test["graph"]["baseline_failures"]
    failures = baseline if selected == "matching" else test[selected]["hybrid_failures"]
    report = {
        "code": type(code).__name__,
        "distance": code.distance,
        "rounds": 3,
        "snapshot_identity": twin.snapshot.identity,
        "round_seconds": round_seconds,
        "data_flip": noise.data_flip_per_qubit,
        "check_flip": noise.measurement_flip_per_check,
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "training_seed": seed + 1,
        "validation_seed": seed + 2,
        "test_seed": seed + 3,
        "physical_loss_first_last": [physical[0], physical[-1]],
        "logical_loss_first_last": [logical[0], logical[-1]],
        "validation": validation,
        "cutoff": cutoff,
        "selected": selected,
        "test": test,
        "baseline_ler": baseline / shots,
        "selected_ler": failures / shots,
    }
    return LogicalExperiment(local, graph, selected, report)
