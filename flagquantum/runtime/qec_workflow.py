"""Offline Twin-calibrated memory training with paired stabilizer evaluation."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from flagquantum.errors import ValidationError
from flagquantum.qec import (
    DetectorErrorModel,
    RepetitionCode,
    RotatedSurfaceCode,
    build_memory_circuit,
    get_decoder,
    sample_memory_circuit,
)
from flagquantum.qec.decoders._ai.assessment import (
    PairedCounts,
    assess,
    baseline_decode,
    paired_counts,
    paired_p_value,
    summarize,
)
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.qec.decoders._ai.training import Trainer
from flagquantum.qec.execution.twin_noise import memory_noise
from flagquantum.twin.model import QPUDigitalTwin

from ._workflow_training import _agree
from .distributed.context import TorchDistributedContext
from .distributed.scope_state import _group_global_rank


@dataclass(frozen=True)
class QECWorkflowResult:
    """The fitted model, its matching graph source and held-out results."""

    model: Predecoder
    dem: DetectorErrorModel
    report: dict[str, object]

    def decode(self, detectors: torch.Tensor) -> torch.Tensor:
        """Apply the policy fixed by validation before circuit evaluation."""
        threshold = self.report["threshold"]
        if not isinstance(threshold, (float, int)):
            raise ValueError("expected a numeric threshold")
        return self.model.decode(
            detectors,
            get_decoder("minimum_weight_matching", self.dem),
            threshold=float(threshold),
            enabled=self.report["selected_decoder"] == "hybrid",
        )


def _select(counts: PairedCounts) -> str:
    if (
        counts.wins > counts.losses
        and paired_p_value(counts.wins, counts.losses) < 0.05
    ):
        return "hybrid"
    return "matching"


def train_twin_predecoder(
    twin: QPUDigitalTwin,
    code: RepetitionCode | RotatedSurfaceCode,
    *,
    round_seconds: float,
    rounds: int = 3,
    steps: int = 100,
    batch_size: int = 128,
    shots: int = 1024,
    validation_shots: int = 1024,
    seed: int = 42,
    threshold: float = 0.9,
    context: TorchDistributedContext | None = None,
) -> QECWorkflowResult:
    """Train on DEM samples, then compare matching with and without neural correction.

    Supply a live multi-rank Gloo context for synchronous CPU data parallelism.
    Batch size is per rank. The evaluation shot budget is global. No device job
    is submitted. Calibration qubit numbers are local indices in the snapshot.
    """
    rank, world = 0, 1
    if context is not None:
        process_group = context.process_group
        group_backend = (
            str(dist.get_backend(process_group)).strip().lower().split(":", 1)[-1]
            if dist.is_initialized() and process_group is not None
            else None
        )
        if (
            not dist.is_initialized()
            or process_group is None
            or context.device.type != "cpu"
            or context.backend != "gloo"
            or group_backend != "gloo"
            or context.world_size < 2
            or context.world_size != dist.get_world_size(process_group)
            or context.rank != dist.get_rank(process_group)
        ):
            raise ValidationError(
                "Distributed predecoding requires an active multi-rank CPU Gloo context"
            )
        rank, world = context.rank, context.world_size
        _agree(
            (
                twin.snapshot.identity,
                twin.noise_model.identity,
                type(code).__name__,
                code.distance,
                round_seconds,
                rounds,
                steps,
                batch_size,
                shots,
                validation_shots,
                seed,
                threshold,
            ),
            context,
        )
    if (
        any(
            type(n) is not int or n <= 0
            for n in (rounds, steps, batch_size, shots, validation_shots)
        )
        or shots < world
    ):
        raise ValidationError(
            "Use positive integer budgets with at least one shot per rank"
        )
    if type(seed) is not int or not 0 <= seed < 2**31 - 2 * world - 1:
        raise ValidationError(
            "Seed must allow distinct initialization, training, validation and test streams"
        )
    if (
        isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or not 0 < threshold <= 1
    ):
        raise ValidationError("threshold must be in (0, 1]")
    if twin.noise_model.identity != twin.snapshot.noise_model_identity:
        raise ValidationError("Frozen Twin noise model was modified")
    if (
        len(twin.snapshot.physical_qubits)
        != code.num_data_qubits + code.num_ancilla_qubits
    ):
        raise ValidationError(
            "Twin mapping must cover exactly the data and check wires"
        )
    noise = memory_noise(twin.noise_model, code, round_seconds=round_seconds)
    memory = build_memory_circuit(code, rounds=rounds)
    dem = DetectorErrorModel.from_memory_circuit(memory, noise=noise)
    decoder = get_decoder("minimum_weight_matching", dem)
    local_shots = shots // world + int(rank < shots % world)
    # Sample the actual memory circuit before training. These bits never
    # participate in optimization, label construction or threshold selection.
    held_out = sample_memory_circuit(
        memory, noise=noise, shots=local_shots, seed=seed + 1 + world + rank
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = Predecoder(dem)
    network = model.network
    if context is not None:
        model.set_submodule(
            "network",
            DistributedDataParallel(
                network,
                process_group=context.process_group,
            ),
        )
    try:
        trainer = Trainer(model, seed=seed + 1 + rank)
        losses = trainer.train(steps, batch_size=batch_size)
    finally:
        model.set_submodule("network", network)
    model.eval()
    validation_seed = seed + 1 + 2 * world
    # Validate one fixed threshold on a fresh DEM stream, once globally.
    validation = None
    if rank == 0:
        validation = assess(
            model,
            decoder,
            shots=validation_shots,
            seed=validation_seed,
            threshold=threshold,
        )
    if context is not None:
        shared = [validation]
        dist.broadcast_object_list(
            shared,
            src=_group_global_rank(context.process_group, 0),
            group=context.process_group,
        )
        validation = shared[0]
    assert validation is not None
    selected = _select(validation)
    baseline = baseline_decode(held_out.detectors, decoder, dem.num_observables)
    residual, frame = model.correct(held_out.detectors, threshold=threshold)
    changed = int(((residual != held_out.detectors).any(1) | frame.bool().any(1)).sum())
    hybrid = frame ^ baseline_decode(residual, decoder, dem.num_observables)
    counts = paired_counts(held_out.observables, baseline, hybrid)
    if context is not None:
        totals = torch.tensor(
            [
                counts.shots,
                counts.baseline_failures,
                counts.hybrid_failures,
                counts.wins,
                counts.losses,
                changed,
            ],
            dtype=torch.int64,
        )
        dist.all_reduce(totals, group=context.process_group)
        counts = PairedCounts(*totals[:-1].tolist())
        changed = int(totals[-1])
        means = torch.tensor(losses, dtype=torch.float64)
        dist.all_reduce(means, group=context.process_group)
        losses = (means / world).tolist()
    failures = (
        counts.hybrid_failures if selected == "hybrid" else counts.baseline_failures
    )
    report = {
        "validation_seed": validation_seed,
        "validation": {
            **asdict(validation),
            "paired_p_value": paired_p_value(validation.wins, validation.losses),
        },
        "selection_rule": "hybrid if validation wins exceed losses and two-sided paired p < 0.05",
        "selected_decoder": selected,
        "selected_failures": failures,
        "selected_ler": failures / counts.shots,
        "snapshot": twin.snapshot.to_dict(),
        "snapshot_identity": twin.snapshot.identity,
        "code": type(code).__name__,
        "distance": code.distance,
        "rounds": rounds,
        "projection": "independent round-boundary thermal X and symmetric check readout",
        "excluded": "gate channels, phase faults, terminal data readout and correlations",
        "round_seconds": round_seconds,
        "data_flip": noise.data_flip_per_qubit,
        "check_flip_z_then_x": noise.measurement_flip_per_check,
        "mechanisms": len(dem.errors),
        "detectors": dem.num_detectors,
        "dem_sha256": hashlib.sha256(model.dem_text.encode()).hexdigest(),
        "world_size": world,
        "parallelism": "cpu_gloo_data_parallel" if world > 1 else "cpu",
        "steps": steps,
        "batch_size_per_rank": batch_size,
        "training_samples": steps * batch_size * world,
        "initialization_seed": seed,
        "training_seeds": list(range(seed + 1, seed + 1 + world)),
        "evaluation_seeds": list(range(seed + 1 + world, seed + 1 + 2 * world)),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "threshold": threshold,
        "changed_syndrome_or_frame_shots": changed,
        "evaluation": "independent stabilizer shots, paired minimum_weight_matching",
        **asdict(counts),
        **summarize(counts),
    }
    return QECWorkflowResult(model, dem, report)
