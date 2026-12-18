"""Compare learned hyperedge inference with fixed matching and known-noise MAP."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import torch

from flagquantum.qec import DetectorErrorModel, MinimumWeightMatchingDecoder
from flagquantum.qec.adapters.stim import compile_stim_sampler, stim_circuit_to_dem_text
from flagquantum.qec.decoders._ai.assessment import (
    baseline_decode,
    paired_counts,
    paired_p_value,
)
from flagquantum.qec.decoders._ai.correlated_memory import (
    JointFaultModel,
    base_table,
    decisions,
    extend,
    fit_joint,
    packed,
)
from flagquantum.qec.execution.device_memory import device_memory


@dataclass(frozen=True)
class CorrelationResult:
    model: JointFaultModel
    dem_text: str
    circuit: str
    learned: torch.Tensor
    enabled: bool
    report: dict[str, Any]

    def decode(self, bits: torch.Tensor) -> torch.Tensor:
        dem = DetectorErrorModel.from_stim_text(self.dem_text)
        indices = packed(bits, dem.num_detectors)
        if self.enabled:
            return self.learned[indices]
        backend = MinimumWeightMatchingDecoder.from_detector_error_model(dem)
        return baseline_decode(bits, backend, 1)


def _marginal_product(rates: torch.Tensor) -> torch.Tensor:
    a = rates[:, 1] + rates[:, 3]
    b = rates[:, 2] + rates[:, 3]
    return torch.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), 1)


def evaluate_correlations(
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
) -> CorrelationResult:
    """Fit the histogram of 64 * steps independently sampled training records."""
    if any(
        type(n) is not int or n < 1 for n in (steps, shots, validation_shots, cells)
    ):
        raise ValueError("positive integer budgets required")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 4:
        raise ValueError("seed must allow three disjoint sampling streams")
    memory = device_memory(snapshot, distance, burst=burst, independent=independent)
    text = stim_circuit_to_dem_text(memory.reference)
    dem = DetectorErrorModel.from_stim_text(text)
    backend = MinimumWeightMatchingDecoder.from_detector_error_model(dem)
    reference = base_table(dem)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = JointFaultModel()
    with compile_stim_sampler(memory.experiment, seed=seed + 1) as sampler:
        bits = torch.cat([sampler.sample(shots=64).detectors for _ in range(steps)])
    losses = fit_joint(model, reference, bits, steps=steps)
    rates = model().detach()
    learned = decisions(extend(reference, rates))
    with compile_stim_sampler(memory.experiment, seed=seed + 2) as sampler:
        val = sampler.sample(shots=validation_shots)
    counts = paired_counts(
        val.observables,
        baseline_decode(val.detectors, backend, 1),
        learned[packed(val.detectors, dem.num_detectors)],
    )
    p = paired_p_value(counts.wins, counts.losses)
    cutoff = 0.05 / cells
    enabled = counts.wins > counts.losses and p < cutoff

    # The known-noise reference is constructed only after policy selection.
    exact = base_table(
        DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(memory.experiment))
    )
    best = base_table(dem, best_path=True)
    candidates = {
        "fixed_map": decisions(reference),
        "independent_map": decisions(extend(reference, _marginal_product(rates))),
        "hypermatching": decisions(extend(best, rates, best_path=True)),
        "learned_map": learned,
        "oracle_map": decisions(exact),
    }
    with compile_stim_sampler(memory.experiment, seed=seed + 3) as sampler:
        test = sampler.sample(shots=shots)
    indices = packed(test.detectors, dem.num_detectors)
    baseline = baseline_decode(test.detectors, backend, 1)
    # Evaluate probability mass assigned to the wrong logical class.
    # A fixed max-product lookup breaks path ties toward logical zero,
    # which can differ from the registry matcher on equal-cost paths.
    risk_tables = {**candidates, "fixed_best_path": decisions(best)}
    expected = {
        name: float(exact.gather(0, 1 - table.T.long()).sum())
        for name, table in risk_tables.items()
    }
    outcomes = {}
    for name, table in candidates.items():
        pairs = paired_counts(test.observables, baseline, table[indices])
        outcomes[name] = {
            **asdict(pairs),
            "paired_p_value": paired_p_value(pairs.wins, pairs.losses),
        }
    selected = outcomes["learned_map"]
    report = {
        "device": snapshot["device"],
        "date": snapshot["date"],
        "source_sha256": snapshot["sha256"],
        "execution": "offline_stim",
        "distance": distance,
        "physical_order": list(memory.physical_order),
        "circuit_sha256": hashlib.sha256(memory.experiment.encode()).hexdigest(),
        "injection": (
            "independent" if independent else ("correlated" if burst else "none")
        ),
        "marginal_x0_x2_per_round": burst,
        "seed": seed,
        "training_seed": seed + 1,
        "validation_seed": seed + 2,
        "test_seed": seed + 3,
        "training_shots": len(bits),
        "steps": steps,
        "nll_first_last": [losses[0], losses[-1]],
        "joint_none_x0_x2_both": rates.tolist(),
        "validation": {**asdict(counts), "paired_p_value": p},
        "cutoff": cutoff,
        "enabled": enabled,
        "test": outcomes,
        "selected_failures": selected[
            "hybrid_failures" if enabled else "baseline_failures"
        ],
        "expected_ler": expected,
    }
    return CorrelationResult(model, text, memory.experiment, learned, enabled, report)
