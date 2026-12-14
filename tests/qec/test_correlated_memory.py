"""Independent checks for joint noise inference and the selection boundary."""

import itertools
import json

import pytest
import torch

from examples.qec.device_sweep import SNAPSHOT, device_grid
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.adapters.stim import stim_circuit_to_dem_text
from flagquantum.qec.decoders._ai.correlated_memory import (
    JointFaultModel,
    base_table,
    decisions,
    extend,
    fault_masks,
    fit_joint,
    packed,
)
from flagquantum.qec.execution.device_memory import device_memory
from flagquantum.runtime.correlation_benchmark import evaluate_correlations

pytestmark = pytest.mark.integration


def test_hyperedge_convolution_matches_exhaustive_enumeration() -> None:
    dem = DetectorErrorModel.from_stim_text(
        "error(0.2) D0 D1 D2 L0\nerror(0.1) D0\nerror(0.3) D1 D2\n"
        "detector D0\ndetector D1\ndetector D2\nlogical_observable L0"
    )
    total = torch.zeros(2, 8, dtype=torch.float64)
    best = total.clone()
    for flags in itertools.product((False, True), repeat=3):
        weight = 1.0
        detectors = set()
        logical = set()
        for error, fired in zip(dem.errors, flags, strict=True):
            weight *= error.probability if fired else 1 - error.probability
            if fired:
                detectors.symmetric_difference_update(error.detectors)
                logical.symmetric_difference_update(error.observables)
        key = (int(bool(logical)), sum(1 << d for d in detectors))
        total[key] += weight
        best[key] = max(float(best[key]), weight)
    torch.testing.assert_close(base_table(dem), total)
    torch.testing.assert_close(base_table(dem, best_path=True), best)
    assert decisions(total).shape == (8, 1)


@pytest.mark.parametrize("distance", [3, 5])
@pytest.mark.parametrize("independent", [False, True])
def test_joint_table_equals_full_circuit_distribution(
    distance: int, independent: bool
) -> None:
    pytest.importorskip("stim")
    p = 0.01
    memory = device_memory(
        json.loads(SNAPSHOT.read_text()), distance, burst=p, independent=independent
    )
    reference = base_table(
        DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(memory.reference))
    )
    exact = base_table(
        DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(memory.experiment))
    )
    probs = (
        [(1 - p) ** 2, p * (1 - p), p * (1 - p), p**2]
        if independent
        else [1 - p, 0, 0, p]
    )
    joint = extend(reference, torch.tensor([probs] * 3, dtype=torch.float64))
    torch.testing.assert_close(joint, exact, atol=1e-13, rtol=1e-11)
    assert float(joint.sum()) == pytest.approx(1.0)
    assert int(fault_masks(distance)[0, 3]).bit_count() == (3 if distance == 5 else 2)


def test_syndromes_alone_identify_joint_injections() -> None:
    base = torch.zeros(2, 256, dtype=torch.float64)
    base[0, 0] = 1.0
    # A noiseless reference makes the sample frequencies identifiable.
    patterns = torch.tensor([0] * 90 + [3] * 10)
    masks = fault_masks(3)
    ids = masks[0, patterns] ^ masks[1, patterns] ^ masks[2, patterns]
    bits = ((ids[:, None] >> torch.arange(8)) & 1).to(torch.int8)
    assert torch.equal(packed(bits, 8), ids)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = JointFaultModel()
    losses = fit_joint(model, base, bits, steps=150)
    assert losses[-1] < losses[0]
    assert model()[:, 3].detach().tolist() == pytest.approx([0.1] * 3, abs=0.015)
    with pytest.raises(ValueError, match="normalized"):
        extend(base, torch.ones((3, 4)))
    with pytest.raises(ValueError, match="binary"):
        packed(bits + 1, 8)


def test_policy_is_fixed_before_testing_and_grid_is_disjoint() -> None:
    pytest.importorskip("stim")
    grid = device_grid()
    streams = {
        base + 4 * (i // 3) + k
        for i, (_, _, _, base) in enumerate(grid)
        for k in range(4)
    }
    assert len(streams) == 4 * len(grid) == 72
    result = evaluate_correlations(
        json.loads(SNAPSHOT.read_text()),
        3,
        burst=0.01,
        seed=17,
        steps=3,
        validation_shots=4,
        shots=67,
        cells=len(grid),
    )
    report = result.report
    assert not result.enabled
    assert report["training_shots"] == 192
    assert report["cutoff"] == 0.05 / 18
    assert (
        report["selected_failures"]
        == report["test"]["learned_map"]["baseline_failures"]
    )
    assert report["expected_ler"]["oracle_map"] == min(report["expected_ler"].values())
    assert result.decode(torch.zeros((2, 8))).tolist() == [[0], [0]]
