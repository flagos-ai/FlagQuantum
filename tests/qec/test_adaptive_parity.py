"""Verify conditional bounds, noisy spacetime order and exact fallback."""

import pytest
import torch

from examples.qec.adaptive_memory import run_memory
from flagquantum.qec import (
    DemError,
    DetectorErrorModel,
    PhenomenologicalNoise,
    RotatedSurfaceCode,
    build_memory_circuit,
)
from flagquantum.qec.decoders._ai.adaptive_parity import AdaptiveParity
from flagquantum.qec.decoders._ai.correlated_memory import base_table
from flagquantum.qec.decoders._ai.surface_pairs import surface_dem
from flagquantum.qec.execution.spacetime_memory import spacetime_dem

pytestmark = pytest.mark.integration


def _patterns(width: int) -> torch.Tensor:
    return ((torch.arange(1 << width)[:, None] >> torch.arange(width)) & 1).to(
        torch.int8
    )


def test_exhaustive_weighted_mixture_and_refinement() -> None:
    dem = surface_dem(RotatedSurfaceCode(5), (0.07,) * 25)
    shifts = torch.zeros(4, 12, dtype=torch.int8)
    shifts[1, [0, 1]] = 1
    shifts[2, [2, 4]] = 1
    shifts[3] = shifts[1] ^ shifts[2]
    flips = torch.tensor([False, True, False, True])
    weights = torch.tensor([0.75, 0.12, 0.03, 0.10], dtype=torch.float64)
    decoder = AdaptiveParity(dem, bond=4, mixture=(shifts, flips, weights))
    bits = _patterns(12)
    table = base_table(dem)
    expected = torch.zeros_like(table.T)
    for shift, flip, p in zip(shifts, flips, weights, strict=True):
        ids = ((bits ^ shift).long() << torch.arange(12)).sum(1)
        expected += p * (table.flip(0) if flip else table).T[ids]
    result = decoder.decode(bits)
    assert 0 < int(result.refined.sum()) < len(bits)
    assert torch.equal(result.predictions, expected.argmax(1))
    assert torch.equal(result.predictions, decoder.exact(bits))
    changed = result.predictions != result.coarse
    assert changed.any() and result.refined[changed].all()
    torch.testing.assert_close(
        decoder._mass(decoder.marginal, bits)[:, 0], expected.sum(1)
    )


def test_all_noisy_two_round_syndromes_match_original_joint_law() -> None:
    memory = build_memory_circuit(RotatedSurfaceCode(3), rounds=2)
    noise = PhenomenologicalNoise(data_flip=0.04, measurement_flip=0.02)
    reference = DetectorErrorModel.from_memory_circuit(memory, noise=noise)
    dem, order = spacetime_dem(memory, noise)
    assert len(order) == 12 and reference.num_detectors == 16
    assert any(
        len(e.detectors) == 2 and e.probability == pytest.approx(0.02)
        for e in dem.errors
    )
    bits = _patterns(reference.num_detectors)
    full = base_table(reference).T
    decoder = AdaptiveParity(dem, bond=4)
    retained = bits[:, order]
    assert torch.equal(decoder.decode(retained).predictions, full.argmax(1))
    assert torch.equal(decoder.exact(retained), full.argmax(1))


def test_excluded_detectors_cannot_share_faults() -> None:
    memory = build_memory_circuit(RotatedSurfaceCode(3), rounds=2)
    with pytest.raises(ValueError, match="excluded detectors"):
        spacetime_dem(memory, PhenomenologicalNoise(both_flip=0.01))


def test_ties_zero_support_and_observable_only_fault() -> None:
    dem = DetectorErrorModel(
        4, 1, (DemError(0.5, (), (0,)), DemError(0.1, (0, 2)), DemError(0.1, (1, 3)))
    )
    decoder = AdaptiveParity(dem, bond=2)
    result = decoder.decode(_patterns(4))
    assert result.refined.all()
    assert not result.predictions.any()
    with pytest.raises(ValueError, match="insufficient"):
        AdaptiveParity(dem, bond=2, limit=2)
    with pytest.raises(ValueError, match="binary"):
        decoder.decode(torch.tensor([[2, 0, 0, 0]]))


def test_unpruned_fast_path_and_bad_mixture() -> None:
    dem = surface_dem(RotatedSurfaceCode(3), (0.01,) * 9)
    decoder = AdaptiveParity(dem, bond=64)
    assert not decoder.decode(_patterns(4)).refined.any()
    with pytest.raises(ValueError, match="mixture"):
        AdaptiveParity(
            dem,
            bond=4,
            mixture=(torch.zeros(1, 4), torch.zeros(1), torch.tensor([0.8])),
        )


def test_three_noisy_measurements_preserve_all_records() -> None:
    pytest.importorskip("stim")
    report = run_memory(3, 3, 257, 41, 4)
    assert report["shots"] == 257
    assert report["detectors"] == 16 and report["raw_detectors"] == 24
    assert report["mismatches"] == 0
    assert report["adaptive_failures"] == report["full_failures"]
