"""Boundary contractions, hidden pair identification and selected policy."""

import json

import pytest
import torch

from examples.qec.device_sweep import SNAPSHOT
from examples.qec.twin_predecoder import synthetic_twin
from flagquantum.qec import (
    DetectorErrorModel,
    PhenomenologicalNoise,
    RotatedSurfaceCode,
    build_memory_circuit,
)
from flagquantum.qec.adapters.stim import (
    compile_stim_sampler,
    memory_to_stim_text,
    stim_circuit_to_dem_text,
)
from flagquantum.qec.decoders._ai.correlated_memory import base_table
from flagquantum.qec.decoders._ai.parity_train import compile_train
from flagquantum.qec.decoders._ai.surface_pairs import (
    SurfacePolicy,
    discover,
    fold,
    signatures,
    surface_dem,
)
from flagquantum.qec.execution.device_memory import device_memory
from flagquantum.runtime.distributed import init_torch_distributed
from flagquantum.runtime.surface_benchmark import surface_study

pytestmark = pytest.mark.integration
CPU = torch.device("cpu")


@pytest.mark.parametrize("d", [3, 5])
def test_all_phase_ten_patterns(d: int) -> None:
    pytest.importorskip("stim")
    memory = device_memory(json.loads(SNAPSHOT.read_text()), d, burst=0.01)
    dem = DetectorErrorModel.from_stim_text(stim_circuit_to_dem_text(memory.experiment))
    table = base_table(dem)
    train = compile_train(dem, bond=256, device=CPU)
    assert train.retained_mass == pytest.approx(1.0)
    small = compile_train(dem, bond=4, device=CPU)
    total = 0.0
    for ids in torch.arange(table.shape[1]).split(2048):
        bits = ((ids[:, None] >> torch.arange(dem.num_detectors)) & 1).to(torch.int8)
        torch.testing.assert_close(
            train.contract(bits), table.T[ids], rtol=1e-10, atol=1e-15
        )
        pruned = small.contract(bits)
        assert (pruned <= table.T[ids] + 1e-14).all()
        total += float(pruned.sum())
    assert total == pytest.approx(small.retained_mass)


def test_surface_signature_and_terminal_folding() -> None:
    pytest.importorskip("stim")
    code = RotatedSurfaceCode(7)
    signs = signatures(code, CPU)
    text = memory_to_stim_text(
        build_memory_circuit(code, rounds=1), noise=PhenomenologicalNoise()
    )
    for wire in (0, 6, 17, 35, 48):
        with compile_stim_sampler(f"X {wire}\n" + text, seed=11) as sampler:
            # Stim uses the ideal circuit as reference. A deterministic noise
            # instruction below produces the observable flips of interest.
            assert not sampler.sample(shots=4).detectors.any()
        with compile_stim_sampler(f"X_ERROR(1) {wire}\n" + text, seed=12) as sampler:
            batch = sampler.sample(shots=4)
            assert torch.equal(fold(batch.detectors, 24), signs[wire].expand(4, -1))
            assert (batch.observables == int(wire < 7)).all()


def test_hidden_pairs_and_ambiguity() -> None:
    signs = signatures(RotatedSurfaceCode(7), CPU)
    for a, b in [(6, 17), (6, 9), (2, 11)]:
        records = torch.zeros((100, 24), dtype=torch.int8)
        records[:5] = signs[a] ^ signs[b]
        candidates, p = discover(records, signs, (0.0,) * 49)
        assert (a, b) in candidates
        assert p == pytest.approx(0.05)
        assert (len(candidates) > 1) == (a == 2)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_train_surface(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device not available")
    dem = surface_dem(RotatedSurfaceCode(7), (0.02,) * 49)
    train = compile_train(dem, bond=32, device=torch.device(device))
    assert len(train.cores) == 24 and train.peak_bond == 32
    assert train.retained_mass == pytest.approx(1.0)
    compressed = compile_train(dem, bond=24, device=torch.device(device))
    assert 0.99 < compressed.retained_mass < 1
    bits = torch.zeros((4, 24), dtype=torch.int8, device=device)
    assert (train.contract(bits).argmax(1) == 0).all()


def test_policy_and_odd_budget() -> None:
    pytest.importorskip("stim")
    report = surface_study(
        synthetic_twin(49),
        distance=5,
        context=init_torch_distributed(device="cpu"),
        training=256,
        validation=4,
        shots=55,
        bond=8,
        seed=71,
    )
    assert report["enabled"] is False
    assert report["selected_failures"] == report["test"]["baseline_failures"]
    policy = SurfacePolicy(json.loads(json.dumps(report)), device=CPU)
    bits = torch.zeros((4, 24), dtype=torch.int8)
    assert not policy.decode(bits).any()
    candidate = SurfacePolicy(dict(report, enabled=True), device=CPU)
    assert candidate.decode(bits).shape == (4, 1)
