"""Real embedded GPU projection, adaptive selection and CPU routing checks."""

from __future__ import annotations

import sys

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.simulation.stabilizer._embedded_sampler import (
    _EmbeddedDetectorSampler,
    _EmbeddedSampler,
)

pytestmark = pytest.mark.integration
native = pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")


def test_auto_dem_switch_and_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_STABILIZER_DETECTORS", "auto")
    for noise, expected in [
        ("X_ERROR(0.001) 0", "dem"),
        ("X_ERROR(0.35) 0", "frame"),
        ("E(0.01) X0\nELSE_CORRELATED_ERROR(0.02) X1", "frame"),
    ]:
        text = noise + "\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-2]"
        stream = _EmbeddedDetectorSampler(text, 73, 1, 1)
        for n, route in [(8191, "frame"), (1, expected), (4097, expected)]:
            det, obs = stream.sample(n)
            assert torch.equal(det, obs)
            assert native.frame_route(stream._handle) == route


def test_auto_sparse_limits_propagated_density(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_STABILIZER_SPARSE", "auto")
    for p, expected in [(0.002, "sparse"), (0.008, "frame")]:
        ops = (
            ("PAULI_CHANNEL_1", (0, 1), (p, 0.0, 0.0)),
            ("CX", (0, 1), None),
            ("M", (0, 1), None),
        )
        sampler = _EmbeddedSampler(ops, 41, 2)
        assert native.frame_route(sampler._handle) == expected
        out = sampler.sample(32769)
        assert abs(float(out[:, 1].float().mean()) - 2 * p * (1 - p)) < 0.004


def test_gpu_rejects_noise_before_launch() -> None:
    source = native.prepare("X_ERROR(0.01) 0\nM 0", 17)
    with pytest.raises(ValueError, match="noiseless"):
        native.projection(source)


def test_bad_device_is_not_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_STABILIZER_DEVICE", "invalid")
    with pytest.raises(CapabilityError, match="FQ_STABILIZER_DEVICE"):
        _EmbeddedSampler((("M", (0,), None),), 123, 1)


def test_numa_requires_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform.startswith("linux"):
        pytest.skip("non-Linux refusal")
    monkeypatch.setenv("FQ_STABILIZER_NUMA", "spread")
    with pytest.raises(RuntimeError, match="requires Linux"):
        native.prepare("M 0", 1)


@pytest.fixture(params=["mps", "cuda"])
def accelerator(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    device = str(request.param)
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setenv("FQ_STABILIZER_DEVICE", device)
    return device


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 7, 8, 9, 33, 65, 129])
def test_projection_byte_order_and_masks(accelerator: str, width: int) -> None:
    wires = tuple(range(width))
    ops = (
        (("H", (0,), None),)
        + tuple(("CX", (0, q), None) for q in range(1, width))
        + (("M", wires, None),)
    )
    left = _EmbeddedSampler(ops, 982, width)
    right = _EmbeddedSampler(ops, 982, width)
    for shots in (17, 1025, 513):
        data = left.sample(shots)
        packed = right.sample(shots, bit_packed=True)
        expanded = (
            (packed.unsqueeze(-1) >> torch.arange(8, dtype=torch.uint8)) & 1
        ).flatten(1)
        assert torch.equal(data, expanded[:, :width].bool())
        assert not expanded[:, width:].any()
        assert (data == data[:, :1]).all()
        assert data.any() and not data.all()


@pytest.mark.gpu
def test_gpu_feedback_reset_and_reference(accelerator: str) -> None:
    ops = (
        ("H", (0,), None),
        ("M", (0,), None),
        ("CX", (-1, 1), None),
        ("M", (1,), None),
        ("R", (0,), None),
        ("H", (0,), None),
        ("M", (0,), None),
        ("X", (1,), None),
        ("M", (1,), None),
    )
    a, b, c, d = _EmbeddedSampler(ops, 19, 4).sample(8193).T
    assert torch.equal(a, b) and torch.equal(b, ~d)
    assert abs(float((a ^ c).float().mean()) - 0.5) < 0.04


@pytest.mark.gpu
def test_gpu_public_compiled_measurements(accelerator: str) -> None:
    from flagquantum.dynamic import DynamicCircuit

    sampler = DynamicCircuit(2).x(0).measure(1).measure(0).compile_sampler(seed=42)
    assert sampler.sample(11, bit_packed=True).tolist() == [[2]] * 11


@pytest.mark.gpu
def test_metal_auto_crossover(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable")
    monkeypatch.setenv("FQ_STABILIZER_DEVICE", "auto")
    monkeypatch.setenv("FQ_STABILIZER_THREADS", "1")
    ops = (("H", (0,), None), ("H", (1,), None)) * 8193 + (
        ("M", tuple(range(128)), None),
    )
    sampler = _EmbeddedSampler(ops, 12, 128)
    assert not sampler.sample(17)[:, 2:].any()
    assert sampler._gpu is None
    assert not sampler.sample(65536, bit_packed=True)[:, 1:].any()
    assert sampler._gpu is not None


@pytest.mark.gpu
def test_projection_words_reference_and_independence(accelerator: str) -> None:
    # All 65 independent axis bits contribute to the last parity. Also
    # read the high word separately, so discarding it cannot pass the test.
    wires = tuple(range(66))
    ops = (("X", (65,), None), ("H", wires[:-1], None))
    ops += tuple(("CX", (q, 65), None) for q in range(65))
    ops += (("M", wires, None),)
    sampler = _EmbeddedSampler(ops, 254, 66)
    records = sampler.sample(8193)
    assert ((records.sum(1) & 1) == 1).all()
    assert (records.float().mean(0) - 0.5).abs().max() < 0.04
    assert (records[:, 0] ^ records[:, 64]).any()


@pytest.mark.gpu
def test_gpu_tiled_repeated_measurement(accelerator: str) -> None:
    # More than 16 MiB of unpacked records forces a second launch.
    ops = (("H", (0,), None), ("M", (0,) * 257, None))
    records = _EmbeddedSampler(ops, 41, 257).sample(65537)
    assert (records == records[:, :1]).all()
    assert records.any() and not records.all()
