"""Optional FlagOS matching and independent FlagGems packed effect lookup."""

import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")

import numpy as np
import torch

from flagquantum.compute.local import registry
from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.accelerators.effect_lookup import (
    _device_lookup,
    _effect_lookup,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_effect_bytes(device: str) -> None:
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires Metal")
    rng = np.random.default_rng(1729)
    effects = rng.integers(256, size=(137, 73), dtype=np.uint8)
    table = torch.from_numpy(effects.copy()).to(device)
    with _effect_lookup(effects, "numpy", {}) as host:
        assert host is not None
        for order in (1, 2, 4, 5):
            ids = rng.integers(137, size=(513, order * 2))[:, ::2]
            expected = np.bitwise_xor.reduce(effects[ids], axis=1)
            np.testing.assert_array_equal(host(ids), expected)
            np.testing.assert_array_equal(
                _device_lookup(table, ids).cpu().numpy(), expected
            )
    np.testing.assert_array_equal(table.cpu().numpy(), effects)


def test_no_implicit_flagos_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.qec._surgery.accelerators.matching import _FlagOSReplay
    from tests.qec.test_surgery_triton import _square

    def unavailable(device: str) -> None:
        assert device == "flagos"
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(registry, "resolve_platform_device", unavailable)
    with pytest.raises(CapabilityError, match="FlagOS.*provider unavailable"):
        _FlagOSReplay(_square(), (8,), 2, 1)


def test_unavailable_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "flag_gems", None)
    with (
        pytest.raises(CapabilityError, match="packed effect table"),
        _effect_lookup(None, "flaggems", {}),
    ):
        pytest.fail()
    with (
        pytest.raises(CapabilityError, match="unavailable"),
        _effect_lookup(np.zeros((2, 3), dtype=np.uint8), "flaggems", {}),
    ):
        pytest.fail()


@pytest.mark.parametrize("registered", ["mm", "index_select"])
def test_strict_registration(monkeypatch: pytest.MonkeyPatch, registered: str) -> None:
    active = []

    @contextmanager
    def use_gems(**kwargs):
        assert kwargs["include"] == ["index_select"]
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    fake = SimpleNamespace(
        device="cpu",
        use_gems=use_gems,
        all_registered_keys=lambda: (registered,) if active else ("index_select",),
    )
    monkeypatch.setitem(sys.modules, "flag_gems", fake)
    error = "accelerator device" if registered == "index_select" else "did not register"
    with (
        pytest.raises(CapabilityError, match=error),
        _effect_lookup(np.zeros((2, 3), dtype=np.uint8), "flaggems", {}),
    ):
        pytest.fail()
    assert not active


@pytest.mark.gpu
@pytest.mark.parametrize("provider", ["mps_stub", "flaggems"])
def test_effect_estimator(monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    if provider == "mps_stub":
        if not torch.backends.mps.is_available():
            pytest.skip("requires Metal")
        from contextlib import nullcontext

        fake = SimpleNamespace(
            device="mps",
            vendor_name="stub",
            use_gems=lambda **kwargs: nullcontext(),
            all_registered_keys=lambda: ("index_select",),
        )
        monkeypatch.setitem(sys.modules, "flag_gems", fake)
    else:
        from flagquantum.compute.local.flaggems import flaggems_availability

        if not flaggems_availability().available:
            pytest.skip("requires FlagGems")
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=7, gates=2)
    opts = dict(
        expected="0",
        noise=1e-6,
        matching_backend="native",
        shots_by_order=(1, 32, 32, 64, 513),
        certify_triples=True,
        direct_four=True,
        batch_shots=127,
    )
    run = qec.estimate_surgery_stratified
    reference = run(plan, **opts)
    result = run(plan, effect_backend="flaggems", **opts)
    assert result.pop("effect_backend") == "flaggems"
    device = torch.device(result.pop("effect_device"))
    assert device.type != "cpu"
    result.pop("effect_vendor")
    assert result.pop("effect_records") == 513
    assert result == reference
    if device.type not in ("cuda", "flagos", "mps"):
        return
    for pipeline in (False, True):
        resident = run(
            plan,
            effect_backend="flaggems",
            decoder_device=device.type,
            decoder_pipeline=pipeline,
            **opts,
        )
        assert resident.pop("resident_detector_records") == 513
        retries = resident.pop("resident_retry_records")
        assert 0 <= retries <= resident.pop("decoder_fallback_records")
        assert resident.pop("device_counted_records") == 513 - retries
        assert resident.pop("decoder_device") == device.type
        assert resident.pop("decoder_pipeline", False) is pipeline
        assert resident.pop("decoder_records") == resident["total_shots"]
        for key in (
            "effect_backend",
            "effect_vendor",
            "effect_device",
            "effect_records",
        ):
            resident.pop(key)
        assert resident == reference


@pytest.mark.gpu
@pytest.mark.triton
def test_flagos_kernel() -> None:
    if (
        not registry.get_platform_runtime("flagos").installed()
        or os.getenv("TRITON_INTERPRET") == "1"
    ):
        pytest.skip("requires Torch-FL and device execution")
    from tests.qec.test_surgery_triton import _check_device

    _check_device(registry.resolve_platform_device("flagos"))

    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.qec._surgery.accelerators.matching import _FlagOSReplay
    from flagquantum.qec._surgery.decoding.stream import _Stream
    from tests.qec.test_surgery_triton import _square

    graph = _square()
    events = np.array([[3], [5], [15], [0]], dtype=np.uint8)
    replay = _FlagOSReplay(graph, (8,), 2, 1)
    assert replay.device.type == "flagos"
    result, retries = replay.decode(events)
    reference = _Stream(graph, len(events), 2, 1, backend="native")
    assert retries == 2
    np.testing.assert_array_equal(result, reference.decode_packed_record(events, (8,)))
