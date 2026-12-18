"""Automatic routing is opt-in and preserves the native estimator."""

import os

import pytest

pytest.importorskip("numpy")

import torch

from flagquantum.qec._surgery.accelerators import scheduling
from flagquantum.qec._surgery.accelerators.matching import _TritonReplay
from flagquantum.qec._surgery.cache.pair_cache import _pair_tables
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

pytestmark = pytest.mark.unit


def _graph() -> DecodingGraph:
    return DecodingGraph(8, 1, (DecodingGraphEdge((0, 8), 0.1, (0,)),))


def test_unavailable_and_small(monkeypatch: pytest.MonkeyPatch) -> None:
    choose = scheduling._select
    monkeypatch.setattr(scheduling, "_candidate", lambda: None)
    assert choose(None, (), 2, 1, 0, 2048).reason == "outside_directed_profile"
    assert choose(_graph(), (8,), 2, 1, 65535, 2048).reason == "small_workload"
    assert choose(_graph(), (8,), 2, 1, 65536, 2047).reason == "small_workload"
    assert choose(_graph(), (4, 4), 2, 1, 65536, 2048).reason == "unsupported_layout"
    assert choose(_graph(), (8,), 2, 1, 65536, 2048).reason == "no_accelerator"
    monkeypatch.setattr(scheduling, "_candidate", lambda: torch.device("mps:0"))
    assert choose(_graph(), (8,), 2, 1, 65536, 2048).reason == "small_metal_batch"


def test_cold_warm_and_retry_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scheduling, "_candidate", lambda: torch.device("cuda:0"))
    before = _pair_tables.info()
    monkeypatch.setattr(_pair_tables, "contains", lambda key: False)
    assert scheduling._select(_graph(), (8,), 2, 1, 65536, 2048).reason == "cold_tables"
    assert before == _pair_tables.info()
    monkeypatch.setattr(_TritonReplay, "_prepare", lambda self: torch.device("cpu"))
    route = scheduling._select(_graph(), (8,), 2, 1, 1048576, 2048)
    assert route.reason == "large_workload"
    assert route.matcher is not None
    route.matcher.records, route.matcher.fallback = 2047, 512
    assert not route.bypass(16)
    route.matcher.records, route.matcher.fallback = 2048, 511
    assert not route.bypass(16)
    route.matcher.fallback += 1
    assert route.bypass(16) and route.bypass(1)
    assert route.cpu_rows == 17


def test_auto_cpu_estimator() -> None:
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=3, gates=2)
    run = qec.estimate_surgery_stratified
    opts = dict(expected="0", noise=1e-6, shots_by_order=(1, 4, 8))
    with pytest.raises(ValueError, match="auto requires native"):
        run(plan, decoder_device="auto", **opts)
    result = run(
        plan,
        decoder_device="auto",
        matching_backend="native",
        decoder_pipeline=True,
        **opts,
    )
    assert result.pop("decoder_device") == "cpu"
    assert result.pop("decoder_auto_reason") == "outside_directed_profile"
    assert result.pop("decoder_auto_cpu_records") == 0
    assert result == run(plan, matching_backend="native", **opts)


@pytest.mark.gpu
def test_cache_routing_and_native_retry_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires hardware")
    device = scheduling._candidate()
    if device is None:
        pytest.skip("requires Metal or CUDA with Triton")
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.experimental import qec
    from flagquantum.qec._surgery.accelerators.metal import _MetalReplay
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=7, gates=2)
    run = qec.estimate_surgery_stratified
    opts = dict(
        expected="0",
        noise=1e-6,
        matching_backend="native",
        direct_four=True,
        batch_shots=8192,
        shots_by_order=(1, 32, 32, 64, 65537),
        decoder_workers=2,
    )
    _pair_tables.clear()
    reference = run(plan, **opts)
    cold = run(plan, decoder_device="auto", **opts)
    assert cold.pop("decoder_device") == "cpu"
    assert cold.pop("decoder_auto_reason") == "cold_tables"
    assert cold.pop("decoder_auto_cpu_records") == 0
    assert cold == reference
    run(plan, decoder_device=device.type, **opts)
    for force in (False, True):
        if force:
            backend = _MetalReplay if device.type == "mps" else _TritonReplay
            monkeypatch.setattr(
                backend,
                "_match",
                lambda self, data: torch.full(
                    (len(data),), -1, dtype=torch.int32, device=data.device
                ),
            )
        before = _pair_tables.info()
        warm = run(plan, decoder_device="auto", decoder_pipeline=True, **opts)
        assert _pair_tables.info()["hits"] == before["hits"] + 1
        assert warm.pop("decoder_device") == device.type
        assert warm.pop("decoder_auto_reason") == "cached_tables"
        assert warm.pop("decoder_pipeline")
        rows = warm.pop("decoder_records")
        retries = warm.pop("decoder_fallback_records")
        bypass = warm.pop("decoder_auto_cpu_records")
        assert rows + bypass == reference["total_shots"]
        if force:
            assert retries == rows and bypass > 0
        else:
            assert retries < rows and not bypass
        assert warm == reference
