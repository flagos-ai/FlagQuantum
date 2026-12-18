"""Real two-Hadamard lanes where renumbering native detectors changes a tie."""

import os

import pytest

pytest.importorskip("numpy")

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec._surgery.accelerators.matching import _TritonReplay
from flagquantum.qec._surgery.cache.graph_cache import _NativeGraph
from flagquantum.qec._surgery.decoding.stream import _Stream
from flagquantum.qec._surgery.estimation import strata
from flagquantum.qec.dem.graph import DecodingGraph

pytestmark = pytest.mark.unit
stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")
pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")


@pytest.fixture(
    params=[(9, (188, 295, 511)), (11, (149, 524, 1024))], ids=["d9", "d11"]
)
def lane(
    request: pytest.FixtureRequest,
) -> tuple[DecodingGraph, tuple[int, ...], NDArray[np.uint8]]:
    from tests.qec.test_surgery_checkpoint import _plan

    distance, detectors = request.param
    plan = _plan(distance, gates=2)
    layout = strata._Layout(plan, 2, 2040, 1e-6, 9, 3, True, faults=(), trace=False)
    layout.matching_backend = "native"
    layout.ideal = stim.Circuit()
    layout.lane_programs = []
    layout.replay_caches = {}
    for event in strata._emit_instructions(plan):
        layout.dispatch(event)
    layout._finish_plan()
    (program,) = layout.lane_programs
    graph = program.graph
    if isinstance(graph, _NativeGraph):
        graph = graph.materialize()
    events = np.zeros((2, graph.num_detectors // 8), dtype=np.uint8)
    for i in detectors:
        events[:, i // 8] |= 1 << (i % 8)
    return graph, program.detector_widths, events


def test_original_numbering_resolves_native_tie(lane) -> None:
    graph, widths, events = lane
    stream = _Stream(graph, len(events), 9, 3, backend="native")
    prediction = stream.decode_packed_record(events, widths)
    assert prediction[:, 1].tolist() == [0, 0]


@pytest.mark.gpu
@pytest.mark.triton
def test_wide_tie_uses_original_graph_then_cached_bit(
    lane, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    from flagquantum.qec._surgery.accelerators import matching as accelerator
    from flagquantum.qec._surgery.cache.byte_cache import _ByteCache

    monkeypatch.setattr(accelerator, "_decision_tables", _ByteCache())
    graph, widths, events = lane
    replay = _TritonReplay(graph, widths, 9, 3)
    assert replay._views is not None and replay._views.other is not None
    assert replay.cache.graph is graph and replay.widths == widths
    actual, retries = replay.decode(events)
    assert retries == len(events)
    assert actual[:, 1].tolist() == [0, 0]
    np.testing.assert_array_equal(actual, replay._retry(events))

    packed = torch.zeros((4096, events.shape[1] + 1), dtype=torch.uint8, device="cuda")
    packed[:, :-1] = torch.from_numpy(events[0]).cuda()
    assert replay.submit_count(packed, 0, pool=None, workers=1, defer=False)() == 0
    assert replay.fallback == len(events) + len(packed)
    packed[:, -1] = 2
    fresh = _TritonReplay(graph, widths, 9, 3)
    assert fresh.submit_count(packed, 0, pool=None, workers=1, defer=False)() == len(
        packed
    )
    assert fresh.fallback == 0 and fresh._decisions is replay._decisions


@pytest.mark.gpu
@pytest.mark.triton
def test_streaming_window_masks_uncommitted_byte(
    lane: tuple[DecodingGraph, tuple[int, ...], NDArray[np.uint8]],
) -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    graph, widths, _ = lane
    replay = _TritonReplay(graph, widths, 11, 6)
    if widths[0] == 120:
        # Each projected round contributes 60 bits. The next four bits
        # in the last byte belong to the following round.
        assert replay._views is not None
        assert replay.plan[3:6].tolist() == [0, 360, 660]
    rng = np.random.default_rng(2041)
    bits = np.zeros((256, graph.num_detectors), dtype=np.uint8)
    rows = np.arange(len(bits))
    bits[rows[:, None], rng.integers(graph.num_detectors, size=(len(bits), 4))] = 1
    for cut in (6, 11):
        bits[rows, sum(widths[:cut]) + rows % 16 - 8] = 1
    events = np.packbits(bits, axis=1, bitorder="little")
    native = _Stream(graph, len(bits), 11, 6, backend="native")
    expected = native.decode_packed_record(events, widths)
    actual, retries = replay.decode(events)
    assert retries < len(events)
    np.testing.assert_array_equal(actual, expected)
