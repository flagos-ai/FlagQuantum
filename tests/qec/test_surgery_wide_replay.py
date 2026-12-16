"""Real two-Hadamard lanes where renumbering native detectors changes a tie."""

import os

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from flagquantum.qec._surgery import strata
from flagquantum.qec._surgery.accelerator import _TritonReplay
from flagquantum.qec._surgery.graph_cache import _NativeGraph
from flagquantum.qec._surgery.stream import _Stream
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
    from flagquantum.qec._surgery import accelerator
    from flagquantum.qec._surgery.byte_cache import _ByteCache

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
