"""Check committed edges, latency ordering and routed logical channels."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from examples.qec.surgery_channel import _window
from examples.qec.surgery_runtime import _run
from examples.qec.surgery_stream import _online, _Stream
from examples.qec.surgery_transport import _Hardware
from flagquantum.errors import CapabilityError
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dest", [1, 3])
def test_commit_and_carry_to_retained_or_unseen_detector(dest: int) -> None:
    pytest.importorskip("pymatching")
    graph = DecodingGraph(
        4,
        1,
        (DecodingGraphEdge((0, dest), 0.1, (0,)), DecodingGraphEdge((dest, 4), 0.001)),
    )
    s = _Stream(graph, 2, 2, 1)
    events = np.zeros((2, 4), dtype=np.uint8)
    events[0, [0, dest]] = 1
    s.push(events[:, :1])
    assert s.decisions == 0
    s.push(events[:, 1:2])
    if dest == 1:
        assert s.decisions == 1 and s.start == 1 and len(s.queue) == 1
        assert s.frame[:, 0].tolist() == [1, 0]
    else:
        assert s.decisions == 0 and s.start == 0 and not s.frame.any()
    for i in [2, 3]:
        s.push(events[:, i : i + 1])
        assert s.frame[:, 0].tolist() == [int(i >= dest), 0]
    assert s.peak_rounds == dest + 1
    assert s.finish()[:, 0].tolist() == [1, 0]
    assert not s.queue


def test_bad_stream_input() -> None:
    graph = DecodingGraph(2, 1, ())
    s = _Stream(graph, 1, 3, 1)
    with pytest.raises(ValueError, match="binary"):
        s.push(np.array([[2]], dtype=np.uint8))
    with pytest.raises(ValueError, match="incomplete"):
        s.finish()


def test_online_correction_keeps_long_logical_labels() -> None:
    pytest.importorskip("pymatching")
    c = stim.Circuit(
        "R 0\nX_ERROR(0.2) 0\nM 0\nDETECTOR rec[-1]\nTICK\nDETECTOR rec[-1]\nTICK\nOBSERVABLE_INCLUDE(9) rec[-1]"
    )
    for window in [2, 10]:
        result = _online(c, 256, 14, window, 1)
        assert result.shape == (256, 10)
        assert not result.any()


@pytest.mark.parametrize("d", [3, 5])
def test_routed_channel_moves_target_back(d: int) -> None:
    hw = _Hardware(swap_error=0.001)
    c = _window(3, (("h", (0,)), ("cx", (0, 2))), d, 0.001, hardware=hw)
    hops = hw.hops(3, 0, 2)
    transfers = [op for op in c.flattened() if op.tag == "transfer"]
    assert len(transfers) == hops == 8
    assert all(len(op.targets_copy()) == 2 * d * d for op in transfers)
    assert c.num_ticks == 6 * d + hops
    c.detector_error_model(decompose_errors=True)
    ideal = c.without_noise()
    samples = ideal.compile_sampler(seed=4).sample(16)
    det, obs = ideal.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=samples, separate_observables=True
    )
    assert not det.any() and not obs.any()


def test_injection_latency_cost_depends_on_guard() -> None:
    hardware = _Hardware(feedback_cycles=4, swap_error=0)
    r = _run(fq.Circuit(2).h(0).cx(0, 1).t(1), 3, 0, 64, 321, hardware=hardware)
    branches = 1 + r["feedback"][0]["guard_true"] / 64
    assert r["mean_controller_cycles"] == 4 * branches
    hops = hardware.hops(2, 0, 1) + hardware.hops(2, 1, 2) * branches
    assert r["mean_transfer_cycles"] == hops
    assert r["mean_cycles"] == 18 + hops + 19 * branches
    assert r["mean_state_fidelity"] == pytest.approx(1)
    assert (
        sum(w["shots"] for w in r["windows"] if "controller_cycles" in w)
        == branches * 64
    )


def test_blocked_port_rejected() -> None:
    hardware = _Hardware(swap_error=0.001, blocked=frozenset({(0, 1)}))
    with pytest.raises(CapabilityError, match="path"):
        _run(fq.Circuit(1).t(0), 3, 0, 1, 0, hardware=hardware)


@pytest.mark.parametrize("window,commit", [(0, 1), (1, 1), (2, 0), (2, 3)])
def test_reject_bad_schedule(window: int, commit: int) -> None:
    with pytest.raises(ValueError, match="commit"):
        _Hardware(window, commit)


def test_unified_run_with_online_routing() -> None:
    pytest.importorskip("pymatching")
    from examples.qec.surgery_runtime import run

    result = run(
        fq.Circuit(1).h(0).t(0), shots=10, window=9, route=True, feedback_cycles=2
    )
    assert result["decoder"] == "sliding_pymatching"
    assert result["commit_rounds"] == 3
    assert result["windows"][0]["commits_before_flush"] > 0
    assert result["mean_controller_cycles"] >= 2
    assert result["mean_transfer_cycles"] > 0
    assert 0 <= result["mean_state_fidelity"] <= 1 + 1e-12


def test_ambiguous_future_edges_delay_commit() -> None:
    pytest.importorskip("pymatching")
    # Only a future detector distinguishes the two possible corrections.
    graph = DecodingGraph(
        4,
        1,
        (
            DecodingGraphEdge((0, 2), 0.1, (0,)),
            DecodingGraphEdge((0, 3), 0.05),
            DecodingGraphEdge((2, 4), 0.001),
            DecodingGraphEdge((3, 4), 0.001),
        ),
    )
    stream = _Stream(graph, 2, 2, 1)
    events = np.array([[1, 0, 1, 0], [1, 0, 0, 1]], dtype=np.uint8)
    for i in range(3):
        stream.push(events[:, i : i + 1])
        assert stream.start == 0
    stream.push(events[:, 3:])
    assert stream.finish()[:, 0].tolist() == [1, 0]
