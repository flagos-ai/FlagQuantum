"""Exercise native overlap parity independently of sampled circuit noise."""

import numpy as np
import pytest

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.stream import _Stream, _WindowCache
from flagquantum.qec.dem.graph import DecodingGraph
from flagquantum.qec.dem.graph import DecodingGraphEdge as Edge

pytestmark = pytest.mark.unit
ext = pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")


@pytest.mark.parametrize("width", [63, 64, 129])
def test_every_carry_destination(width):
    # A dropped carry leaves a fired detector for the next window. Its
    # only remaining edge goes to the boundary and flips the logical bit.
    graph = DecodingGraph(
        2 * width,
        1,
        tuple(Edge((i, width + i), 0.1) for i in range(width))
        + tuple(Edge((width + i, 2 * width), 0.01, (0,)) for i in range(width)),
    )
    stream = _Stream(graph, width, 2, 1, 2 * width, backend="native")
    events = np.eye(width, dtype=np.uint8)
    stream.push(events)
    stream.push(events)
    assert stream.start == width
    assert not stream.finish().any()
    assert stream.decisions == 2


def test_delayed_commit_and_wide_logical_labels():
    graph = DecodingGraph(3, 130, (Edge((0, 2), 0.1, (0, 63, 64, 129)),))
    cache = _WindowCache(graph, edge_budget=0)
    stream = _Stream(graph, 1, 2, 1, cache=cache, backend="native")
    row = np.ones((1, 1), np.uint8)
    stream.push(row)
    row.fill(0)
    stream.push(row)
    assert stream.start == 0
    row.fill(1)
    stream.push(row)
    assert stream.peak_rounds == stream.peak_columns == 3
    assert stream.start == 2
    result = stream.finish()
    assert np.flatnonzero(result).tolist() == [0, 63, 64, 129]
    assert cache.local.hits == 0 and cache.local.builds == 3
    np.testing.assert_array_equal(result, stream.finish())


def test_native_input_checks_and_capacity():
    graph = DecodingGraph(2, 1)
    stream = _Stream(graph, 1, 2, 1, 1, backend="native")
    with pytest.raises(ValueError, match="binary"):
        stream.push(np.full((1, 1), 2, np.uint8))
    with pytest.raises(ValueError, match="incomplete"):
        stream.finish()
    stream.push(np.zeros((1, 1), np.uint8))
    with pytest.raises(CapabilityError, match="capacity"):
        stream.push(np.zeros((1, 1), np.uint8))
    with pytest.raises(ValueError, match="too many"):
        stream.push(np.zeros((1, 2), np.uint8))
    stream = _Stream(graph, 1, 2, 1, backend="native")
    stream.push(np.ones((1, 2), np.uint8))
    with pytest.raises(ValueError, match="isolated"):
        stream.finish()


def test_native_shape_and_graph_lifetime():
    stream = ext.create_stream(ext.create_graph(1, 1, (), 0), 2, 2, 1, -1)
    with pytest.raises(ValueError, match="binary"):
        ext.advance_stream(stream, bytes(1), 1)
    ext.advance_stream(stream, bytes(2), 1)
    assert ext.advance_stream(stream)[-1] == bytes(2)


@pytest.mark.parametrize("by_detector", [False, True])
@pytest.mark.parametrize("shots", [1, 8, 17])
def test_packed_rounds_cross_bytes_and_packets(shots, by_detector):
    graph = DecodingGraph(21, 1, tuple(Edge((i, 21), 0.1, (0,)) for i in range(21)))
    data = np.random.default_rng(2026).integers(2, size=(shots, 21), dtype=np.uint8)
    dense = _Stream(graph, shots, 3, 1, backend="native")
    packed = _Stream(graph, shots, 3, 1, 14, backend="native")
    pos = 0
    for widths in [(3, 5), (2, 7, 1, 3)]:
        block = data[:, pos : pos + sum(widths)]
        raw = np.packbits(block.T if by_detector else block, axis=1, bitorder="little")
        packed.push_packed(raw.tobytes(), widths, by_detector=by_detector)
        for width in widths:
            dense.push(data[:, pos : pos + width])
            pos += width
        for field in ("start", "decisions", "peak_columns", "peak_rounds"):
            assert getattr(packed, field) == getattr(dense, field)
    np.testing.assert_array_equal(dense.finish(), packed.finish())
    np.testing.assert_array_equal(packed.finish()[:, 0], data.sum(axis=1) % 2)


def test_malformed_packet_and_capacity_do_not_commit_a_prefix():
    stream = _Stream(DecodingGraph(9, 1), 3, 2, 1, 4, backend="native")
    with pytest.raises(ValueError, match="size"):
        stream.push_packed(bytes(3), (4, 5))
    with pytest.raises(ValueError, match="padding"):
        stream.push_packed(bytes([0, 0, 0, 0, 0, 2]), (4, 5))
    with pytest.raises(ValueError, match="padding"):
        stream.push_packed(bytes([0, 8]), (2,), by_detector=True)
    with pytest.raises(ValueError, match="negative"):
        stream.push_packed(b"", (1, -1))
    with pytest.raises(ValueError, match="too many"):
        stream.push_packed(bytes(6), (4, 6))
    with pytest.raises(CapabilityError, match="capacity"):
        stream.push_packed(bytes(6), (2, 2, 5))
    stream.push_packed(bytes(6), (2, 2, 2, 2, 1))
    assert stream.start == 8 and stream.peak_columns == 4
    assert not stream.finish().any()


@pytest.mark.parametrize("shots", [1, 19])
def test_packed_vm_prefixes_and_faults(shots):
    from collections import Counter

    pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    from flagquantum.qec._surgery.probe import _Probe, _Program

    program = _Program.gate("inject", 5, 0.003)
    dense = _Probe(program, shots, 812, 5, 1, Counter())
    program.backend = "native"
    packed = _Probe(program, shots, 812, 5, 1, Counter())
    for duration in (2, 8, len(program.rounds) - 10):
        for probe in (dense, packed):
            probe.advance(duration, {0: [("X", 0)]})
        assert dense.counts == packed.counts
        for field in ("start", "decisions", "peak_columns", "peak_rounds"):
            assert getattr(dense.decoder, field) == getattr(packed.decoder, field)
    np.testing.assert_array_equal(dense.finish(), packed.finish())
    assert dense.counts == packed.counts


def test_prepacked_calibration_preserves_decision_times():
    pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    from examples.qec.surgery_calibrate import _measure

    args = (3, 9, 3, 0.001, 2, 1, 2026)
    dense = _measure(*args, backend="native")
    packed = _measure(*args, backend="native", packed=True)
    assert dense["ends"] == packed["ends"] == [9, 12, 15]
    assert np.shape(packed["samples_ns"]) == (2, 3)
    with pytest.raises(ValueError, match="native"):
        _measure(*args, packed=True)
