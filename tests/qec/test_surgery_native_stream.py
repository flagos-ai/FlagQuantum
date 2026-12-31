"""Exercise native overlap parity independently of sampled circuit noise."""

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache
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
    from flagquantum.qec._surgery.decoding.probe import _Probe, _Program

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
    record = _measure(*args, backend="native", stim_record=True)
    assert dense["ends"] == packed["ends"] == record["ends"] == [9, 12, 15]
    assert np.shape(packed["samples_ns"]) == (2, 3)
    with pytest.raises(ValueError, match="native"):
        _measure(*args, packed=True)


@pytest.mark.parametrize("shots", [1, 2, 8, 19, 65])
def test_stim_non_aligned_prefixes(shots):
    stim = pytest.importorskip("stim")
    sim = stim.FlipSimulator(batch_size=shots, seed=1234)
    n = 39
    graph = DecodingGraph(n, 1, tuple(Edge((i, n), 0.1, (0,)) for i in range(n)))
    stream = _Stream(graph, shots, 3, 1, backend="native")
    before = 0
    # The final two prefixes both begin partway through a byte.
    for widths in [(3,), (2, 3, 5), (8, 9), (1,), (8,)]:
        sim.do(
            stim.Circuit("R 0\nX_ERROR(0.5) 0\nM 0\nDETECTOR rec[-1]\n") * sum(widths)
        )
        raw = sim.get_detector_flips()
        assert stream.push_stim(sim, widths) == int(raw[before:].sum())
        before = sim.num_detectors
    np.testing.assert_array_equal(stream.finish()[:, 0], raw.sum(axis=0) % 2)


def test_stim_rejects_stale_record_before_mutating():
    stim = pytest.importorskip("stim")
    sim = stim.FlipSimulator(batch_size=1)
    sim.do(stim.Circuit("R 0\nM 0\nDETECTOR rec[-1]\n") * 3)
    stream = _Stream(DecodingGraph(6, 1), 1, 2, 1, backend="native")
    with pytest.raises(ValueError, match="sequence"):
        stream.push_stim(sim, (2,))
    with pytest.raises(ValueError, match="batch size"):
        stream.push_stim(stim.FlipSimulator(batch_size=2), (3,))
    with pytest.raises(ValueError, match="width"):
        stream.push_stim(sim, (4,))
    assert stream.push_stim(sim, (3,)) == 0
    with pytest.raises(ValueError, match="sequence"):
        stream.push_stim(sim, (3,))
    sim.do(stim.Circuit("DETECTOR rec[-1]\n") * 3)
    assert stream.push_stim(sim, (3,)) == 0
    assert not stream.finish().any()


def test_stim_rejects_invalid_row_buffers():
    stream = ext.create_stream(ext.create_graph(2, 9, (), 0), 9, 3, 1, -1)
    with pytest.raises(ValueError, match="number"):
        ext.push_record(stream, (bytes(2),), (2,), 2)
    with pytest.raises(ValueError, match="padding"):
        ext.push_record(stream, (bytes(2), bytes([0, 2])), (2,), 2)
    with pytest.raises(ValueError, match="size"):
        ext.push_record(stream, bytes(3), (2,), 2)
    with pytest.raises((ValueError, BufferError, TypeError)):
        ext.push_record(stream, np.zeros(8, np.uint8)[::2], (2,), 2)
    assert ext.push_record(stream, np.zeros((2, 2), np.uint8), (2,), 2)[-1] == 0


@pytest.mark.parametrize("shots", [1, 17])
def test_long_stim_record_reads_only_new_rows(shots):
    stim = pytest.importorskip("stim")
    sim = stim.FlipSimulator(batch_size=shots, seed=499)
    graph = DecodingGraph(4100, 1, (Edge((4099, 4100), 0.1, (0,)),))
    stream = _Stream(graph, shots, 3, 1, backend="native")
    sim.do(stim.Circuit("R 0\nM 0\n") + stim.Circuit("DETECTOR rec[-1]\n") * 4099)
    assert stream.push_stim(sim, (4099,)) == 0
    sim.do(stim.Circuit("X_ERROR(1) 0\nM 0\nDETECTOR rec[-1]"))
    assert stream.push_stim(sim, (1,)) == shots
    assert stream.finish().all()


def test_wide_matched_paths_use_certified_edges_only():
    # Two unique direct paths cancel label 64. The third pair has a
    # cheaper two-edge path. Detector 7 must match to the boundary.
    edges = (
        (0, 1, 1.0, (0, 64)),
        (1, 2, 9.0, ()),
        (2, 3, 1.0, (64,)),
        (3, 4, 9.0, ()),
        (4, 5, 1.0, (63,)),
        (4, 6, 4.0, (2,)),
        (5, 6, 1.0, ()),
        (6, 7, 9.0, ()),
        (7, 8, 1.0, (3,)),
    )
    for budget in (0, 100):
        graph = ext.create_graph(8, 65, edges, budget)
        stream = ext.create_stream(graph, 1, 2, 1, -1)
        ext.push_packet(stream, bytes([0b11011111]), (8,), False)
        result = ext.advance_stream(stream)[-1]
        assert [i for i, bit in enumerate(result) if bit] == [0, 3, 63]


@pytest.mark.parametrize("widths", [(64, 65, 71), (7, 129, 64), (128, 64, 8)])
def test_packed_stream_word_boundaries(widths):
    # Every event has one boundary correction with its own logical bit.
    n = sum(widths)
    edges = tuple((i, n, 1.0, (i,)) for i in range(n))
    graph = ext.create_graph(n, n, edges, 2 * n)
    stream = ext.create_stream(graph, 3, 2, 1, -1)
    bits = np.random.default_rng(19).integers(0, 2, (3, n), dtype=np.uint8)
    bits[0] = 0
    bits[1] = 1
    ext.push_packet(
        stream, np.packbits(bits, axis=1, bitorder="little").tobytes(), widths, False
    )
    result = np.frombuffer(ext.advance_stream(stream)[-1], np.uint8)
    np.testing.assert_array_equal(result.reshape(3, n), bits)


@pytest.mark.parametrize("change", ["labels", "weights", "boundary", "order"])
def test_translated_windows_match_uncached_positions(change: str) -> None:
    # Each committed pair of rounds has two equal-cost routes to the boundary.
    # A later position can change both the optimum and the labels on a tied path.
    edges = []
    count = 20
    for start in range(0, count, 4):
        local = [(0, 1, 1, ()), (0, 2, 1, ()), (1, 4, 1, (0,)), (2, 4, 1, (69,))]
        if start == 12:
            if change == "labels":
                local[2] = (1, 4, 1, (67,))
            elif change == "weights":
                local[0] = (0, 1, 3, ())
            elif change == "boundary":
                local[0] = (0, 4, 1, (30,))
            else:
                local[:2] = reversed(local[:2])
        for a, b, weight, labels in local:
            edges.append((start + a, count if b == 4 else start + b, weight, labels))

    def decode(budget: int) -> bytes:
        graph = ext.create_graph(count, 70, tuple(edges), budget)
        state = ext.create_stream(graph, 1, 3, 2, -1)
        ext.push_packet(state, bytes([0x11, 0x11, 0x01]), (2,) * 10, False)
        return ext.advance_stream(state)[-1]

    assert decode(40) == decode(0)
