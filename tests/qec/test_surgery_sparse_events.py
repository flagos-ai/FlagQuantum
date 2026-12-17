"""Incremental native defect lists and bounded exact correction reuse."""

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache
from flagquantum.qec.dem.graph import DecodingGraph
from flagquantum.qec.dem.graph import DecodingGraphEdge as Edge

pytestmark = pytest.mark.unit
ext = pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")


def test_sparse_validation_before_commit():
    graph = DecodingGraph(4, 1, (Edge((1, 4), 0.1, (0,)),))
    s = _Stream(graph, 2, 2, 1, 3, backend="native")
    empty = np.empty((0, 2), np.int64)
    s.push_sparse(empty, 1)
    for pairs in ([[0, 0], [0, 0]], [[1, 1], [0, 0]], [[0, -1]], [[2, 0]], [[1, 2]]):
        with pytest.raises(ValueError, match="sorted unique"):
            s.push_sparse(np.array(pairs, np.int64), 2)
    with pytest.raises(ValueError, match="int64"):
        s.push_sparse(empty.astype(float), 1)
    with pytest.raises(ValueError, match="width"):
        s.push_sparse(empty, -1)
    with pytest.raises(CapabilityError, match="capacity"):
        s.push_sparse(empty, 3)
    assert s.start == s.decisions == 0
    s.push_sparse(np.array([[1, 0]], np.int64), 2)
    s.push_sparse(empty, 1)
    np.testing.assert_array_equal(s.finish(), [[0], [1]])


def test_exact_reuse_collision_and_window_identity():
    # Local positions 0 and 128 select the same slot but flip different labels.
    graph = DecodingGraph(
        258,
        2,
        (
            Edge((0, 258), 0.1, (0,)),
            Edge((128, 258), 0.1, (1,)),
            Edge((129, 258), 0.1, (1,)),
        ),
    )
    cache = _WindowCache(graph)
    pairs = np.array([[0, 0], [1, 0], [2, 128], [3, 0]], np.int64)
    s = _Stream(graph, 5, 2, 1, cache=cache, backend="native")
    s.push_sparse(pairs, 129)
    s.push_sparse(np.array([[4, 0]], np.int64), 129)
    np.testing.assert_array_equal(s.finish(), [[1, 0], [1, 0], [0, 1], [1, 0], [0, 1]])
    stats = s.matching_stats()
    assert stats["reused"] >= 1 and sum(stats.values()) == 10
    assert stats["solves"] >= 3


@pytest.mark.parametrize("capacity", [None, 4])
@pytest.mark.parametrize("budget", [0, 32768])
def test_carry_insertion_cancellation_and_wide_labels(capacity, budget):
    graph = DecodingGraph(
        4,
        90,
        (
            Edge((0, 2), 0.1, (65,)),
            Edge((2, 4), 0.01, (89,)),
        ),
    )
    s = _Stream(
        graph, 4, 2, 1, capacity, cache=_WindowCache(graph, budget), backend="native"
    )
    s.push_sparse(np.array([[0, 0], [1, 0], [2, 0]], np.int64), 2)
    s.push_packed(bytes([1, 1, 0, 0]), (2,))
    out = s.finish()
    np.testing.assert_array_equal(out[:, 65], [1, 1, 1, 0])
    np.testing.assert_array_equal(out[:, 89], [0, 0, 1, 0])
    assert int(out.sum()) == 4
    assert s.matching_stats()["reused"] == int(bool(budget))


@pytest.mark.parametrize("shots", [1, 19, 128])
def test_mixed_sparse_packet_and_dense_against_reference(shots):
    pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    from examples.qec.surgery_throughput import _inputs
    from flagquantum.qec._surgery.decoding.probe import _Program

    p = _Program.gate("inject", 5, 0.003)
    rows = _inputs(p, shots, 2304)
    ref = _Stream(p.graph, shots, 5, 1)
    s = _Stream(p.graph, shots, 5, 1, backend="native")
    for i, row in enumerate(rows):
        ref.push(row)
        if i % 3 == 0:
            s.push_sparse(np.argwhere(row).astype(np.int64), row.shape[1])
        elif i % 3 == 1:
            s.push(row)
        else:
            s.push_packed(
                np.packbits(row, axis=1, bitorder="little").tobytes(), (row.shape[1],)
            )
        assert ref.start == s.start and ref.decisions == s.decisions
    np.testing.assert_array_equal(ref.finish(), s.finish())
    assert sum(s.matching_stats().values()) == shots * s.decisions
