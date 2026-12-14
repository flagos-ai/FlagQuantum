"""Window-local matching across disconnected detector subgraphs."""

import numpy as np
import pytest

from flagquantum.qec._surgery.stream import _Stream, _WindowCache
from flagquantum.qec.dem.graph import DecodingGraph
from flagquantum.qec.dem.graph import DecodingGraphEdge as Edge

pytestmark = pytest.mark.unit
pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")


def replay(graph, rows, capacity=None, budget=32768):
    stream = _Stream(
        graph,
        len(rows),
        2,
        1,
        capacity,
        cache=_WindowCache(graph, budget),
        backend="native",
    )
    if capacity is None:
        stream.push_sparse(np.argwhere(rows).astype(np.int64), graph.num_detectors)
    else:
        stream.push(rows)
    return stream.finish(), stream


@pytest.mark.parametrize("capacity", [None, 4])
@pytest.mark.parametrize("labels", [2, 97])
def test_virtual_boundary_partial_reuse_and_shared_parity(capacity, labels):
    top = labels - 1
    graph = DecodingGraph(
        4,
        labels,
        (
            Edge((0, 2), 0.01, ()),
            Edge((1, 3), 0.01, ()),
            Edge((0, 4), 0.1, (top,)),
            Edge((1, 4), 0.1, (top,)),
            Edge((3, 4), 0.1, (0,)),
        ),
    )
    rows = np.array([[1, 1, 0, 0], [1, 0, 0, 1], [1, 0, 0, 1]], np.uint8)
    out, s = replay(graph, rows, capacity)
    expected = np.zeros((3, labels), np.uint8)
    expected[1:, [0, top]] = 1
    np.testing.assert_array_equal(out, expected)
    assert s.matching_stats() == dict(solves=2, reused=1, empty=0)
    assert s.component_stats() == dict(
        component_solves=3, component_hits=3, partial_windows=1, direct_pairs=0
    )
    ref, uncached = replay(graph, rows, capacity, 0)
    np.testing.assert_array_equal(ref, expected)
    assert uncached.component_stats()["component_hits"] == 0


@pytest.mark.parametrize("weight,fast", [(1, 1), (2, 0), (3, 0)])
def test_direct_pair_only_for_strict_bound(weight, fast):
    # Equal paths can have different labels. Preserve Blossom's tie decision.
    graph = DecodingGraph(
        3,
        70,
        (
            Edge((0, 1), 0.25, (0,)),
            Edge((1, 2), 0.25, (1,)),
            Edge((0, 2), 1 / (1 + 3**weight), (69,)),
            Edge((1, 3), 1 / 28, ()),
        ),
    )
    rows = np.array([[1, 0, 1]], np.uint8)
    out, s = replay(graph, rows)
    np.testing.assert_array_equal(out, replay(graph, rows, budget=0)[0])
    assert s.component_stats()["direct_pairs"] == fast


def test_disconnected_odd_components_cannot_cancel():
    graph = DecodingGraph(4, 1, (Edge((0, 1), 0.25, ()), Edge((2, 3), 0.25, ())))
    stream = _Stream(graph, 1, 2, 1, backend="native")
    stream.push(np.array([[1, 0, 1, 0]], np.uint8))
    for _ in range(2):
        with pytest.raises(ValueError, match="perfect matching"):
            stream.finish()


@pytest.mark.parametrize("labels", [3, 80])
def test_interleaved_equal_weight_components(labels):
    edges = []
    for i in range(8):
        edges.append(Edge((i, 8), 0.25, (i % labels,)))
        for j in range(i + 2, 8, 2):
            edges.append(Edge((i, j), 0.25, ((i + j) % labels,)))
    graph = DecodingGraph(8, labels, tuple(edges))
    rows = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
    out, _ = replay(graph, rows)
    np.testing.assert_array_equal(out, replay(graph, rows, budget=0)[0])


@pytest.mark.parametrize("capacity", [None, 4])
def test_direct_pairs_cancel_overlap_and_shared_logical_label(capacity):
    graph = DecodingGraph(
        4,
        70,
        (
            Edge((0, 2), 0.25, (69,)),
            Edge((1, 3), 0.25, (69,)),
            Edge((2, 4), 0.1, (1,)),
            Edge((3, 4), 0.1, (2,)),
        ),
    )
    stream = _Stream(graph, 1, 2, 1, capacity, backend="native")
    for _ in range(2):
        stream.push(np.ones((1, 2), np.uint8))
    assert not stream.finish().any()
    assert stream.component_stats()["direct_pairs"] == 2
    assert stream.matching_stats()["empty"] == 1
