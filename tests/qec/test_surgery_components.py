"""Window-local matching across disconnected detector subgraphs."""

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache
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


@pytest.mark.parametrize("capacity", [None, 6])
def test_adaptive_matching_across_shared_window(capacity: int | None) -> None:
    graph = DecodingGraph(
        6,
        70,
        tuple(Edge((i, 6), 0.1, (i,)) for i in range(6))
        + (Edge((0, 3), 0.25, (69,)), Edge((1, 4), 0.25, (69,))),
    )
    cache = _WindowCache(graph)

    def run(indices: list[int], shots: int = 1) -> dict[str, int]:
        rows = np.zeros((shots, 6), np.uint8)
        rows[:, indices] = 1
        s = _Stream(graph, shots, 2, 1, capacity, cache=cache, backend="native")
        s.push(rows)
        np.testing.assert_array_equal(s.finish(), replay(graph, rows, capacity, 0)[0])
        return s.component_stats()

    # Separate singletons have no direct pair. Keep one full cache key.
    for indices in ([0, 1], [0, 1, 2]):
        assert run(indices)["component_solves"] == 1
        assert run(indices)["component_hits"] == 1

    # The same detectors in a batch can reuse singleton corrections.
    batch = run([0, 1, 2], 3)
    assert batch["component_solves"] == 3
    assert batch["component_hits"] == 6

    # A single shot can still benefit from an independent direct pair.
    mixed = run([0, 1, 3])
    assert mixed["direct_pairs"] == 1
    assert mixed["component_hits"] == mixed["partial_windows"] == 1
    assert run([0, 1, 2])["component_hits"] == 1


def test_shared_scratch_after_failed_component() -> None:
    graph = DecodingGraph(4, 1, (Edge((0, 1), 0.25, (0,)), Edge((2, 3), 0.25, ())))
    cache = _WindowCache(graph)
    failed = _Stream(graph, 2, 2, 1, cache=cache, backend="native")
    failed.push(np.array([[1, 0, 1, 0], [0, 0, 0, 0]], np.uint8))
    with pytest.raises(ValueError, match="perfect matching"):
        failed.finish()
    fresh = _Stream(graph, 1, 2, 1, cache=cache, backend="native")
    fresh.push(np.ones((1, 4), np.uint8))
    np.testing.assert_array_equal(fresh.finish(), [[1]])
    assert fresh.component_stats()["direct_pairs"] == 2
