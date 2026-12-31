"""Native window preparation uses topology and detector widths alone."""

from collections import Counter

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.qec._surgery.decoding.probe import _Probe, _Program
from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache
from flagquantum.qec.dem.graph import DecodingGraph
from flagquantum.qec.dem.graph import DecodingGraphEdge as Edge

pytestmark = pytest.mark.unit
pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")


def boundary_graph(size: int) -> DecodingGraph:
    return DecodingGraph(
        size, 1, tuple(Edge((i, size), 0.1, (0,)) for i in range(size))
    )


@pytest.mark.parametrize("budget,prepared", [(0, 0), (1, 0), (2, 1), (4, 2), (7, 4)])
def test_prefix_respects_retention_and_drain(budget: int, prepared: int) -> None:
    graph = boundary_graph(4)
    cache = _WindowCache(graph, budget)
    s = _Stream(graph, 1, 2, 1, 2, cache=cache, backend="native")
    assert s.prewarm((1,) * 4) == (0, prepared)
    assert s.prewarm((1,) * 4) == (prepared, 0)
    assert s.start == s.decisions == s.peak_columns == s.peak_rounds == 0
    assert not any(s.matching_stats().values())
    s.push_packed(bytes([7]), (1,) * 4)
    np.testing.assert_array_equal(s.finish(), [[1]])
    assert cache.local.hits == 2 * prepared
    assert cache.local.builds == s.decisions == 4


def test_long_schedule_keeps_last_commit_and_drain() -> None:
    s = _Stream(boundary_graph(70), 1, 2, 1, backend="native")
    assert s.prewarm((1,) * 70) == (0, 64)
    s.push_packed(bytes(9), (1,) * 69)
    builds = s.cache.local.builds
    s.push_packed(bytes([1]), (1,))
    assert s.finish().item() == 1
    assert s.cache.local.builds == builds
    assert s.cache.local.hits == 64
    assert s.cache.local.builds == 70


def test_delayed_reach_and_empty_rounds() -> None:
    graph = DecodingGraph(4, 1, (Edge((0, 3), 0.1, (0,)), Edge((3, 4), 0.01, ())))
    s = _Stream(graph, 1, 2, 1, backend="native")
    widths = (0, 1, 1, 1, 1)
    assert s.prewarm(widths) == (0, 4)
    s.push_packed(bytes([1]), widths[:-1])
    assert s.decisions == 0
    s.push_packed(bytes([1]), (1,))
    np.testing.assert_array_equal(s.finish(), [[1]])
    assert s.cache.local.hits == s.cache.local.builds == 4


def test_schedule_validation_precedes_compilation() -> None:
    s = _Stream(boundary_graph(4), 1, 2, 1, backend="native")
    for widths in ((1, 1, 1), (1, 1, -1), (1, 1, 3)):
        with pytest.raises(ValueError):
            s.prewarm(widths)
    assert s.prewarm((1,) * 4) == (0, 4)
    s.push_packed(bytes([0]), (1,))
    with pytest.raises(ValueError, match="started"):
        s.prewarm((1,) * 4)


@pytest.mark.parametrize("backend", ["native", "fused"])
def test_prepared_probe_uses_only_hits(backend: str) -> None:
    pytest.importorskip("stim")
    if backend == "fused":
        pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")
    p = _Program.gate("inject", 3, 0.001)
    p.backend = backend
    probe = _Probe(p, 19, 123, 9, 3, Counter())
    built = p.cache.local.builds
    assert built > 0 and not probe.counts
    assert probe.decoder.decisions == probe.offset == 0
    probe.advance(len(p.rounds), {})
    result = probe.finish()
    assert (
        built == p.cache.local.hits == p.cache.local.builds == probe.decoder.decisions
    )
    p.cache = _WindowCache(p.graph, 0)
    cold = _Probe(p, 19, 123, 9, 3, Counter())
    cold.advance(len(p.rounds), {})
    np.testing.assert_array_equal(result, cold.finish())
    assert cold.counts == probe.counts
