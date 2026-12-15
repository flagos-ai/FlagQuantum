"""Parity checks for complete packed records and causal window commits."""

import numpy as np
import pytest

from flagquantum.qec._surgery.stream import _Stream, _WindowCache
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

pytestmark = pytest.mark.unit
pytest.importorskip("pymatching")


def _reference(
    graph: DecodingGraph,
    widths: tuple[int, ...],
    bits: np.ndarray,
    window: int,
    commit: int,
) -> np.ndarray:
    decoder = _Stream(graph, len(bits), window, commit)
    start = 0
    for width in widths:
        decoder.push(bits[:, start : start + width])
        start += width
    return decoder.finish()


@pytest.mark.parametrize("widths", [(8, 16, 8, 8, 8), (8,) * 6, (7, 9, 3, 4, 8, 17)])
@pytest.mark.parametrize("window,commit", [(2, 1), (3, 2), (7, 3)])
def test_complete_record_matches_round_stream(
    widths: tuple[int, ...], window: int, commit: int
) -> None:
    n = sum(widths)
    edges = [DecodingGraphEdge((i, n), 0.001, (i % 3,)) for i in range(n)]
    # A long edge defers the first commit and can force several decisions
    # at one right cut. Some corrections toggle a shared destination byte.
    edges.extend(DecodingGraphEdge((i, i + 1), 0.08) for i in range(n - 1))
    edges.extend(DecodingGraphEdge((i, i + 26), 0.13, (1,)) for i in range(6))
    graph = DecodingGraph(n, 3, tuple(edges))
    rng = np.random.default_rng(771)
    bits = (rng.random((257, n)) < 0.07).astype(np.uint8)
    bits[:4] = 0
    bits[1, -1] = 1
    bits[2, [0, 1, 26, 27]] = 1
    bits[3, [2, 3, 28, 29, 30]] = 1
    expected = _reference(graph, widths, bits, window, commit)
    storage = np.zeros((len(bits), n // 8 + 2), dtype=np.uint8)
    packed = storage[:, 1:-1]
    packed[:] = np.packbits(bits, axis=1, bitorder="little")
    original = storage.copy()
    actual = _Stream(graph, len(bits), window, commit).decode_packed_record(
        packed, widths
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(storage, original)


def test_empty_windows_and_isolated_padding(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = DecodingGraph(24, 1, (DecodingGraphEdge((9, 24), 0.01, (0,)),))
    cache = _WindowCache(graph)
    compiled = cache.get(0, 24, 24)
    calls = []

    def decode(bits, **kwargs):
        calls.append((bits.shape, kwargs))
        return compiled.decode(bits, **kwargs)

    monkeypatch.setattr(cache, "get", lambda *args: compiled._replace(decode=decode))
    events = np.zeros((5, 3), dtype=np.uint8)
    widths = (8, 8, 8)

    def run():
        return _Stream(graph, len(events), 4, 1, cache=cache).decode_packed_record(
            events, widths
        )

    assert not run().any() and not calls
    events[3, 1] = 2
    np.testing.assert_array_equal(run()[:, 0], [0, 0, 0, 1, 0])
    assert calls == [((1, 2), {"bit_packed_shots": True})]
    for column, value in ((1, 4), (2, 1)):
        events[0, column] = value
        with pytest.raises(ValueError, match="active isolated detector"):
            run()
        events[0, column] = 0
    with pytest.raises(ValueError, match="incomplete detector stream"):
        _Stream(graph, 5, 4, 1).decode_packed_record(events[:, :2], widths)


@pytest.mark.parametrize("backend", ["pymatching", "native"])
def test_two_corrections_in_one_future_byte(backend: str) -> None:
    if backend == "native":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    graph = DecodingGraph(
        24,
        2,
        tuple(
            [DecodingGraphEdge((i, 8 + i), 0.1) for i in range(8)]
            + [DecodingGraphEdge((8 + i, 24), 0.01, (i % 2,)) for i in range(8)]
        ),
    )
    # All 256 combinations of carries. Leaving either endpoint in
    # the overlap would trigger a logical flip in the second window.
    events = np.zeros((256, 3), dtype=np.uint8)
    events[:, 0] = np.arange(256, dtype=np.uint8)
    events[:, 1] = events[:, 0]
    decoder = _Stream(graph, len(events), 2, 1, backend=backend)
    assert not decoder.decode_packed_record(events, (8, 8, 8)).any()
