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
