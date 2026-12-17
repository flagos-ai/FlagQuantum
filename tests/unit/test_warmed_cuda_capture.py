"""Private-stream capture must always end before error handling."""

from unittest.mock import Mock

import pytest

from flagquantum.compute.local.pytorch import _capture_warmed_graph

pytestmark = pytest.mark.unit


def test_capture_cleanup_on_failure():
    graph = Mock()
    with (
        pytest.raises(RuntimeError, match="execution failed"),
        _capture_warmed_graph(graph),
    ):
        graph.capture_begin.assert_called_once_with(capture_error_mode="thread_local")
        raise RuntimeError("execution failed")
    graph.capture_end.assert_called_once_with()


def test_failed_begin_does_not_end_another_capture():
    graph = Mock()
    graph.capture_begin.side_effect = RuntimeError("busy")
    with pytest.raises(RuntimeError, match="busy"), _capture_warmed_graph(graph):
        pytest.fail("unreachable")
    graph.capture_end.assert_not_called()
