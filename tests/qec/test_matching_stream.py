"""Deadline, overload and ordered delivery checks for the matching stream."""

from threading import Event
from time import perf_counter_ns

import pytest

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.unit

stream_module = pytest.importorskip("flagquantum.qec.adapters._matching_stream")
CorrelatedMatcher = stream_module.CorrelatedMatcher
MatchingStream = stream_module.MatchingStream
_batch_size = stream_module._batch_size
stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")
DEM = "error(0.1) D0 L0"


def test_head_budget_and_overdue_drain() -> None:
    assert _batch_size(12, 8, 350, 100) == 3
    assert _batch_size(12, 8, 100, 100) == 1
    assert _batch_size(12, 8, -1, 100) == 8
    assert _batch_size(2, 8, 999, 100) == 2


def test_backpressure_wrap_and_flush() -> None:
    stream = MatchingStream(DEM, workers=2, capacity=5, max_batch=3, hold_ns=0)
    x = np.array([[True], [False]] * 4)
    times = np.full(8, perf_counter_ns(), np.int64)
    saved = x.copy()
    try:
        assert stream.submit(x, times) == 5
        x[:5] = False
        assert stream.submit(x[5:], times[5:]) == 0
        assert stream.pending == 5
        first = stream.read(2)
        assert first is not None
        count = len(first.predictions)
        assert stream.submit(saved[5:], times[5:]) == count
        stream.close()
        pos = 0
        item = first
        while item is not None:
            assert item.offset == pos
            end = pos + len(item.predictions)
            np.testing.assert_array_equal(item.arrivals_ns, times[pos:end])
            np.testing.assert_array_equal(item.predictions, saved[pos:end])
            pos = end
            item = stream.read(0)
        assert pos == 5 + count and stream.pending == 0
        with pytest.raises(RuntimeError, match="closed"):
            stream.submit(x, times)
    finally:
        stream.close()


def test_slow_head_cannot_be_overtaken(monkeypatch: pytest.MonkeyPatch) -> None:
    second = Event()
    release = Event()

    def controlled(self: CorrelatedMatcher, x: np.ndarray) -> np.ndarray:
        if x[0, 0]:
            assert release.wait(3)
        else:
            second.set()
        return x.copy()

    monkeypatch.setattr(CorrelatedMatcher, "decode_batch", controlled)
    stream = MatchingStream(DEM, workers=2, max_batch=1)
    try:
        assert stream.submit(np.array([[True], [False]]), np.zeros(2, np.int64)) == 2
        assert second.wait(2)
        assert stream.read(0) is None
        release.set()
        stream.finish()
        a, b = stream.read(2), stream.read(2)
        assert a is not None and b is not None
        assert a.offset == 0 and b.offset == 1
    finally:
        release.set()
        stream.close()


def test_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: CorrelatedMatcher, x: np.ndarray) -> np.ndarray:
        raise ValueError("injected failure")

    monkeypatch.setattr(CorrelatedMatcher, "decode_batch", fail)
    stream = MatchingStream(DEM)
    stream.submit(np.ones((1, 1), bool), np.zeros(1, np.int64))
    with pytest.raises(RuntimeError, match="worker failed") as error:
        stream.read(2)
    assert isinstance(error.value.__cause__, ValueError)
    with pytest.raises(RuntimeError, match="worker failed"):
        stream.close()


def test_reject_bad_timestamp_and_shape() -> None:
    stream = MatchingStream(DEM)
    try:
        for bad in ([-1, 0], [2, 1], [0, 2**62]):
            with pytest.raises(ValueError):
                stream.submit(np.ones((2, 1), bool), np.array(bad, np.int64))
        with pytest.raises(ValueError):
            stream.submit(np.ones((2, 2), bool), np.zeros(2, np.int64))
        assert stream.pending == 0
    finally:
        stream.close()


def test_correlated_circuit_under_repeated_backpressure() -> None:
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.02,
    )
    text = str(c.detector_error_model(decompose_errors=True))
    x = c.compile_detector_sampler(seed=79).sample(shots=257)
    expected = CorrelatedMatcher(text).decode_batch(x)
    stream = MatchingStream(text, workers=3, max_batch=7, capacity=13)
    times = np.full(len(x), perf_counter_ns(), np.int64)
    start = end = 0
    try:
        while end < len(x):
            if start < len(x):
                start += stream.submit(x[start:], times[start:])
                if start == len(x):
                    stream.finish()
            result = stream.read(2)
            assert result is not None and result.offset == end
            end += len(result.predictions)
            np.testing.assert_array_equal(
                result.predictions, expected[result.offset : end]
            )
    finally:
        stream.close()
