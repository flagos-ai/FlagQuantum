"""Exercise the opt-in C++ matching service against the correlated SDK."""

import threading
from time import perf_counter_ns

import pytest

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.unit

CorrelatedMatcher = pytest.importorskip(
    "flagquantum.qec.adapters._correlated"
).CorrelatedMatcher

native = pytest.importorskip("flagquantum.qec.adapters._native_matching")
stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

DEM = "error(0.1) D0 L0"


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_live_wrap_reorder_and_capacity(workers: int) -> None:
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.03,
    )
    dem = str(c.detector_error_model(decompose_errors=True))
    x = np.ascontiguousarray(c.compile_detector_sampler(seed=80).sample(shots=2049))
    expected = CorrelatedMatcher(dem).decode_batch(x)
    stream = native.Stream(dem, workers, 13, 5)
    y = np.empty_like(expected)
    try:
        pos = stream.submit(x)
        assert pos == 13 and stream.submit(x) == 0
        x[:pos] = False
        end = 0
        while end < len(x):
            if pos < len(x):
                pos += stream.submit(x[pos:])
            count = stream.read_into(y[end : end + 7])
            assert 0 < count <= 7
            end += count
        assert stream.read_into(y, False) == 0
        np.testing.assert_array_equal(y, expected)
    finally:
        stream.close()


def test_ordered_replay_and_multiple_observables() -> None:
    stream = native.Stream("error(0.1) D0 L0 L1\nerror(0.1) D1 L1", 3, 7, 3)
    x = np.array([[True, False], [True, True], [False, True]])
    due = np.arange(600, dtype=np.int64) * 1000
    try:
        y, lag, wait, active, pending = stream.replay(x, due)
        expected = np.tile([[1, 1], [1, 0], [0, 1]], (200, 1))
        np.testing.assert_array_equal(y, expected)
        assert 1 <= active <= 3 and 1 <= pending <= 7
        assert np.all(np.diff(lag + due) >= 0)
        assert np.all(lag >= wait) and np.all(wait >= 0)
    finally:
        stream.close()


def test_replay_releases_gil() -> None:
    stream = native.Stream(DEM)
    progress = []
    barrier = threading.Event()

    def witness() -> None:
        assert barrier.wait(5)
        threading.Event().wait(0.02)
        progress.append(perf_counter_ns())

    other = threading.Thread(target=witness)
    other.start()
    try:
        start = perf_counter_ns()
        barrier.set()
        stream.replay(np.ones((1, 1), bool), np.array([0, 200_000_000], np.int64))
        end = perf_counter_ns()
        other.join(2)
        assert start < progress[0] < end - 5_000_000
    finally:
        stream.close()


def test_drain_after_close_and_invalid_replay() -> None:
    stream = native.Stream(DEM)
    x = np.ones((3, 1), bool)
    out = np.empty_like(x)
    with pytest.raises(ValueError):
        stream.replay(x, np.array([2, 1], np.int64))
    with pytest.raises(TypeError):
        stream.submit(x.astype(np.uint8))
    with pytest.raises(ValueError):
        stream.submit(np.ones((1, 2), bool))
    assert stream.submit(x) == 3
    with pytest.raises(RuntimeError, match="idle"):
        stream.replay(x, np.zeros(3, np.int64))
    stream.close()
    assert stream.read_into(out) == 3 and out.all()
    with pytest.raises(RuntimeError, match="closed"):
        stream.submit(x)
    stream.close()


def test_invalid_settings_and_undecomposed_hyperedges() -> None:
    with pytest.raises(ValueError):
        native.Stream(DEM, 0)
    with pytest.raises(ValueError):
        native.Stream(DEM, 2, 2, 3)
    with pytest.raises(ValueError, match="undecomposed"):
        native.Stream("error(0.1) D0 D1 D2 L0")


@pytest.mark.parametrize("wake_all", [False, True])
@pytest.mark.parametrize("adaptive", [False, True])
def test_trace_across_wrap_and_reuse(wake_all: bool, adaptive: bool) -> None:
    stream = native.Stream(DEM, 4, 13, 3, wake_all=wake_all, adaptive=adaptive)
    rows = np.array([[True], [False], [False]])
    due = np.zeros(401, dtype=np.int64)
    try:
        for replay in (stream.replay_trace, stream.replay, stream.replay_trace):
            y, lag, wait, peak, pending, *extra = replay(rows, due)
            np.testing.assert_array_equal(y[:, 0], np.resize(rows, due.size))
            assert 1 <= peak <= 4 and pending == 13
            if not extra:
                assert replay == stream.replay
                continue
            seq, admit, claim, end, occupancy, woke, cap = extra[0].T
            np.testing.assert_array_equal(seq, np.arange(len(due)))
            assert np.all((due <= admit) & (admit <= claim) & (claim <= due + wait))
            assert np.all((due + wait <= end) & (end <= due + lag))
            assert np.all(np.diff(due + lag) >= 0)
            assert np.all((occupancy >= 1) & (occupancy <= pending))
            assert set(woke) <= {0, 1}
            assert set(cap) <= ({1, 2, 4} if adaptive else {4})
    finally:
        stream.close()


def test_adaptive_pool_size() -> None:
    with pytest.raises(ValueError, match="four workers"):
        native.Stream(DEM, 2, adaptive=True)


@pytest.mark.parametrize(("workers", "adaptive"), [(2, False), (4, False), (4, True)])
def test_delivery_timestamps(workers: int, adaptive: bool) -> None:
    stream = native.Stream(DEM, workers, 11, 4, adaptive=adaptive)
    rows = np.array([[True], [False], [False]])
    try:
        for due in (np.zeros(519, np.int64), np.arange(111, dtype=np.int64) * 10000):
            y, lag, wait, _, _, trace = stream.replay_delivery(rows, due)
            np.testing.assert_array_equal(y[:, 0], np.resize(rows, due.size))
            assert trace.shape == (due.size, 9)
            np.testing.assert_array_equal(trace[:, 0], np.arange(due.size))
            end, published, head = trace[:, [3, 7, 8]].T
            done = due + lag
            assert np.all((due + wait <= end) & (end <= published))
            np.testing.assert_array_equal(
                head, np.maximum(published, np.r_[0, done[:-1]])
            )
            assert np.all(head <= done)
            assert stream.replay_trace(rows, due)[-1].shape == (due.size, 7)
            assert len(stream.replay(rows, due)) == 5
    finally:
        stream.close()


def test_admission_driver_iterations() -> None:
    stream = native.Stream(DEM, 2, 7, 3)
    rows = np.array([[True], [False], [True]])
    try:
        for due in (np.zeros(513, np.int64), np.arange(67, dtype=np.int64) * 50000):
            y, lag, wait, _, _, trace = stream.replay_admission(rows, due)
            assert trace.shape == (len(due), 14)
            np.testing.assert_array_equal(y[:, 0], np.resize(rows, len(due)))
            np.testing.assert_array_equal(trace[:, 0], np.arange(len(due)))
            admit = trace[:, 1]
            begin, resumed, drain, enqueue, kind = trace[:, 9:].T
            assert np.all((begin <= resumed) & (resumed <= drain))
            assert np.all((due <= drain) & (drain <= enqueue) & (enqueue <= admit))
            assert np.all((admit <= due + wait) & (wait <= lag))
            assert np.all(np.diff(enqueue) >= 0)
            assert set(kind) <= {0, 1, 2}
            if due[-1] == 0:
                assert np.all(kind[:7] == 0) and np.all(kind[7:] == 2)
                assert np.all(drain[:7] == drain[0])
            assert stream.replay_delivery(rows, due)[-1].shape == (len(due), 9)
    finally:
        stream.close()


def test_driver_diagnostics_and_normal_reuse() -> None:
    stream = native.Stream(DEM, 2, 7, 3)
    rows = np.array([[True], [False], [False]])
    try:
        for due in (np.zeros(517, np.int64), np.arange(60, dtype=np.int64) * 100000):
            y, _, _, _, _, trace = stream.replay_diagnostics(rows, due)
            assert trace.shape == (len(due), 16)
            np.testing.assert_array_equal(y[:, 0], np.resize(rows, len(due)))
            lock, run = trace[:, 14:].T
            assert np.all((lock >= 0) & (lock <= trace[:, 10] - trace[:, 9]))
            assert np.all(run >= -1)
            assert lock[0] == 0 and run[0] == -1
            if due[-1] == 0:
                np.testing.assert_array_equal(trace[:7, 14:], np.tile([0, -1], (7, 1)))
            assert stream.replay_admission(rows, due)[-1].shape == (len(due), 14)
            assert stream.submit(rows) == 3
            out = np.empty_like(rows)
            pos = 0
            while pos < 3:
                pos += stream.read_into(out[pos:])
            np.testing.assert_array_equal(rows, out)
    finally:
        stream.close()
