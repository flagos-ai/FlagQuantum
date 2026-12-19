"""Queue bounds, ownership, publication order and failure propagation."""

from importlib.util import find_spec
from threading import Event
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from flagquantum.qec.decoders import _adaptive  # noqa: E402
from flagquantum.qec.decoders import _batch_bp as bp  # noqa: E402
from flagquantum.qec.decoders._concurrent import (  # noqa: E402
    ConcurrentDecoder,
    _choose_npu,
)
from flagquantum.qec.decoders._realtime import Bits  # noqa: E402
from flagquantum.qec.dem import DemError, DetectorErrorModel  # noqa: E402

pytestmark = pytest.mark.unit
native = pytest.mark.skipif(
    find_spec("flagquantum.qec.decoders._native_osd") is None,
    reason="requires native CPU extension",
)


def test_slack_and_load() -> None:
    assert not _choose_npu(1, 200, 10, 2, False, 50)
    assert not _choose_npu(32, 45, 10, 2, True, 50)
    assert _choose_npu(32, 100, 10, 2, True, 50)
    assert not _choose_npu(8, 100, 10, 2, True, 50)
    assert _choose_npu(8, 100, 10, 2, False, 50)
    assert not _choose_npu(32, -1, 10, 2, False, float("inf"))


class _Fake:
    def __init__(self) -> None:
        self.started = Event()
        self.resume = Event()
        self.resume.set()
        self.fail = False

    def decode(self, rows: Bits) -> SimpleNamespace:
        self.started.set()
        if not self.resume.wait(4):
            raise TimeoutError("test lane did not resume")
        if self.fail:
            raise ValueError("device failed")
        return SimpleNamespace(
            predictions=rows.copy(), retried=np.zeros(len(rows), bool)
        )


def _make(monkeypatch: pytest.MonkeyPatch) -> tuple[ConcurrentDecoder, _Fake]:
    fake = _Fake()
    monkeypatch.setattr(_adaptive, "AscendDecoder", lambda *a, **kw: fake)
    plan = bp.prepare_bp(DetectorErrorModel(1, 1, (DemError(0.1, (0,), (0,)),)))
    engine = ConcurrentDecoder(plan, workers=1)
    return engine, fake


@native
def test_cpu_only_service() -> None:
    plan = bp.prepare_bp(DetectorErrorModel(1, 1, (DemError(0.1, (0,), (0,)),)))
    decoder = ConcurrentDecoder(plan, workers=1, npu_index=None)
    calibration = np.zeros((128, 1), dtype=bool)
    try:
        decoder.calibrate(calibration)
        assert decoder.predicted_rate > 0
        assert decoder.submit(np.ones((2, 1), dtype=bool), 50_000_000) == 2
        while decoder.pending:
            for offset, completion in decoder.poll_indexed(1):
                assert offset == 0
                assert completion.device == "cpu"
                assert completion.predictions.shape == (2, 1)
    finally:
        decoder.close()


@native
def test_overlap_fifo_and_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    d, f = _make(monkeypatch)
    x = np.ones((128, 1), bool)
    try:
        with pytest.raises(RuntimeError):
            d.submit(x, 1)
        d.calibrate(x)
        assert d.predicted_rate > 0
        f.started.clear()
        f.resume.clear()
        d._cpu_ns = 1000000
        d._cost[128] = 1000
        assert d.submit(x[:120], 10000000) == 120
        assert f.started.wait(2)
        x[:120] = False
        assert d.submit(x[:8], 100000000) == 8
        assert d.submit(x, 1) == 0
        assert d.pending == 128
        assert d.poll(2) == []
        assert d._order[1].done()
        with pytest.raises(RuntimeError):
            d.calibrate(x)
        f.resume.set()
        batch = d.poll(2)
        assert [item.device for item in batch] == ["npu", "cpu"]
        assert batch[0].predictions.all() and not batch[1].predictions.any()
        assert batch[0].finished_ns >= batch[1].finished_ns
        assert d.pending == 0
    finally:
        f.resume.set()
        d.close()
    with pytest.raises(RuntimeError):
        d.poll()


@native
def test_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    d, f = _make(monkeypatch)
    x = np.ones((128, 1), bool)
    try:
        d.calibrate(x)
        with pytest.raises(ValueError):
            d.submit(x[:0], 1)
        with pytest.raises(ValueError):
            d.poll(-1)
        f.fail = True
        d._cpu_ns = 1000000
        d._cost[128] = 1000
        assert d.submit(x, 10000000) == 128
        with pytest.raises(ValueError, match="device failed"):
            d.poll(2)
        with pytest.raises(RuntimeError, match="worker failed"):
            d.submit(x, 0)
    finally:
        d.close()


@native
def test_indexed_releases_capacity_behind_stalled_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoder, fake = _make(monkeypatch)
    x = np.ones((128, 1), dtype=bool)
    try:
        decoder.calibrate(x)
        fake.started.clear()
        fake.resume.clear()
        decoder._cpu_ns = 1000000
        decoder._cost[128] = 1000
        assert decoder.submit(x[:120], 10000000) == 120
        assert fake.started.wait(2)
        assert decoder.submit(~x[:8], 100000000) == 8
        [(offset, tail)] = decoder.poll_indexed(1)
        assert offset == 120 and not tail.predictions.any()
        assert decoder.pending == 120
        assert decoder.submit(x[:8], 100000000) == 8
        [(offset, later)] = decoder.poll_indexed(1)
        assert offset == 128 and later.predictions.all()
        with pytest.raises(RuntimeError, match="mix"):
            decoder.poll()
        fake.resume.set()
        [(offset, head)] = decoder.poll_indexed(1)
        assert offset == 0 and len(head.predictions) == 120
        assert decoder.pending == 0
    finally:
        fake.resume.set()
        decoder.close()
