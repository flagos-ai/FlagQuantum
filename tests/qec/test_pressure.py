"""Load feedback, FIFO credits and guarded Ascend recovery."""

from importlib.util import find_spec
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from flagquantum.qec.decoders import _adaptive  # noqa: E402
from flagquantum.qec.decoders import _batch_bp as bp  # noqa: E402
from flagquantum.qec.decoders import _pressure as pressure  # noqa: E402
from flagquantum.qec.decoders._realtime import Bits  # noqa: E402
from flagquantum.qec.dem import DemError, DetectorErrorModel  # noqa: E402

pytestmark = pytest.mark.unit


def test_hysteresis_and_cooldown() -> None:
    state = pressure._Pressure()
    state.observe(1.4, 0)
    state.observe(1.4, 0)
    assert state.mode == "normal"
    state.shared = True
    state.observe(1.4, 1)
    assert state.mode == "normal"
    state.observe(1.4, 2)
    assert state.mode == "limited"
    state.observe(3, 3)
    assert state.mode == "bypass"
    state.refresh(200000002)
    assert state.mode == "bypass"
    state.refresh(200000003)
    assert state.mode == "probe"
    state.observe(2, 200000004)
    assert state.mode == "bypass"
    state.refresh(400000004)
    for i in range(2):
        state.observe(1, 400000005 + i)
        assert state.mode == "limited"
    state.observe(1, 400000007)
    assert state.mode == "normal"


@pytest.mark.skipif(
    find_spec("flagquantum.qec.decoders._native_osd") is None,
    reason="requires CPU lane",
)
def test_admission_padding_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    model = DetectorErrorModel(1, 1, (DemError(0.1, (0,), (0,)),))
    now = 0
    duration = 100

    def decode(rows: Bits) -> SimpleNamespace:
        nonlocal now
        now += duration
        return SimpleNamespace(predictions=rows.copy(), retried=~rows[:, 0])

    monkeypatch.setattr(
        _adaptive, "AscendDecoder", lambda *a, **kw: SimpleNamespace(decode=decode)
    )
    monkeypatch.setattr(pressure, "perf_counter_ns", lambda: now)
    engine = pressure.GuardedDecoder(bp.prepare_bp(model))
    x = np.ones((256, 1), bool)
    y = np.zeros_like(x)
    with pytest.raises(RuntimeError):
        engine.admit(0, 1)
    engine.calibrate(x)
    monkeypatch.setattr(_adaptive, "perf_counter_ns", lambda: now)
    for size in engine._sizes:
        engine._baseline[size] = engine._cost["npu", size] = 100
    engine.update_load(competing=True)
    with pytest.raises(ValueError):
        engine.admit(-1, 100)
    assert engine.admit(0, 256) == 128
    engine._baseline[64] = 200
    assert engine.dispatch(x[:56], y, 100000) == (56, "npu")
    assert engine.last_shape == 96 and engine.last_unresolved == 0
    assert y[:56].all() and not y[56:].any()
    duration = 350
    assert engine.dispatch(x[:96], y, 100000) == (96, "npu")
    assert engine.admit(20, 100) == 0
    assert engine.admit(0, 101) == 16
    assert engine.dispatch(x, y, 100000) == (1, "cpu")
    for size in engine._sizes:
        engine._cost["npu", size] = 1e15
    assert engine.admit(0, 256) == 16
    now += 8_000_000
    duration = 100
    assert engine.admit(10, 200) == 118
    for _ in range(3):
        assert engine.dispatch(x[:96], y, 100000) == (96, "npu")
    assert engine.admit(0, 256) == 128
    engine.close()
    with pytest.raises(RuntimeError):
        engine.admit(0, 1)
