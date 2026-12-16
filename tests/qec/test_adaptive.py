"""Queue decisions and CPU telemetry for the calibrated dispatcher."""

from importlib.util import find_spec

import pytest

np = pytest.importorskip("numpy")

from flagquantum.qec.decoders import _batch_bp as bp  # noqa: E402
from flagquantum.qec.decoders._adaptive import AdaptiveDecoder, _pick  # noqa: E402
from flagquantum.qec.decoders._realtime import Bits  # noqa: E402
from flagquantum.qec.dem import DemError, DetectorErrorModel  # noqa: E402

pytestmark = pytest.mark.unit
native = pytest.mark.skipif(
    find_spec("flagquantum.qec.decoders._native_osd") is None,
    reason="requires native CPU extension",
)


def test_admission() -> None:
    assert _pick(1, 1, 10, 2, 3) == "cpu"
    assert _pick(20, 50, 10, 90, 80) == "cpu"
    assert _pick(20, 80, 10, 90, 80) == "npu"
    assert _pick(20, -1, 10, 70, 80) == "cuda"
    assert _pick(20, -1, 10, 190, 200) == "cpu"
    assert _pick(20, -1, 10, float("inf"), float("inf")) == "cpu"


def _engine() -> AdaptiveDecoder:
    # Two equal priors and one odd check force a tie after the first update.
    model = DetectorErrorModel(
        1, 1, (DemError(0.1, (0,), ()), DemError(0.1, (0,), (0,)))
    )
    return AdaptiveDecoder(
        bp.prepare_bp(model, max_iterations=1), batch=4, small_batch=2
    )


@native
def test_counter_calibration_and_lifecycle() -> None:
    engine = _engine()
    x = np.array([[0], [1], [1], [0]], bool)
    out = np.zeros_like(x)
    with pytest.raises(RuntimeError):
        engine.dispatch(x, out, 1)
    with pytest.raises(ValueError):
        engine.calibrate(x[:2])
    engine.calibrate(x)
    assert engine.retry_rate == 0.5
    assert engine.dispatch(x, out, 1) == (1, "cpu")
    assert engine.retry_rate < 0.5
    assert engine.dispatch(x[1:], out[1:], 1) == (1, "cpu")
    assert engine.last_unresolved == 1
    assert engine.retry_rate > 0.5
    with pytest.raises(ValueError):
        engine.dispatch(x, x, 1)
    engine.calibrate(x[:1].repeat(4, axis=0))
    assert engine.retry_rate == 0
    engine.close()
    with pytest.raises(RuntimeError):
        engine.dispatch(x, out, 1)
    with pytest.raises(RuntimeError):
        engine.calibrate(x)


@native
def test_retry_mix_changes_route(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine()
    x = np.ones((4, 1), bool)
    out = np.zeros_like(x)
    engine.calibrate(x)
    engine._easy, engine._hard = 10, 100
    engine._sizes = (2, 4)
    engine._cost = {("cuda", 2): 90, ("npu", 2): 110, ("cuda", 4): 300, ("npu", 4): 200}

    def execute(device: str, rows: Bits, result: Bits) -> int:
        result[:] = rows
        engine.last_unresolved = len(rows)
        return 100

    monkeypatch.setattr(engine, "_dispatch", execute)
    assert engine.dispatch(x[:2], out, 500) == (2, "cuda")
    assert engine.dispatch(x, out, 500) == (4, "npu")
    assert out.all()
    # A high throughput advantage must prevent repeated prefix shrinkage.
    assert engine.dispatch(x, out, 125) == (4, "npu")
    engine._cost["npu", 4] = 250
    out.fill(False)
    assert engine.dispatch(x, out, 125) == (2, "npu")
    assert out[:2].all() and not out[2:].any()
    assert engine.dispatch(x, out, 101) == (1, "cpu")
    engine.retry_rate = 0
    assert engine.dispatch(x, out, 500) == (1, "cpu")
    engine.close()
