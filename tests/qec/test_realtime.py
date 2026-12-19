"""Regression tests for persistent native BP and FIFO admission decisions."""

from importlib.util import find_spec

import pytest
import torch

np = pytest.importorskip("numpy")

from flagquantum.errors import CapabilityError  # noqa: E402
from flagquantum.qec.decoders import _batch_bp as bp  # noqa: E402
from flagquantum.qec.decoders._realtime import (  # noqa: E402
    RealtimeDecoder,
    _use_cuda,
)
from flagquantum.qec.dem import DemError, DetectorErrorModel  # noqa: E402

pytestmark = pytest.mark.unit
native = pytest.mark.skipif(
    find_spec("flagquantum.qec.decoders._native_osd") is None,
    reason="requires native CPU extension",
)


def test_deadline_and_pressure() -> None:
    assert not _use_cuda(1, 100, 500, 100)
    assert not _use_cuda(3, 100, 25, 100)
    assert not _use_cuda(12, 50, 25, 100)
    assert _use_cuda(12, 150, 25, 100)
    assert _use_cuda(12, -10, 25, 100)


def _plan() -> bp.BPPlan:
    return bp.prepare_bp(DetectorErrorModel(1, 1, (DemError(0.1, (0,), (0,)),)))


@native
@pytest.mark.parametrize("order", ["most_reliable_first", "least_reliable_first"])
def test_reuse_and_parity(order: bp._OSDOrder) -> None:
    rng = np.random.default_rng(69)
    errors = [DemError(0.1, (i,), (i % 2,)) for i in range(7)]
    errors.extend(
        DemError(0.11, tuple(sorted({i, (i + 1) % 7, (i + 3) % 7})), (1,))
        for i in range(7)
    )
    plan = bp.prepare_bp(
        DetectorErrorModel(7, 2, tuple(errors)), max_iterations=4, osd_order=order
    )
    engine = RealtimeDecoder(plan, batch=5)
    rows = rng.integers(0, 2, (64, 7)).astype(bool)
    rows[::4] = False
    expected = bp.decode(plan, torch.from_numpy(rows), fallback="cpu_osd")
    assert expected.retried.any()
    result = np.empty((64, 2), bool)
    for i in range(0, len(rows), 5):
        assert engine.serve(rows[i:], result[i:], 1) == (min(5, len(rows) - i), "cpu")
    np.testing.assert_array_equal(result, expected.predictions.numpy())
    engine.close()
    with pytest.raises(RuntimeError):
        engine.serve(rows, result, 0)


@native
def test_invalid_buffers_and_unavailable_route() -> None:
    engine = RealtimeDecoder(_plan())
    x = np.ones((2, 1), bool)
    out = np.zeros_like(x)
    with pytest.raises(ValueError):
        engine.serve(x, x, 0)
    with pytest.raises(ValueError):
        engine.serve(x, out[:1], 0)
    with pytest.raises(CapabilityError):
        engine.serve(x, out, 0, route="cuda")
    out.flags.writeable = False
    with pytest.raises(ValueError):
        engine.serve(x, out, 0)


@native
def test_lane_reusable_after_impossible_row() -> None:
    model = DetectorErrorModel(2, 1, (DemError(0.1, (0, 1), (0,)),))
    engine = RealtimeDecoder(bp.prepare_bp(model))
    out = np.zeros((1, 1), bool)
    with pytest.raises(ValueError, match="correction"):
        engine.serve(np.array([[True, False]]), out, 0)
    engine.serve(np.array([[True, True]]), out, 0)
    assert out[0, 0]


@native
def test_small_batch_bounds() -> None:
    for width in (0, 32, 33, True):
        with pytest.raises(ValueError, match="small_batch"):
            RealtimeDecoder(_plan(), batch=32, small_batch=width)
