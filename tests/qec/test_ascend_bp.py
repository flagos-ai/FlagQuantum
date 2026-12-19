"""Host checks for the Ascend tensor equations and optional hardware test."""

import math
from importlib.util import find_spec

import pytest
import torch

np = pytest.importorskip("numpy")

from flagquantum.errors import CapabilityError  # noqa: E402
from flagquantum.qec.decoders import _ascend_bp as ab  # noqa: E402
from flagquantum.qec.decoders.belief_propagation import (  # noqa: E402
    BeliefPropagationDecoder,
)
from flagquantum.qec.dem import DemError, DetectorErrorModel  # noqa: E402

pytestmark = pytest.mark.unit
native = pytest.mark.skipif(
    find_spec("flagquantum.qec.decoders._native_osd") is None,
    reason="requires FP64 retry extension",
)
model = DetectorErrorModel(
    2,
    2,
    (
        DemError(0.1, (0,), (0,)),
        DemError(0.11, (0,), (0, 1)),
        DemError(0.12, (0,), (1,)),
        DemError(0.15, (1,), (0,)),
    ),
)
decoder = BeliefPropagationDecoder(model, max_iterations=4)


def test_exclusion_saturation_and_padding() -> None:
    messages = torch.tensor([[[0.0, 2.0, -3.0], [25.0, -26.0, 4.0], [2.0, 0.0, 0.0]]])
    valid = torch.tensor(
        [[[True, True, True], [True, True, False], [True, False, False]]]
    )
    bits = torch.tensor([[0.0, 1.0, 1.0]])
    result = ab._messages(messages, bits, valid)
    expected = torch.tensor(
        [
            [
                [2 * math.atanh(math.tanh(1) * math.tanh(-1.5)), 0.0, 0.0],
                [26.0, -25.0, 0.0],
                [-2 * math.atanh(1 - 1e-12), 0.0, 0.0],
            ]
        ]
    )
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)


def test_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        ab.AscendDecoder(decoder, index=-1)
    with pytest.raises(CapabilityError, match="workspace"):
        ab._TensorLane(decoder, torch.device("cpu"), 1)

    def missing(name: str) -> None:
        raise ImportError(name)

    with monkeypatch.context() as patch:
        patch.setattr(ab.importlib, "import_module", missing)
        with pytest.raises(CapabilityError, match="torch_npu"):
            ab.AscendDecoder(decoder)


@native
def test_host_parity_and_chunk_boundaries() -> None:
    lane = ab._TensorLane(decoder, torch.device("cpu"), 1024)
    assert lane.capacity == 1
    retry = ab._retry_engine(decoder)
    rows = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    got = ab._decode(lane, retry, rows)
    for i, row in enumerate(rows):
        expected = decoder.decode(np.flatnonzero(row).tolist())
        assert np.flatnonzero(got.predictions[i]).tolist() == list(expected.observables)
        assert got.retried[i] == (not expected.converged)
    assert got.retried.any() and not got.retried.all()
    assert ab._decode(lane, retry, rows[:0]).predictions.shape == (0, 2)
    with pytest.raises(ValueError):
        ab._decode(lane, retry, rows.astype(np.uint8))


@native
def test_ascend_hardware() -> None:
    plugin = pytest.importorskip("torch_npu")
    if not plugin.npu.is_available():
        pytest.skip("requires an assigned Ascend device")
    rows = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    got = ab.AscendDecoder(decoder).decode(rows)
    assert got.device == "npu:0"
    expected = ab._decode(
        ab._TensorLane(decoder, torch.device("cpu"), 4096),
        ab._retry_engine(decoder),
        rows,
    )
    np.testing.assert_array_equal(got.predictions, expected.predictions)
    np.testing.assert_array_equal(got.retried, expected.retried)


@native
def test_guarded_osd_does_not_replay_clear_rows() -> None:
    lane = ab._TensorLane(decoder, torch.device("cpu"), 1024)
    retry = ab._retry_engine(decoder)
    rows = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    legacy = ab._decode(lane, retry, rows)
    got = ab._decode(lane, retry, rows, ab._reuse_solver(decoder))
    np.testing.assert_array_equal(got.predictions, legacy.predictions)
    np.testing.assert_array_equal(got.retried, legacy.refined)
    assert not got.refined.any()
    assert got.posterior_bytes == 4 * lane.m * int(got.retried.sum())
    assert legacy.posterior_bytes == 0
    empty = ab._decode(lane, retry, rows[:0], ab._reuse_solver(decoder))
    assert empty.refined.size == 0 and empty.posterior_bytes == 0


@native
@pytest.mark.parametrize("order", ["least_reliable_first", "most_reliable_first"])
def test_guard_checks_changed_columns_and_resets_workspace(
    order: ab.bp._OSDOrder,
) -> None:
    solver = ab._reuse_solver(BeliefPropagationDecoder(model), osd_order=order)
    rows = np.array([[1, 0], [0, 0], [1, 0], [0, 0], [1, 0]], dtype=bool)
    beliefs = np.array(
        [[1, 1, 1, 4], [1, 1, 1, 4], [1, 2, 3, 4], [1e-6, 2, 3, 4], [1, 2, 3, 4]],
        dtype=np.float32,
    )
    _, status, _ = solver.batch(rows, beliefs, 1, guard=True)
    assert status.tolist() == [4, 0, 0, 4, 0]
    assert not solver.batch(rows, beliefs, 1)[1].any()


@native
def test_ambiguous_rows_replay_in_place() -> None:
    tied = BeliefPropagationDecoder(
        DetectorErrorModel(
            1,
            1,
            (
                DemError(0.1, (0,), (0,)),
                DemError(0.1, (0,), ()),
                DemError(0.1, (0,), ()),
            ),
        ),
        max_iterations=1,
    )
    lane = ab._TensorLane(tied, torch.device("cpu"), 4096)
    retry = ab._retry_engine(tied)
    rows = np.array([[0], [1], [0], [1]], dtype=bool)
    got = ab._decode(lane, retry, rows, ab._reuse_solver(tied))
    assert got.refined.tolist() == [False, True, False, True]
    np.testing.assert_array_equal(
        got.predictions, ab._decode(lane, retry, rows).predictions
    )


def test_native_osd_capacity_and_options() -> None:
    from flagquantum.qec.decoders._ascend_osd import _layout

    assert _layout(24, 221, 1) == (448, 248)
    for dims in [(193, 1, 1), (120, 1679, 32), (192, 8192, 1)]:
        with pytest.raises(CapabilityError, match="workspace"):
            _layout(*dims)
    with pytest.raises(ValueError, match="reuse"):
        ab.AscendDecoder(decoder, native_osd=True, reuse_posteriors=False)


@native
@pytest.mark.parametrize("order", ["most_reliable_first", "least_reliable_first"])
def test_ascend_native_elimination(order: ab.bp._OSDOrder) -> None:
    from pathlib import Path

    from flagquantum.qec.decoders import _ascend_osd as kernel

    plugin = pytest.importorskip("torch_npu")
    if (
        not plugin.npu.is_available()
        or not Path(kernel.__file__).with_name("_ascend_osd_kernel.so").exists()
    ):
        pytest.skip("requires NPU and Ascend C extension")
    device = ab._device(0)
    rng = np.random.default_rng(72)
    for width in (1, 31, 32, 33, 64, 120, 168, 192):
        errors = [DemError(0.12, (i,), (i % 3,)) for i in range(width)]
        errors.extend(
            DemError(0.13, tuple(sorted({i, 0})), (0, 1)) for i in range(width)
        )
        dec = BeliefPropagationDecoder(DetectorErrorModel(width, 3, tuple(errors)))
        worker = kernel.AscendOSD(dec, device, 32, osd_order=order)
        reference = ab._reuse_solver(dec, osd_order=order)
        for n in (32, 1, 7):
            post = rng.normal(size=(n, len(errors))).astype(np.float32)
            bits = rng.integers(0, 2, size=(n, width)).astype(bool)
            if n > 1:
                post[0] = 1
                post[1, 0] = np.nan
                post[2, 0] = 1e-7
            expected, status, _ = reference.batch(bits, post, 1, guard=True)
            got, refined = worker.solve(
                torch.from_numpy(post).to(device), torch.from_numpy(bits).to(device)
            )
            np.testing.assert_array_equal(refined, status != 0)
            np.testing.assert_array_equal(got[~refined], expected[~refined])
    deficient = BeliefPropagationDecoder(
        DetectorErrorModel(2, 1, (DemError(0.1, (0, 1), (0,)),))
    )
    worker = kernel.AscendOSD(deficient, device, 2)
    _, retry = worker.solve(
        torch.ones((2, 1), device=device),
        torch.tensor([[True, False], [True, True]], device=device),
    )
    assert retry.tolist() == [True, False]
