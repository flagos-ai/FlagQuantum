"""Graph capture, stream isolation, ownership, error and replay invariants."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.decoders import _osd_cuda as gpu
from flagquantum.qec.decoders._cuda_pipeline import CudaPipeline
from flagquantum.qec.dem import DemError, DetectorErrorModel

pytestmark = pytest.mark.unit
cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not Path(gpu.__file__).with_name("_osd_kernels.so").exists(),
    reason="requires CUDA and the packed OSD extension",
)


def _plan() -> bp.BPPlan:
    errors = tuple(DemError(0.1, (i,), (i,)) for i in range(4) for _ in range(2))
    return bp.prepare_bp(
        DetectorErrorModel(4, 4, errors),
        device="cuda:0",
        kernel="native",
        fuse_checks=True,
        max_iterations=1,
    )


def test_capture_validation_on_cpu() -> None:
    p = bp.prepare_bp(DetectorErrorModel(1, 0))
    for batch, depth in ((1, 0), (0, 1), (-1, 1)):
        with pytest.raises(ValueError):
            CudaPipeline(p, batch, depth=depth)
    with pytest.raises(TypeError):
        CudaPipeline(p, True)
    with pytest.raises(CapabilityError, match="CUDA FP64"):
        CudaPipeline(p, 1)


@cuda
def test_capture_budget_and_precision() -> None:
    p = _plan()
    for invalid in (replace(p, _priors=p._priors.float()), replace(p, _offsets=None)):
        with pytest.raises(CapabilityError, match="CUDA FP64"):
            CudaPipeline(invalid, 1)
    with pytest.raises(CapabilityError, match="budget"):
        CudaPipeline(replace(p, cuda_osd_rows=3), 2, depth=2)


@cuda
def test_slot_ownership_and_close() -> None:
    p = _plan()
    rows = torch.eye(4, dtype=torch.bool)
    empty = torch.zeros_like(rows)
    with CudaPipeline(p, 4, depth=2, audit=True) as pipe:
        for invalid in (rows.float(), rows[:2], rows.cuda()):
            with pytest.raises(ValueError, match="CPU bool"):
                pipe.submit(invalid)
        first = pipe.submit(rows)
        rows.zero_()
        second = pipe.submit(empty)
        with pytest.raises(RuntimeError, match="full"):
            pipe.submit(rows)
        b = second.result()
        assert second.ready() and b.converged.all() and not b.predictions.any()
        with pytest.raises(RuntimeError, match="already"):
            second.result()
        third = pipe.submit(~rows)
        a = first.result()
        assert a.retried.all() and torch.equal(
            a.predictions, torch.eye(4, dtype=torch.bool)
        )
        assert a.mechanisms is not None and torch.equal(
            a.mechanisms[:, ::2] ^ a.mechanisms[:, 1::2], a.predictions
        )
        assert b.mechanisms is not None and not b.mechanisms.any()
    assert third.ready() and third.result().predictions.all()
    assert not b.predictions.any()
    pipe.close()
    with pytest.raises(RuntimeError, match="closed"):
        pipe.submit(rows)


@cuda
def test_dynamic_replay_without_python_kernels() -> None:
    p = _plan()
    gen = torch.Generator().manual_seed(61)
    batches = [
        torch.randint(2, (8, 4), generator=gen, dtype=torch.bool) for _ in range(12)
    ]
    batches[1].zero_()
    expected = [
        bp.decode(p, b.cuda(), fallback="hybrid_osd", cuda_min_rows=1) for b in batches
    ]
    with (
        CudaPipeline(p, 8) as pipe,
        patch.object(
            bp, "_run_chunk", side_effect=AssertionError("BP reentered Python")
        ),
        patch(
            "flagquantum.qec.decoders._cuda_pipeline.solve",
            side_effect=AssertionError("OSD reentered Python"),
        ),
    ):
        for i in range(0, len(batches), 2):
            tickets = [pipe.submit(b) for b in batches[i : i + 2]]
            for ticket, ref in zip(tickets, expected[i : i + 2], strict=True):
                result = ticket.result()
                assert result.mechanisms is None
                for name in (
                    "predictions",
                    "converged",
                    "iterations",
                    "retried",
                    "valid",
                ):
                    assert torch.equal(getattr(result, name), getattr(ref, name).cpu())


@cuda
def test_failed_ticket_releases_slot() -> None:
    m = DetectorErrorModel(2, 0, (DemError(0.1, (0, 1)),))
    p = bp.prepare_bp(
        m, device="cuda:0", kernel="native", fuse_checks=True, max_iterations=1
    )
    rows = torch.tensor([[0, 0], [0, 1]], dtype=torch.bool)
    with CudaPipeline(p, 2, depth=1) as pipe:
        with pytest.raises(CapabilityError, match="row 1: no set"):
            pipe.submit(rows).result()
        assert pipe.submit(torch.zeros_like(rows)).result().valid.all()


@cuda
def test_replay_only_overflowed_shot_and_reuse_slot() -> None:
    plan = _plan()
    bits = torch.eye(4, dtype=torch.bool)
    with CudaPipeline(plan, 4, depth=1, audit=True) as pipe:
        expected = pipe.submit(bits).result()
    with CudaPipeline(plan, 4, depth=1, audit=True) as pipe:
        for index in (0, 3):
            ticket = pipe.submit(bits)
            slot = ticket._slot
            assert slot is not None
            slot.done.synchronize()
            # Inject the device overflow marker after D2H, corrupt the output
            # and verify that retry repairs only this row on the same stream.
            slot.buffers[3][index] = gpu.PAGE_OVERFLOW
            slot.buffers[-1][index].logical_not_()
            with patch(
                "flagquantum.qec.decoders._cuda_pipeline.solve_full", wraps=gpu.solve
            ) as retry:
                actual = ticket.result()
            assert retry.call_count == 1 and len(retry.call_args.args[1]) == 1
            assert actual.mechanisms is not None and expected.mechanisms is not None
            assert torch.equal(actual.mechanisms, expected.mechanisms)
            assert torch.equal(actual.predictions, expected.predictions)


@cuda
def test_single_row_realtime_graph_matches_padded_and_full_batches() -> None:
    """Switch graph widths without leaving stale predictions in reused buffers."""
    pytest.importorskip("flagquantum.qec.decoders._native_osd")
    from flagquantum.qec.decoders._realtime import RealtimeDecoder

    plan = _plan()
    rows = torch.eye(4, dtype=torch.bool).repeat(8, 1)
    rows[1::3] = False
    with CudaPipeline(plan, 32, depth=1) as pipe:
        reference = pipe.submit(rows).result().predictions
    for small in (1, 8):
        lane = RealtimeDecoder(plan, batch=32, small_batch=small)
        try:
            for start, count in ((0, 1), (0, 32), (1, 1), (3, 7), (2, 1)):
                block = rows[start : start + count]
                expected = reference[start : start + count]
                out = torch.logical_not(expected)
                assert lane.serve(block.numpy(), out.numpy(), 0, route="cuda") == (
                    count,
                    "cuda",
                )
                assert torch.equal(out, expected)
        finally:
            lane.close()


@cuda
def test_single_bp_limits() -> None:
    with pytest.raises(ValueError, match="batch=1"):
        CudaPipeline(_plan(), 2, fused_single=True)
    with pytest.raises(CapabilityError, match="eight"):
        CudaPipeline(_plan(), 1, fused_single=True)


@cuda
@pytest.mark.skipif(
    not Path(gpu.__file__).with_name("_single_bp_kernels.so").exists(),
    reason="requires the optional single BP kernel",
)
@pytest.mark.parametrize("degree", [2, 33, 89])
def test_fused_single_bp_and_ticket_lifetime(degree: int) -> None:
    from flagquantum.qec.decoders._single_bp import SingleBP

    # Include an empty check and nonuniform variable degrees.
    errors = tuple(
        DemError(0.01 + i * 0.0001, (0, 1) if i % 2 else (0,), (i % 2,))
        for i in range(degree)
    )
    plan = bp.prepare_bp(
        DetectorErrorModel(3, 2, errors),
        device="cuda:0",
        kernel="native",
        fuse_checks=True,
        max_iterations=8,
    )
    kernel = SingleBP(plan)
    rows = torch.tensor([[0, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]], dtype=torch.bool)
    bits = rows.cuda()
    expected = bp._run_chunk(plan, bits)
    actual = [kernel.run(row[None]) for row in bits]
    for i, reference in enumerate(expected):
        torch.testing.assert_close(
            torch.cat([item[i] for item in actual]), reference, rtol=0, atol=0
        )
    with CudaPipeline(plan, 4, depth=1, audit=True) as base:
        reference_batch = base.submit(rows).result()
    with CudaPipeline(plan, 1, depth=2, audit=True, fused_single=True) as fast:
        first = fast.submit(rows[:1])
        second = fast.submit(rows[1:2])
        torch.testing.assert_close(
            first.result().predictions, reference_batch.predictions[:1]
        )
    got = second.result()
    torch.testing.assert_close(got.predictions, reference_batch.predictions[1:2])
    assert got.mechanisms is not None and reference_batch.mechanisms is not None
    torch.testing.assert_close(got.mechanisms, reference_batch.mechanisms[1:2])


@cuda
@pytest.mark.parametrize("fast_order", [False, True])
def test_panel_single_releases_failed_ticket_and_rejects_batch(
    fast_order: bool,
) -> None:
    plan = bp.prepare_bp(
        DetectorErrorModel(17, 1, (DemError(0.1, (0, 1), (0,)),)),
        device="cuda",
        kernel="native",
        fuse_checks=True,
        max_iterations=1,
    )
    with pytest.raises(ValueError, match="batch=1"):
        CudaPipeline(plan, 2, panel_single=True)
    with pytest.raises(ValueError, match="batch=1"):
        CudaPipeline(plan, 2, fast_order=True)
    with pytest.raises(ValueError, match="detectors"):
        CudaPipeline(_plan(), 1, panel_single=True)
    bits = torch.zeros((1, 17), dtype=torch.bool)
    with CudaPipeline(
        plan, 1, depth=1, panel_single=True, fast_order=fast_order
    ) as pipe:
        bits[0, 1] = True
        with pytest.raises(CapabilityError, match="no set"):
            pipe.submit(bits).result()
        bits[0, 0] = True
        result = pipe.submit(bits).result()
        assert result.valid.all() and result.predictions.all()


@cuda
def test_scalar_fifo_releases_slots_after_error_and_success() -> None:
    plan = bp.prepare_bp(
        DetectorErrorModel(17, 1, (DemError(0.1, (0, 1), (0,)),)),
        device="cuda",
        kernel="native",
        fuse_checks=True,
        max_iterations=1,
    )
    bits = torch.zeros((1, 17), dtype=torch.bool)
    with CudaPipeline(plan, 1, depth=2, panel_single=True, fast_order=True) as pipe:
        bits[0, 0] = True
        bad = pipe.submit(bits)
        bits[0, 1] = True
        first = pipe.submit(bits)
        with pytest.raises(CapabilityError, match="no set"):
            bad.result_bit()
        bits.zero_()
        second = pipe.submit(bits)
        assert first.result_bit() is True
        with pytest.raises(RuntimeError, match="already collected"):
            first.result_bit()
        assert second.result_bit() is False
        assert pipe.submit(bits).result_bit() is False
    for count, audit in ((2, False), (1, True)):
        with CudaPipeline(plan, count, depth=1, audit=audit) as pipe:
            ticket = pipe.submit(bits.repeat(count, 1))
            with pytest.raises(ValueError, match="one row"):
                ticket.result_bit()
            assert ticket.result().valid.all()
