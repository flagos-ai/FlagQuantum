"""Mechanism-level checks for the optional packed CUDA OSD-0 path."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.decoders import _osd_cuda as gpu
from flagquantum.qec.dem import DemError, DetectorErrorModel

pytestmark = pytest.mark.unit
cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not Path(gpu.__file__).with_name("_osd_kernels.so").exists(),
    reason="requires CUDA and the packed OSD extension",
)


def test_hybrid_requires_cuda() -> None:
    p = bp.prepare_bp(DetectorErrorModel(1, 0))
    bits = torch.zeros((1, 1), dtype=torch.bool)
    with pytest.raises(CapabilityError, match="requires CUDA"):
        bp.decode(p, bits, fallback="hybrid_osd")
    with pytest.raises(ValueError, match="invalid CUDA"):
        gpu.solve(p, bits, torch.zeros((1, 0)))


@cuda
@pytest.mark.parametrize("width", [1, 31, 32, 33, 63, 64, 65, 1024, 1025])
def test_packed_equations(width: int) -> None:
    d = min(37, max(1, width // 2))
    errors = [DemError(0.12, (i,), (0,)) for i in range(d)]
    errors.extend(
        DemError(0.2, tuple(sorted({0, k % d, (k * 7 + 1) % d})), ())
        for k in range(width - d)
    )
    p = bp.prepare_bp(
        DetectorErrorModel(d, 1, tuple(errors)), device="cuda", kernel="native"
    )
    gen = torch.Generator().manual_seed(width)
    rows = torch.randint(0, 2, (9, d), generator=gen, dtype=torch.bool)
    post = torch.randint(-2, 3, (9, width), generator=gen).double()
    post[0] = 1
    expected = []
    for row, values in zip(rows, post, strict=True):
        mask = sum(int(bit) << i for i, bit in enumerate(row))
        selected = bp._column_osd(p._graph, mask, values.tolist())
        expected.append([bool(selected & (1 << i)) for i in range(width)])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            chosen, status = gpu.solve(p, rows.cuda(), post.cuda())
            assert not status.any()
            assert chosen.tolist() == expected


@cuda
def test_deficient_and_nonfinite() -> None:
    m = DetectorErrorModel(2, 0, (DemError(0.1, (0, 1)),))
    p = bp.prepare_bp(m, device="cuda", kernel="native", max_iterations=1)
    bits = torch.tensor(
        [[0, 0], [1, 1], [0, 1], [1, 0]], device="cuda", dtype=torch.bool
    )
    post = torch.tensor([[float("nan")], [1], [1], [1]], device="cuda")
    assert gpu.solve(p, bits, post)[1].tolist() == [1, 0, 2, 2]
    with pytest.raises(CapabilityError, match="row 2: no set"):
        bp.decode(
            replace(p, chunk_rows=2), bits, fallback="hybrid_osd", cuda_min_rows=1
        )
    with pytest.raises(ValueError, match="positive"):
        bp.decode(p, bits, fallback="hybrid_osd", cuda_min_rows=0)


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mixed_dispatch(dtype: torch.dtype) -> None:
    m = DetectorErrorModel(1, 2, (DemError(0.1, (0,)), DemError(0.1, (0,), (0, 1))))
    p = bp.prepare_bp(
        m, device="cuda", kernel="native", precision=dtype, max_iterations=1
    )
    p = replace(p, chunk_rows=7, cuda_osd_rows=3)
    bits = torch.tensor([[True]] * 7 + [[False], [True]], device="cuda")
    cpu = bp.decode(p, bits, fallback="cpu_osd")
    both = bp.decode(p, bits, fallback="hybrid_osd", cuda_min_rows=3)
    assert both.cuda_osd_count == 7 and both.retry_count == 8
    assert 0 < both.posterior_bytes < cpu.posterior_bytes
    assert both.refined_count == cpu.refined_count
    assert torch.equal(cpu.predictions, both.predictions)
    only_cpu = bp.decode(replace(p, cuda_osd_rows=0), bits, fallback="hybrid_osd")
    assert only_cpu.cuda_osd_count == 0 and torch.equal(
        cpu.predictions, only_cpu.predictions
    )


@pytest.mark.parametrize("d,threshold", [(32, 4), (512, 2), (2048, 1)])
def test_adaptive_route_limits(d: int, threshold: int) -> None:
    plan = replace(bp.prepare_bp(DetectorErrorModel(d, 0)), osd_workers=4)
    cost = plan.cuda_osd_bytes
    assert bp._route_capacity(plan, threshold - 1, None, 8 * cost) == 0
    assert bp._route_capacity(plan, threshold, None, 8 * cost) == 8
    assert bp._route_capacity(plan, 64, None, threshold * cost - 1) == 0
    assert bp._route_capacity(plan, 1, 1, cost) == 1
    assert bp._route_capacity(plan, 1, 2, 8 * cost) == 0
    assert bp._route_capacity(replace(plan, cuda_osd_rows=2), 10, 1, 20 * cost) == 2


@cuda
@pytest.mark.parametrize("wide", [False, True])
def test_multiple_panels_and_padding(wide: bool) -> None:
    # Force pivots after two whole panels, and exercise sentinel padding
    # when the detector count is exactly divisible by 32.
    cols = [DemError(0.1, (0, 1))] * 16384
    if wide:
        cols.append(DemError(0.1, (1, 2, 3, 4, 5)))
    cols.extend(DemError(0.1, (k,)) for k in range(32))
    model = DetectorErrorModel(32, 0, tuple(cols))
    p = bp.prepare_bp(model, kernel="native", device="cuda")
    assert p._pack_four != wide
    post = torch.ones((4, len(cols)), device="cuda")
    post[:, 1] = -1
    rows = torch.eye(32, dtype=torch.bool, device="cuda")[[0, 1, 7, 31]]
    chosen, status = gpu.solve(p, rows, post)
    assert not status.any()
    for i, k in enumerate((0, 1, 7, 31)):
        expected = bp._column_osd(p._graph, 1 << k, post[i].tolist())
        assert chosen[i].nonzero().flatten().tolist() == [
            j for j in range(len(cols)) if (expected >> j) & 1
        ]


@cuda
def test_adaptive_mixed_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    m = DetectorErrorModel(1, 1, (DemError(0.1, (0,)), DemError(0.1, (0,), (0,))))
    p = replace(
        bp.prepare_bp(m, device="cuda", kernel="native", max_iterations=1),
        chunk_rows=5,
        osd_workers=4,
    )
    rows = torch.tensor([[True]] * 6, device="cuda")
    result = bp.decode(p, rows, fallback="hybrid_osd")
    assert (
        result.cuda_osd_count == 5
        and result.retry_count == 6
        and result.posterior_bytes > 0
    )
    monkeypatch.setattr(bp, "_cuda_capacity", lambda *args: 0)
    cpu = bp.decode(p, rows, fallback="hybrid_osd")
    assert not cpu.cuda_osd_count and cpu.posterior_bytes > result.posterior_bytes
    assert torch.equal(result.predictions, cpu.predictions)
