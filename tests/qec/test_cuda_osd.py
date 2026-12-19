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


@cuda
@pytest.mark.parametrize("d", [16, 17, 31, 32, 33, 336, 511])
@pytest.mark.parametrize("order", ["most_reliable_first", "least_reliable_first"])
@pytest.mark.parametrize("fast_order", [False, True])
def test_small_panel_matches_scalar(
    fast_order: bool, d: int, order: bp._OSDOrder
) -> None:
    errors = [DemError(0.11, (i,), ()) for i in range(d)]
    errors.extend(DemError(0.09, (i, i + 1), (0,)) for i in range(d - 1))
    plan = bp.prepare_bp(
        DetectorErrorModel(d, 1, tuple(errors)),
        device="cuda",
        kernel="native",
        osd_order=order,
    )
    gen = torch.Generator().manual_seed(d)
    for _ in range(4):
        bits = torch.randint(0, 2, (1, d), generator=gen, dtype=torch.bool).cuda()
        post = torch.randint(-2, 3, (1, len(errors)), generator=gen).double().cuda()
        expected, status = gpu.solve(plan, bits, post)
        actual, code = gpu.solve(
            plan, bits, post, panel_single=True, fast_order=fast_order
        )
        assert code.item() == status.item() == 0
        assert torch.equal(actual, expected)


@cuda
def test_small_panel_failure_codes_and_limits() -> None:
    plan = bp.prepare_bp(
        DetectorErrorModel(17, 0, (DemError(0.1, (0, 1)),)),
        device="cuda",
        kernel="native",
    )
    bits = torch.zeros((1, 17), device="cuda", dtype=torch.bool)
    post = torch.ones((1, 1), device="cuda")
    for code in (0, 2, 1):
        if code == 2:
            bits[0, 1] = True
        if code == 1:
            post.fill_(float("nan"))
        assert gpu.solve(plan, bits, post, panel_single=True)[1].item() == code
        assert gpu.solve(plan, bits, post.double(), fast_order=True)[1].item() == code
    with pytest.raises(ValueError, match="one row"):
        gpu.solve(plan, bits.repeat(2, 1), post.repeat(2, 1), panel_single=True)


@cuda
@pytest.mark.parametrize("descending", [False, True])
def test_single_order_matches_stable_fp64(descending: bool) -> None:
    gen = torch.Generator().manual_seed(88)
    special = torch.tensor(
        [
            0.0,
            -0.0,
            5e-324,
            -5e-324,
            1.0 + 2**-52,
            -1.0,
            float("inf"),
            -float("inf"),
            float("nan"),
        ],
        dtype=torch.float64,
    )
    for width in (1, 255, 256, 257, 511, 512, 513, 6023, 6025, 8192):
        random = torch.randn(1, width, dtype=torch.float64, generator=gen)
        ties = special.repeat(width // len(special) + 1)[:width].view(1, width)
        for row in (random, ties, torch.zeros_like(random)):
            values = row.cuda()
            expected = values.abs().argsort(dim=1, stable=True, descending=descending)
            assert torch.equal(gpu._single_order(values, descending), expected)


@cuda
def test_single_order_rejects_unsupported_input_and_old_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = torch.ones((1, 8193), dtype=torch.float64, device="cuda")
    for invalid in (
        row,
        row[:, :0],
        row[:, ::2],
        row[:, :1].float(),
        row[:, :1].repeat(2, 1),
    ):
        with pytest.raises(ValueError, match="fast_order"):
            gpu._single_order(invalid, False)
    monkeypatch.setattr(gpu, "_library", object)
    with pytest.raises(CapabilityError, match="rebuild"):
        gpu._single_order(row[:, :1], False)
