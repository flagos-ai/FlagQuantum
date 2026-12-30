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


@cuda
@pytest.mark.parametrize("d", [512, 513, 1025, 4096])
@pytest.mark.parametrize("order", ["most_reliable_first", "least_reliable_first"])
def test_dense_steps_match_column_oracle(
    d: int, order: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ties force stable ordering. Repeated columns push pivots past the
    # first and second panels. The last detector is intentionally deficient.
    cols = [DemError(0.1, (0, 1, 2, 3))] * 16384
    cols.extend(DemError(0.1, (k, k + 1)) for k in range(0, d - 2, 2))
    cols.extend(DemError(0.1, (k,)) for k in range(d - 1))
    model = DetectorErrorModel(d, 1, tuple(cols))
    plan = bp.prepare_bp(model, kernel="native", device="cuda", osd_order=order)
    lib = gpu._library()
    solve_packed = lib.detector_solve_packed
    called = []

    def traced(*args):
        called.append(True)
        return solve_packed(*args)

    monkeypatch.setattr(lib, "detector_solve_packed", traced)
    rows = torch.zeros((4, d), dtype=torch.bool, device="cuda")
    rows[0, 0:-1:5] = True
    rows[1, d - 2] = True
    rows[2, -1] = True
    post = torch.ones((4, len(cols)), dtype=torch.float64, device="cuda")
    post[0, 5] = -1
    post[1, ::19] = -1
    post[3, 1] = float("inf")
    choices, status = gpu.solve(plan, rows, post)
    assert called and status.tolist() == [0, 0, 2, 1]
    for i in (0, 1):
        mask = sum(1 << k for k in rows[i].nonzero().flatten().tolist())
        expected = bp._column_osd(plan._graph, mask, post[i].tolist(), order)
        assert choices[i].nonzero().flatten().tolist() == [
            k for k in range(len(cols)) if expected >> k & 1
        ]


@cuda
def test_packed_pivot_bit_boundaries() -> None:
    # Multiple nonzero words in the same lane, competing rows, and a final
    # single-bit panel. Each duplicate cancels once its pivot is consumed.
    d = 513
    cols = [DemError(0.1, (0,))] * 16385
    for k, pos in enumerate((31, 32, 1023, 1024, 2048, 7168, 8191, 8192, 16384)):
        cols[pos] = DemError(0.1, (k, k + 1))
    model = DetectorErrorModel(d, 1, tuple(cols))
    order = "most_reliable_first"
    plan = bp.prepare_bp(model, kernel="native", device="cuda", osd_order=order)
    rows = torch.zeros((10, d), dtype=torch.bool, device="cuda")
    rows[:, :10] = torch.eye(10, dtype=torch.bool, device="cuda")
    post = torch.ones((10, len(cols)), dtype=torch.float64, device="cuda")
    choices, status = gpu.solve(plan, rows, post)
    assert status.tolist() == [0] * 10
    for i in range(10):
        expected = bp._column_osd(plan._graph, 1 << i, post[i].tolist(), order)
        assert choices[i].nonzero().flatten().tolist() == [
            k for k in range(len(cols)) if expected >> k & 1
        ]


@cuda
@pytest.mark.parametrize("d", [1024, 1025, 2049, 3073, 4095, 4096, 4097])
def test_detector_combination_crosses_panels(d: int) -> None:
    # Link distant detector words. Only the last panel has a singleton,
    # so the remaining equation must survive two panel transitions.
    nodes = list(range(0, d - 1, 1024)) + [d - 1]
    links = [DemError(0.1, (a, b)) for a, b in zip(nodes[:-1], nodes[1:], strict=True)]
    cols = links + [links[0]] * (16384 - len(links)) + [DemError(0.1, (nodes[-1],))]
    plan = bp.prepare_bp(
        DetectorErrorModel(d, 1, tuple(cols)),
        kernel="native",
        device="cuda",
        osd_order="most_reliable_first",
    )
    rows = torch.zeros((len(nodes), d), dtype=torch.bool, device="cuda")
    rows[:, nodes] = torch.eye(len(nodes), dtype=torch.bool, device="cuda")
    post = torch.ones((len(nodes), len(cols)), dtype=torch.float64, device="cuda")
    choices, status = gpu.solve(plan, rows, post)
    assert status.tolist() == [0] * len(nodes)
    for i, choice in enumerate(choices):
        # DEM canonicalization can reorder duplicate columns.
        expected = bp._column_osd(
            plan._graph, 1 << nodes[i], post[i].tolist(), "most_reliable_first"
        )
        assert choice.nonzero().flatten().tolist() == [
            k for k in range(len(cols)) if expected >> k & 1
        ]


@cuda
@pytest.mark.parametrize("order", ["most_reliable_first", "least_reliable_first"])
@pytest.mark.parametrize("d", [1089, 3360])
def test_overlapping_pivots_match_column_oracle(order: str, d: int) -> None:
    # Overlapping supports allow a pivot to cancel another candidate bit.
    # Singleton columns ensure every syndrome has an exact solution.
    # The larger model reaches the fourth register word per lane.
    cols = [DemError(0.1, (k,)) for k in range(d)]
    offsets = (1, 7, 31, 32, 65, 127, 256, 512) if d == 1089 else (1, 1025, 2049)
    for offset in offsets:
        for k in range(d):
            support = tuple(sorted((k, (k + offset) % d, (k + 2 * offset) % d)))
            cols.append(DemError(0.1, support))
    plan = bp.prepare_bp(
        DetectorErrorModel(d, 1, tuple(cols)),
        kernel="native",
        device="cuda",
        osd_order=order,
    )
    rng = torch.Generator().manual_seed(813)
    rows = torch.randint(2, (4, d), generator=rng, dtype=torch.bool)
    post = torch.randint(-5, 6, (4, len(cols)), generator=rng, dtype=torch.float64)
    choices, status = gpu.solve(plan, rows.cuda(), post.cuda())
    assert status.tolist() == [0] * len(rows)
    for i, choice in enumerate(choices):
        syndrome = sum(1 << k for k in rows[i].nonzero().flatten().tolist())
        expected = bp._column_osd(plan._graph, syndrome, post[i].tolist(), order)
        assert choice.nonzero().flatten().tolist() == [
            k for k in range(len(cols)) if expected >> k & 1
        ]


def test_panel_width_without_current_library(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> None:
        raise CapabilityError("no optional CUDA library")

    monkeypatch.setattr(gpu, "_library", missing)
    assert gpu._panel_words(1025, 8193, True) == 256
    monkeypatch.setattr(gpu, "_library", object)
    assert gpu._panel_words(1025, 8193, True) == 256
    assert gpu._panel_words(1025, 33, True) == 2


@cuda
@pytest.mark.parametrize("d,width", [(1024, 256), (1025, 32), (4096, 32), (4097, 256)])
def test_resident_budget_boundaries(d: int, width: int) -> None:
    from flagquantum.qec.execution._resident_bp import _resident_osd_rows

    m = 8193
    model = DetectorErrorModel(d, 0, tuple(DemError(0.1, (k % d,)) for k in range(m)))
    plan = bp.prepare_bp(model, device="cuda", kernel="native", fuse_checks=True)
    solver = 64 * m + 4 * d * ((d + 31) // 32 + width)
    assert plan.cuda_osd_bytes == plan.workspace_per_row + solver
    assert _resident_osd_rows(plan, 256 << 20) == min(
        plan.chunk_rows, plan.cuda_osd_rows
    )
    fast = bp._wide_plan(plan)
    if d > 4096 or fast._ordered_edges is None:
        assert _resident_osd_rows(fast, 256 << 20) == plan.cuda_osd_rows
        return
    cost = 128 + 32 * (m + d) + solver
    assert _resident_osd_rows(fast, 3 * cost - 1) == 2
    assert _resident_osd_rows(fast, 3 * cost) == 3
    assert _resident_osd_rows(fast, 70000 * cost) == 65535
