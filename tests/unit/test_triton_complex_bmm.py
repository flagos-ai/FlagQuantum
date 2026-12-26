import pytest
import torch

pytest.importorskip("triton")

from flagquantum.simulation.kernels.triton.numerics.complex_bmm import (
    _FP64_GLUON_LAYOUT_PRODUCT,
    _complex64_layout_tile,
    _complex128_layout_tile,
    _four_dot_complex128_tile,
    _guarded_fp16x3_eligible,
    _guarded_fp16x3_scratch_bytes,
    _interleaved_layout_product,
    _interleaved_layout_product_for_dispatch,
    _interleaved_layout_product_launch_plan,
    _interleaved_layout_product_pair_fma,
    _interleaved_layout_product_pair_load_k8,
    _interleaved_layout_product_two_dot_k8,
    _launch_guarded_fp16x3_complex64,
    _layout_product_num_warps,
    _outer_layout_tile_plan,
    _packed_complex_tile,
    _split_dot_blocks,
    _strassen_complex64_enabled,
    _strassen_complex128_enabled,
    _strassen_complex128_two_level_enabled,
    _three_m_complex64_splitk_plan,
    _three_m_complex64_tile,
    _three_m_complex128_tile,
    _three_m_launch_config,
    fused_complex_bmm,
    fused_complex_layout_bmm,
    tn_matmul,
)

pytestmark = [pytest.mark.unit, pytest.mark.triton, pytest.mark.gpu]


def test_interleaved_layout_product_dispatch_is_tile_specific() -> None:
    assert (
        _interleaved_layout_product_for_dispatch(torch.complex64, 8, 32, 8)
        is _interleaved_layout_product_pair_fma
    )
    for dtype, tile_m, tile_n, reduction in (
        (torch.complex64, 4, 64, 4),
        (torch.complex64, 64, 4, 4),
        (torch.complex64, 8, 32, 16),
        (torch.complex128, 8, 32, 8),
        (torch.complex128, 8, 64, 4),
    ):
        assert (
            _interleaved_layout_product_for_dispatch(dtype, tile_m, tile_n, reduction)
            is _interleaved_layout_product
        )
    expected_fp64_kernel = (
        _FP64_GLUON_LAYOUT_PRODUCT
        if _FP64_GLUON_LAYOUT_PRODUCT is not None
        else _interleaved_layout_product
    )
    assert (
        _interleaved_layout_product_for_dispatch(torch.complex128, 8, 64, 8)
        is expected_fp64_kernel
    )
    with pytest.raises(ValueError, match="unsupported interleaved layout dtype"):
        _interleaved_layout_product_for_dispatch(torch.float32, 8, 32, 8)


def test_fp64_gluon_layout_product_uses_four_warps() -> None:
    if _FP64_GLUON_LAYOUT_PRODUCT is None:
        assert _layout_product_num_warps(_interleaved_layout_product, 1) == 1
        return
    assert _layout_product_num_warps(_FP64_GLUON_LAYOUT_PRODUCT, 1) == 4
    assert _layout_product_num_warps(_interleaved_layout_product, 1) == 1


def test_fp64_k8_layout_launch_plan_routes_measured_shapes() -> None:
    pair_load = _interleaved_layout_product_launch_plan(
        torch.complex128,
        2**19,
        32,
        8,
        32,
        32,
        2,
    )
    assert pair_load.product is _interleaved_layout_product_pair_load_k8
    assert (pair_load.tile_m, pair_load.tile_n) == (32, 32)
    assert (pair_load.grid, pair_load.num_warps) == (2**14, 1)

    two_dot = _interleaved_layout_product_launch_plan(
        torch.complex128,
        2**17,
        32,
        8,
        32,
        32,
        2,
    )
    assert two_dot.product is _interleaved_layout_product_two_dot_k8
    assert (two_dot.tile_m, two_dot.tile_n) == (16, 32)
    assert (two_dot.grid, two_dot.num_warps) == (2**13, 1)

    fallback = _interleaved_layout_product_launch_plan(
        torch.complex128,
        2**18,
        32,
        8,
        32,
        32,
        2,
    )
    assert fallback.product is _interleaved_layout_product
    assert (fallback.tile_m, fallback.tile_n) == (32, 32)
    assert (fallback.grid, fallback.num_warps) == (2**13, 2)


def test_fp64_k8_layout_launch_plan_requires_exact_dtype_and_tile() -> None:
    for arguments in (
        (torch.complex64, 2**19, 32, 8, 32, 32, 2),
        (torch.complex128, 2**19, 32, 16, 32, 32, 2),
        (torch.complex128, 2**19, 32, 8, 8, 64, 4),
    ):
        plan = _interleaved_layout_product_launch_plan(*arguments)
        assert plan.product is not _interleaved_layout_product_pair_load_k8
        assert plan.product is not _interleaved_layout_product_two_dot_k8


def test_complex128_layout_tile_uses_measured_fp64_dispatch() -> None:
    scattered = tuple(range(23))
    assert _complex128_layout_tile(8, 2**17, 8, torch.complex128, scattered) == (
        8,
        64,
        1,
    )
    assert _complex128_layout_tile(2**17, 8, 8, torch.complex128, scattered) == (
        64,
        4,
        1,
    )
    assert _complex128_layout_tile(4, 2**18, 4, torch.complex128, scattered) == (
        4,
        32,
        1,
    )
    assert _complex128_layout_tile(2**18, 4, 4, torch.complex128, scattered) == (
        32,
        4,
        1,
    )
    assert _complex128_layout_tile(16, 2**24, 16, torch.complex128, scattered) == (
        16,
        64,
        1,
    )
    assert _complex128_layout_tile(16, 2**24, 16, torch.complex128, (1, 2, 3)) == (
        16,
        32,
        1,
    )
    assert _complex128_layout_tile(64, 2**22, 16, torch.complex128, (1, 2, 3)) == (
        32,
        32,
        1,
    )
    assert _complex128_layout_tile(8, 2**25, 8, torch.complex128, (1, 2, 3, 4)) == (
        8,
        64,
        1,
    )
    assert _complex128_layout_tile(16, 2**24, 16, torch.complex64, scattered) is None
    assert _complex128_layout_tile(16, 2**23, 16, torch.complex128, scattered) is None
    assert _complex128_layout_tile(8, 2**15, 8, torch.complex128, scattered) is None
    assert _complex128_layout_tile(8, 2**17, 4, torch.complex128, scattered) is None
    assert _complex128_layout_tile(4, 2**18 - 1, 4, torch.complex128, scattered) is None
    assert (
        _complex128_layout_tile(16, 2**24 - 1, 16, torch.complex128, scattered) is None
    )


def test_complex64_layout_tile_uses_measured_strip_dispatch() -> None:
    assert _complex64_layout_tile(8, 2**17, 8, torch.complex64) == (8, 32, 1)
    assert _complex64_layout_tile(2**17, 8, 8, torch.complex64) == (64, 4, 1)
    assert _complex64_layout_tile(16, 2**16, 16, torch.complex64) == (8, 64, 1)
    assert _complex64_layout_tile(2**16, 16, 16, torch.complex64) == (64, 8, 1)
    # FP64 keeps its dedicated dispatch, and shapes without measured strip
    # evidence fall back to the existing square-tile selection.
    assert _complex64_layout_tile(8, 2**17, 8, torch.complex128) is None
    assert _complex64_layout_tile(2**18, 4, 4, torch.complex64) is None
    assert _complex64_layout_tile(4, 2**18, 4, torch.complex64) is None
    assert _complex64_layout_tile(8, 2**15, 8, torch.complex64) is None
    assert _complex64_layout_tile(8, 2**17, 4, torch.complex64) is None
    assert _complex64_layout_tile(2**16 + 1, 16, 16, torch.complex64) is None


def test_split_dot_blocks_follow_measured_narrow_output_limits() -> None:
    for dtype in (torch.complex64, torch.complex128):
        assert _split_dot_blocks(1, 1, 255, dtype) is None
        assert _split_dot_blocks(1, 1, 256, dtype) == 1
        assert _split_dot_blocks(32, 32, 512, dtype) == 1
        assert _split_dot_blocks(16, 16, 2048, dtype) == 4
        assert _split_dot_blocks(8, 8, 8192, dtype) == 16
        assert _split_dot_blocks(1, 1, 131072, dtype) == 128
        assert _split_dot_blocks(2, 2, 131072, dtype) == 128

        assert _split_dot_blocks(32, 32, 2048, dtype) is None
        assert _split_dot_blocks(8, 32, 8192, dtype) is None
        assert _split_dot_blocks(16, 128, 512, dtype) is None
        assert _split_dot_blocks(1, 5, 131072, dtype) is None
        assert _split_dot_blocks(0, 1, 512, dtype) is None
        assert _split_dot_blocks(1, 1, 512, torch.float64) is None


def test_packed_complex_tile_uses_measured_fp64_edges() -> None:
    assert _packed_complex_tile(64, 64, 64, torch.complex128) == (
        16,
        16,
        16,
        4,
        3,
    )
    assert _packed_complex_tile(256, 256, 256, torch.complex128) == (
        16,
        16,
        16,
        4,
        3,
    )
    assert _packed_complex_tile(512, 512, 512, torch.complex128) == (
        32,
        32,
        16,
        4,
        3,
    )
    assert _packed_complex_tile(1024, 1024, 1024, torch.complex128) == (
        32,
        32,
        16,
        4,
        3,
    )
    assert _packed_complex_tile(128, 512, 768, torch.complex128) == (
        32,
        32,
        16,
        4,
        3,
    )
    assert _packed_complex_tile(512, 512, 64, torch.complex64) == (
        64,
        32,
        16,
        4,
        2,
    )

    assert _packed_complex_tile(512, 512, 48, torch.complex128) is None
    assert _packed_complex_tile(512, 512, 72, torch.complex128) is None
    assert _packed_complex_tile(513, 512, 512, torch.complex128) is None
    assert _packed_complex_tile(512, 512, 32, torch.complex64) is None
    assert _packed_complex_tile(48, 512, 64, torch.complex64) is None
    assert _packed_complex_tile(256, 256, 256, torch.complex64) == (
        64,
        32,
        16,
        4,
        2,
    )
    assert _packed_complex_tile(256, 256, 256, torch.float64) is None


def test_four_dot_complex128_tile_uses_measured_large_products() -> None:
    assert _four_dot_complex128_tile(512, 512, 512, torch.complex128) == (
        16,
        32,
        16,
        4,
        3,
        4,
    )
    assert _four_dot_complex128_tile(1024, 1024, 1024, torch.complex128) == (
        64,
        32,
        16,
        4,
        3,
        0,
    )
    assert _four_dot_complex128_tile(768, 1024, 512, torch.complex128) == (
        16,
        32,
        16,
        4,
        3,
        4,
    )
    assert _four_dot_complex128_tile(512, 512, 1024, torch.complex128) == (
        64,
        32,
        16,
        4,
        3,
        0,
    )
    assert _four_dot_complex128_tile(1024, 512, 1024, torch.complex128) == (
        64,
        32,
        16,
        4,
        3,
        0,
    )

    assert _four_dot_complex128_tile(256, 256, 1024, torch.complex128) is None
    assert _four_dot_complex128_tile(512, 256, 512, torch.complex128) is None
    assert _four_dot_complex128_tile(512, 512, 768, torch.complex128) is None
    assert _four_dot_complex128_tile(513, 512, 512, torch.complex128) is None
    assert _four_dot_complex128_tile(512, 513, 512, torch.complex128) is None
    assert _four_dot_complex128_tile(1024, 512, 1024, torch.complex64) is None


def test_three_m_complex128_tile_follows_vendor_three_product_regime() -> None:
    assert _three_m_complex128_tile(1024, 1024, 1024, torch.complex128) == (
        32,
        64,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(768, 768, 768, torch.complex128) == (
        32,
        64,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(512, 1024, 1024, torch.complex128) == (
        32,
        64,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(512, 512, 1024, torch.complex128) == (
        32,
        64,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(1024, 512, 1024, torch.complex128) == (
        32,
        64,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(1024, 480, 1024, torch.complex128) == (
        64,
        32,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(128, 1024, 1024, torch.complex128) == (
        64,
        16,
        16,
        4,
        3,
    )

    assert _three_m_complex128_tile(512, 512, 512, torch.complex128) is None
    assert _three_m_complex128_tile(1024, 1024, 767, torch.complex128) is None
    assert _three_m_complex128_tile(1024, 1024, 776, torch.complex128) is None
    assert _three_m_complex128_tile(120, 1024, 1024, torch.complex128) is None
    assert _three_m_complex128_tile(1024, 128, 1024, torch.complex128) is None
    assert _three_m_complex128_tile(513, 512, 1024, torch.complex128) is None
    assert _three_m_complex128_tile(1024, 545, 1024, torch.complex128) is None
    assert _three_m_complex128_tile(1024, 1024, 1024, torch.complex64) is None


def test_fused_complex_bmm_cpu_fallback_matches_torch() -> None:
    generator = torch.Generator().manual_seed(601)
    left = torch.randn(2, 3, 4, dtype=torch.complex128, generator=generator)
    right = torch.randn(2, 4, 5, dtype=torch.complex128, generator=generator)

    torch.testing.assert_close(fused_complex_bmm(left, right), torch.bmm(left, right))


def test_fused_complex_layout_bmm_cpu_fallback_matches_torch() -> None:
    generator = torch.Generator().manual_seed(607)
    left = torch.randn(2, 3, 4, dtype=torch.complex128, generator=generator)
    right = torch.randn(2, 4, 5, dtype=torch.complex128, generator=generator)

    actual = fused_complex_layout_bmm(
        left,
        right,
        (0, 1, 2),
        (0, 1, 2),
        ((2,), (3,), (4,), (5,)),
    )

    torch.testing.assert_close(actual, torch.bmm(left, right))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("shape", [(2, 3, 4, 5), (16, 8, 2, 32), (4, 32, 32, 2)])
def test_fused_complex_bmm_forward_and_backward_match_torch(shape) -> None:
    batch, rows, reduction, columns = shape
    left = torch.randn(
        batch, rows, reduction, device="cuda", dtype=torch.complex64
    ).requires_grad_(True)
    right = torch.randn(
        batch, reduction, columns, device="cuda", dtype=torch.complex64
    ).requires_grad_(True)
    reference_left = left.detach().clone().requires_grad_(True)
    reference_right = right.detach().clone().requires_grad_(True)

    actual = fused_complex_bmm(left, right)
    reference = torch.bmm(reference_left, reference_right)
    weights = torch.randn_like(reference)
    actual_gradient = torch.autograd.grad(
        torch.real((actual * weights.conj()).sum()), (left, right)
    )
    reference_gradient = torch.autograd.grad(
        torch.real((reference * weights.conj()).sum()),
        (reference_left, reference_right),
    )

    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        actual_gradient[0], reference_gradient[0], atol=3e-5, rtol=3e-5
    )
    torch.testing.assert_close(
        actual_gradient[1], reference_gradient[1], atol=3e-5, rtol=3e-5
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fused_complex_bmm_accepts_strided_inputs_and_gradient() -> None:
    left_base = torch.randn(3, 5, 4, device="cuda", dtype=torch.complex64)
    right_base = torch.randn(3, 6, 5, device="cuda", dtype=torch.complex64)
    left = left_base.transpose(-2, -1).requires_grad_(True)
    right = right_base.transpose(-2, -1).requires_grad_(True)
    reference_left = left.detach().clone().requires_grad_(True)
    reference_right = right.detach().clone().requires_grad_(True)

    actual = fused_complex_bmm(left, right)
    reference = torch.bmm(reference_left, reference_right)
    gradient = torch.randn(3, 6, 4, device="cuda", dtype=torch.complex64).transpose(
        -2, -1
    )
    actual_gradient = torch.autograd.grad(actual, (left, right), gradient)
    reference_gradient = torch.autograd.grad(
        reference, (reference_left, reference_right), gradient
    )

    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        actual_gradient[0], reference_gradient[0], atol=3e-5, rtol=3e-5
    )
    torch.testing.assert_close(
        actual_gradient[1], reference_gradient[1], atol=3e-5, rtol=3e-5
    )


@pytest.mark.parametrize(
    ("rows", "cols", "expected"),
    [
        # Measured power-of-two column-tile grids at or above 2**21 outputs.
        (2048, 2048, (64, 1, (64, 32, 1))),
        (2048, 1024, (64, 1, (64, 16, 1))),
        (4096, 512, (64, 1, (64, 8, 2))),
        (8192, 256, (64, 1, (64, 4, 4))),
        (6144, 1024, (64, 1, (64, 16, 3))),
        (4096, 4096, (64, 1, (64, 64, 2))),
        # Small grids keep grouped linear traversal.
        (1024, 1024, (32, 0, (512,))),
        (2048, 512, (32, 0, (512,))),
        # Irregular column-tile counts regress under the 3D grid, including
        # shapes that the former 2**24 threshold already routed there.
        (8192, 768, (32, 0, (3072,))),
        (16384, 640, (32, 0, (5120,))),
        (8192, 2176, (32, 0, (8704,))),
    ],
)
def test_three_m_launch_config_matches_measured_schedule_boundaries(
    rows: int,
    cols: int,
    expected: tuple[int, int, tuple[int, ...]],
) -> None:
    assert _three_m_launch_config(rows, cols, 32, 64) == expected


def test_compensated_fp32_three_m_launch_config_prefers_linear_grid() -> None:
    assert _three_m_launch_config(2048, 2048, 32, 64, prefer_linear=True) == (
        32,
        0,
        (2048,),
    )
    # FP64 keeps the independently measured 3D traversal.
    assert _three_m_launch_config(2048, 2048, 32, 64) == (64, 1, (64, 32, 1))


def test_outer_layout_tile_plan_matches_w12_physical_permutation() -> None:
    packed = (
        17592186044418,
        4294967300,
        36028797018963970,
        70368744177666,
        17179869188,
        35184372088834,
        281474976710658,
        68719476740,
        140737488355330,
        1125899906842626,
        274877906948,
        562949953421314,
        1099511627778,
        4503599627370498,
        2199023255554,
        2251799813685250,
        18014398509481986,
        4398046511108,
        9007199254740994,
    )

    plan = _outer_layout_tile_plan(packed, 2**24, 2**16)

    assert plan is not None
    assert plan.tile_rows == 4
    assert plan.tile_cols == 256
    assert plan.inverse_layout == (
        8589934596,
        137438953476,
        2199023255556,
        35184372088836,
        281474976710658,
        1125899906842626,
        9007199254740996,
        4294967298,
        549755813890,
        68719476738,
        8796093022210,
        1099511627778,
        140737488355330,
        17592186044418,
        2251799813685250,
        562949953421314,
        36028797018963970,
        4503599627370498,
        34359738370,
    )
    assert plan.row_logical_layout == ((1 << 32) | 2, (4 << 32) | 2)
    assert plan.col_logical_layout == (
        (2 << 32) | 4,
        (32 << 32) | 4,
        (512 << 32) | 4,
        (8192 << 32) | 4,
    )
    assert plan.row_physical_layout == ((256 << 32) | 4,)
    assert plan.col_physical_layout == ((1 << 32) | 256,)


def test_outer_layout_tile_plan_rejects_noncompact_layouts() -> None:
    assert _outer_layout_tile_plan(((1 << 32) | 4,), 4, 4) is not None
    assert _outer_layout_tile_plan(((1 << 32) | 4,), 5, 4) is None
    assert _outer_layout_tile_plan(((1 << 32) | 4,), 4, 3) is None
    assert _outer_layout_tile_plan(((2 << 32) | 4,), 4, 4) is None
    assert _outer_layout_tile_plan(((1 << 32) | 3,), 4, 4) is None
    # Both packed axes target stride 1, so the layout is not a bijection.
    assert (
        _outer_layout_tile_plan(
            ((1 << 32) | 2, (1 << 32) | 2),
            4,
            4,
        )
        is None
    )


def test_wide_three_m_launch_config_accepts_irregular_column_grids() -> None:
    assert _three_m_launch_config(8192, 2176, 32, 128) == (
        64,
        1,
        (64, 17, 4),
    )
    assert _three_m_launch_config(8192, 2304, 32, 128) == (
        64,
        1,
        (64, 18, 4),
    )
    assert _three_m_launch_config(4096, 4096, 32, 128) == (
        64,
        1,
        (64, 32, 2),
    )
    # The wide launch order still requires a complete 64-row group.
    assert _three_m_launch_config(4064, 4352, 32, 128) == (32, 0, (4318,))


def test_three_m_complex128_tile_selects_wide_band() -> None:
    expected = (32, 128, 16, 4, 3)
    assert _three_m_complex128_tile(4096, 4096, 1024, torch.complex128) == expected
    assert _three_m_complex128_tile(4096, 4096, 1040, torch.complex128) == expected
    assert _three_m_complex128_tile(4096, 8192, 1024, torch.complex128) == expected
    assert _three_m_complex128_tile(8192, 4096, 2048, torch.complex128) == expected
    assert _three_m_complex128_tile(16384, 1024, 2048, torch.complex128) == expected

    # The wide tile keeps the dedicated 3D launch for irregular column grids.
    assert _three_m_complex128_tile(8192, 2176, 2048, torch.complex128) == (
        32,
        128,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(8192, 2304, 2048, torch.complex128) == (
        32,
        128,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(16384, 1280, 2048, torch.complex128) == (
        32,
        128,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(4064, 4352, 2048, torch.complex128) == (
        32,
        128,
        16,
        4,
        3,
    )

    assert _three_m_complex128_tile(4096, 4096, 1008, torch.complex128) == (
        32,
        64,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(4096, 4096, 768, torch.complex128) == (
        32,
        64,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(4096, 3904, 1024, torch.complex128) == (
        32,
        64,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(4096, 4064, 1024, torch.complex128) == (
        64,
        32,
        16,
        4,
        3,
    )
    assert _three_m_complex128_tile(2048, 2048, 1024, torch.complex128) == (
        32,
        64,
        16,
        4,
        3,
    )


def test_three_m_complex64_tile_matches_measured_fp32_bands() -> None:
    assert _three_m_complex64_tile(512, 512, 512, torch.complex64) == (
        16,
        64,
        32,
        4,
        3,
    )
    assert _three_m_complex64_tile(256, 1024, 8192, torch.complex64) == (
        16,
        64,
        32,
        4,
        3,
    )
    assert _three_m_complex64_tile(768, 768, 768, torch.complex64) == (
        32,
        64,
        32,
        4,
        3,
    )
    assert _three_m_complex64_tile(1024, 1024, 1024, torch.complex64) == (
        32,
        64,
        32,
        4,
        3,
    )
    assert _three_m_complex64_tile(2048, 2048, 2048, torch.complex64) == (
        32,
        64,
        32,
        4,
        3,
    )
    assert _three_m_complex64_tile(4096, 4096, 4096, torch.complex64) == (
        32,
        64,
        32,
        4,
        3,
    )
    assert _three_m_complex64_tile(4096, 2048, 1024, torch.complex64) == (
        32,
        64,
        32,
        4,
        3,
    )

    assert _three_m_complex64_tile(1024, 1024, 512, torch.complex64) is None
    assert _three_m_complex64_tile(1024, 1024, 767, torch.complex64) is None
    assert _three_m_complex64_tile(1024, 1024, 1032, torch.complex64) is None
    assert _three_m_complex64_tile(128, 1024, 1024, torch.complex64) is None
    assert _three_m_complex64_tile(1024, 1024, 1024, torch.complex128) is None
    assert _three_m_complex64_tile(1024, 992, 1024, torch.complex64) is None


@pytest.mark.parametrize(
    ("rows", "cols", "reduction", "expected_split"),
    [
        # Low-reduction occupancy measurements.
        (256, 256, 768, 6),
        (320, 320, 768, 4),
        (384, 384, 768, 3),
        (448, 448, 768, 3),
        (384, 512, 768, 3),
        (384, 768, 1024, 4),
        (512, 512, 256, 2),
        (512, 512, 512, 4),
        (512, 512, 4096, 4),
        (256, 256, 1536, 12),
        (256, 256, 32768, 16),
        (256, 512, 1024, 8),
        (256, 2048, 1024, 2),
        (768, 768, 256, 2),
        (768, 768, 768, 3),
        (768, 768, 1024, 4),
        (768, 768, 2048, 4),
        # K=4096: program targets and orientation-specific branches.
        (256, 1024, 4096, 4),
        (256, 1536, 4096, 8),
        (256, 2048, 4096, 8),
        (384, 384, 4096, 16),
        (384, 512, 4096, 4),
        (384, 768, 4096, 8),
        (384, 1024, 4096, 8),
        (448, 1024, 4096, 8),
        (512, 512, 4096, 4),
        (512, 640, 4096, 4),
        (512, 768, 4096, 4),
        (512, 1024, 4096, 4),
        (576, 1024, 4096, 4),
        (640, 512, 4096, 4),
        (768, 512, 4096, 8),
        (768, 768, 4096, 4),
        (1024, 384, 4096, 8),
        # K=6144: calibrated target bands include k=3, 4, 6, 8, and 12.
        (256, 1024, 6144, 4),
        (256, 1536, 6144, 6),
        (256, 2048, 6144, 8),
        (384, 384, 6144, 6),
        (384, 512, 6144, 12),
        (384, 768, 6144, 3),
        (384, 1024, 6144, 6),
        (448, 1024, 6144, 8),
        (512, 512, 6144, 4),
        (512, 768, 6144, 6),
        (512, 1024, 6144, 8),
        (576, 1024, 6144, 3),
        (640, 512, 6144, 4),
        (768, 512, 6144, 6),
        (768, 768, 6144, 3),
        (1024, 384, 6144, 8),
        # K=8192: transposed 192-tile grids need different split factors.
        (256, 1024, 8192, 16),
        (256, 1536, 8192, 8),
        (256, 2048, 8192, 8),
        (384, 384, 8192, 16),
        (384, 512, 8192, 16),
        (384, 768, 8192, 8),
        (384, 1024, 8192, 8),
        (448, 1024, 8192, 8),
        (512, 512, 8192, 8),
        (512, 640, 8192, 4),
        (512, 768, 8192, 8),
        (512, 1024, 8192, 8),
        (576, 1024, 8192, 4),
        (640, 512, 8192, 4),
        (768, 512, 8192, 8),
        (768, 768, 8192, 4),
        (1024, 384, 8192, 16),
    ],
)
def test_splitk_plan_matches_measured_dispatch(
    rows: int,
    cols: int,
    reduction: int,
    expected_split: int,
) -> None:
    plan = _three_m_complex64_splitk_plan(rows, cols, reduction, torch.complex64)
    assert plan == ((32, 64, 32, 4, 3), expected_split)


def test_splitk_plan_rejects_measured_regressions_and_invalid_shapes() -> None:
    # 192 base tiles regress below K=4096; 384 base tiles regress through
    # every measured K.  The 1024-squared tile already fills the GPU.
    assert _three_m_complex64_splitk_plan(384, 1024, 2048, torch.complex64) is None
    assert _three_m_complex64_splitk_plan(512, 768, 2048, torch.complex64) is None
    assert _three_m_complex64_splitk_plan(768, 1024, 4096, torch.complex64) is None
    assert _three_m_complex64_splitk_plan(1024, 1024, 1024, torch.complex64) is None
    assert _three_m_complex64_splitk_plan(256, 256, 768, torch.complex128) is None
    assert _three_m_complex64_splitk_plan(257, 256, 768, torch.complex64) is None
    assert _three_m_complex64_splitk_plan(256, 256, 128, torch.complex64) is None


def test_guarded_fp16x3_scratch_bytes_counts_prescaled_copies() -> None:
    assert _guarded_fp16x3_scratch_bytes(1024, 2048, 768) == 8 * (
        1024 * 768 + 768 * 2048
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_guarded_fp16x3_dispatch_requires_measured_tile_and_layout() -> None:
    rows = cols = reduction = 1152
    tile = _three_m_complex64_tile(rows, cols, reduction, torch.complex64)
    assert tile == (32, 64, 32, 4, 3)
    left = torch.empty((1, rows, reduction), dtype=torch.complex64, device="cuda")
    right = torch.empty((1, reduction, cols), dtype=torch.complex64, device="cuda")
    out = torch.empty((1, rows, cols), dtype=torch.complex64, device="cuda")
    assert _guarded_fp16x3_eligible(left, right, out, rows, cols, reduction, tile)
    assert not _guarded_fp16x3_eligible(
        left, right, out, rows, cols, reduction, (32, 64, 16, 4, 3)
    )
    transposed = left.transpose(-1, -2)
    assert not _guarded_fp16x3_eligible(
        transposed, right, out, rows, cols, reduction, tile
    )
    cpu_left = torch.empty((1, rows, reduction), dtype=torch.complex64)
    cpu_right = torch.empty((1, reduction, cols), dtype=torch.complex64)
    cpu_out = torch.empty((1, rows, cols), dtype=torch.complex64)
    assert not _guarded_fp16x3_eligible(
        cpu_left, cpu_right, cpu_out, rows, cols, reduction, tile
    )
    small_rows = small_cols = small_reduction = 1024
    small_left = torch.empty(
        (1, small_rows, small_reduction),
        dtype=torch.complex64,
        device="cuda",
    )
    small_right = torch.empty(
        (1, small_reduction, small_cols),
        dtype=torch.complex64,
        device="cuda",
    )
    small_out = torch.empty(
        (1, small_rows, small_cols),
        dtype=torch.complex64,
        device="cuda",
    )
    assert not _guarded_fp16x3_eligible(
        small_left,
        small_right,
        small_out,
        small_rows,
        small_cols,
        small_reduction,
        tile,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_guarded_fp16x3_production_route_matches_complex128_reference() -> None:
    rows = cols = reduction = 1152
    generator = torch.Generator(device="cuda").manual_seed(2026122506)
    left = torch.randn(
        (1, rows, reduction),
        dtype=torch.complex64,
        device="cuda",
        generator=generator,
    )
    right = torch.randn(
        (1, reduction, cols),
        dtype=torch.complex64,
        device="cuda",
        generator=generator,
    )
    actual = tn_matmul(left, right)
    reference = torch.bmm(left.to(torch.complex128), right.to(torch.complex128))
    relative = float(
        ((actual.to(torch.complex128) - reference).norm() / reference.norm()).item()
    )
    assert relative < 2.0e-6
    out = torch.empty_like(actual)
    state, stats = _launch_guarded_fp16x3_complex64(
        left, right, out, rows, cols, reduction
    )
    torch.cuda.synchronize()
    assert int(state[2].item()) == 0
    assert bool(torch.isfinite(stats).all().item())
    assert float(((out - actual).norm() / actual.norm()).item()) < 1.0e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_guarded_fp16x3_tn_matmul_uses_guard_route(monkeypatch) -> None:
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm

    calls = {"guard": 0, "legacy": 0}
    original_guard = complex_bmm._launch_guarded_fp16x3_complex64
    original_legacy = complex_bmm._launch_three_m_tf32x3_tile

    def guard_spy(*args, **kwargs):
        calls["guard"] += 1
        return original_guard(*args, **kwargs)

    def legacy_spy(*args, **kwargs):
        calls["legacy"] += 1
        return original_legacy(*args, **kwargs)

    monkeypatch.setattr(complex_bmm, "_launch_guarded_fp16x3_complex64", guard_spy)
    monkeypatch.setattr(complex_bmm, "_launch_three_m_tf32x3_tile", legacy_spy)
    rows = cols = reduction = 1152
    generator = torch.Generator(device="cuda").manual_seed(2026122506)
    left = torch.randn(
        (1, rows, reduction),
        dtype=torch.complex64,
        device="cuda",
        generator=generator,
    )
    right = torch.randn(
        (1, reduction, cols),
        dtype=torch.complex64,
        device="cuda",
        generator=generator,
    )
    tn_matmul(left, right)
    torch.cuda.synchronize()
    assert calls == {"guard": 1, "legacy": 0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("rows", "cols", "reduction", "expected_split"),
    [
        (256, 256, 768, 6),
        (384, 768, 1024, 4),
        (512, 512, 512, 4),
        (768, 768, 256, 2),
        (256, 256, 32768, 16),
        (256, 2048, 1024, 2),
        (384, 1024, 4096, 8),
        (512, 768, 4096, 4),
        (768, 512, 4096, 8),
        (1024, 384, 4096, 8),
        (384, 512, 6144, 12),
        (384, 768, 6144, 3),
        (1024, 384, 8192, 16),
    ],
)
def test_splitk_production_route_matches_complex128_reference(
    rows: int,
    cols: int,
    reduction: int,
    expected_split: int,
    monkeypatch,
) -> None:
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm

    calls = {"split": 0, "legacy": 0, "observed_split": None}
    original_split = complex_bmm._launch_three_m_complex64_splitk_tile
    original_legacy = complex_bmm._launch_three_m_tf32x3_tile

    def split_spy(*args, **kwargs):
        calls["split"] += 1
        calls["observed_split"] = args[-1]
        return original_split(*args, **kwargs)

    def legacy_spy(*args, **kwargs):
        calls["legacy"] += 1
        return original_legacy(*args, **kwargs)

    monkeypatch.setattr(complex_bmm, "_launch_three_m_complex64_splitk_tile", split_spy)
    monkeypatch.setattr(complex_bmm, "_launch_three_m_tf32x3_tile", legacy_spy)
    generator = torch.Generator(device="cuda").manual_seed(2026122802)
    left = torch.randn(
        (1, rows, reduction),
        dtype=torch.complex64,
        device="cuda",
        generator=generator,
    )
    right = torch.randn(
        (1, reduction, cols),
        dtype=torch.complex64,
        device="cuda",
        generator=generator,
    )
    actual = tn_matmul(left, right)
    reference = torch.bmm(left.to(torch.complex128), right.to(torch.complex128))
    relative = float(
        ((actual.to(torch.complex128) - reference).norm() / reference.norm()).item()
    )
    assert relative < 2.0e-6
    assert calls == {
        "split": 1,
        "legacy": 0,
        "observed_split": expected_split,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_splitk_route_rejects_measured_regression_shape(monkeypatch) -> None:
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm

    calls = {"split": 0, "legacy": 0}
    original_split = complex_bmm._launch_three_m_complex64_splitk_tile
    original_legacy = complex_bmm._launch_three_m_tf32x3_tile

    def split_spy(*args, **kwargs):
        calls["split"] += 1
        return original_split(*args, **kwargs)

    def legacy_spy(*args, **kwargs):
        calls["legacy"] += 1
        return original_legacy(*args, **kwargs)

    monkeypatch.setattr(complex_bmm, "_launch_three_m_complex64_splitk_tile", split_spy)
    monkeypatch.setattr(complex_bmm, "_launch_three_m_tf32x3_tile", legacy_spy)
    left = torch.empty((1, 384, 1024), dtype=torch.complex64, device="cuda")
    right = torch.empty((1, 1024, 1024), dtype=torch.complex64, device="cuda")
    tn_matmul(left, right)
    torch.cuda.synchronize()
    assert calls == {"split": 0, "legacy": 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_splitk_production_route_replays_in_cuda_graph() -> None:
    rows = cols = reduction = 512
    generator = torch.Generator(device="cuda").manual_seed(2026122803)
    left = torch.randn(
        (1, rows, reduction),
        dtype=torch.complex64,
        device="cuda",
        generator=generator,
    )
    right = torch.randn(
        (1, reduction, cols),
        dtype=torch.complex64,
        device="cuda",
        generator=generator,
    )
    warmup = tn_matmul(left, right)
    del warmup
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = tn_matmul(left, right)
    graph.replay()
    torch.cuda.synchronize()
    reference = torch.bmm(left.to(torch.complex128), right.to(torch.complex128))
    relative = float(
        ((output.to(torch.complex128) - reference).norm() / reference.norm()).item()
    )
    assert relative < 2.0e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_guarded_fp16x3_falls_back_for_subnormal_inputs() -> None:
    rows = cols = reduction = 768
    left = torch.zeros((1, rows, reduction), dtype=torch.complex64, device="cuda")
    right = torch.zeros((1, reduction, cols), dtype=torch.complex64, device="cuda")
    left[0, 0, 0] = complex(1.0e-40, 0.0)
    right[0, 0, 0] = complex(1.0, 0.0)
    out = torch.empty((1, rows, cols), dtype=torch.complex64, device="cuda")
    state, stats = _launch_guarded_fp16x3_complex64(
        left, right, out, rows, cols, reduction
    )
    torch.cuda.synchronize()
    assert int(state[2].item()) == 1
    assert bool(torch.isfinite(stats).all().item())
    actual = float(out[0, 0, 0].real.item())
    assert actual > 0.0
    assert abs(actual - 1.0e-40) <= 1.0e-43


def test_two_level_strassen_dispatches_one_grouped_three_m(monkeypatch) -> None:
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm_strassen

    calls: list[tuple[str, tuple[int, ...], dict[str, object], tuple]] = []

    class _Spy:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getitem__(self, grid: object):
            normalized = (
                tuple(int(item) for item in grid)
                if isinstance(grid, tuple)
                else (int(grid),)
            )

            def launch(*args: object, **kwargs: object) -> None:
                shapes = tuple(
                    tuple(arg.shape) for arg in args if isinstance(arg, torch.Tensor)
                )
                calls.append(
                    (
                        self.name,
                        normalized,
                        kwargs,
                        shapes,
                    )
                )

            return launch

    def grouped(
        left: torch.Tensor,
        right: torch.Tensor,
        out: torch.Tensor,
        inner: int,
    ) -> None:
        calls.append(
            (
                "grouped_three_m",
                (inner,),
                {},
                (tuple(left.shape), tuple(right.shape), tuple(out.shape)),
            )
        )

    monkeypatch.setattr(
        complex_bmm_strassen,
        "_strassen_two_level_prepare_complex128",
        _Spy("prepare"),
    )
    monkeypatch.setattr(
        complex_bmm_strassen,
        "_strassen_two_level_combine_complex128",
        _Spy("combine"),
    )
    monkeypatch.setattr(
        complex_bmm_strassen, "_launch_three_m_grouped_complex128", grouped
    )

    left = torch.empty((1, 256, 256), dtype=torch.complex128)
    right = torch.empty_like(left)
    output = complex_bmm_strassen._strassen_two_level_complex_product(left, right)

    assert output.shape == left.shape
    assert output.dtype == left.dtype
    assert [call[0] for call in calls] == [
        "prepare",
        "prepare",
        "grouped_three_m",
        "combine",
    ]
    assert calls[0][1] == (32,)
    assert calls[0][2]["side"] == 0
    assert calls[1][2]["side"] == 1
    assert calls[2][3] == (
        (49, 64, 64),
        (49, 64, 64),
        (49, 64, 64),
    )


def test_strassen_complex128_dispatch_boundaries() -> None:
    for dim in (4096, 4352, 4608, 5376, 6144, 8192):
        assert _strassen_complex128_enabled(
            1, dim, dim, dim, torch.complex128, 80 * 2**30
        )
    for dim in (4096, 4608, 6144, 8192):
        assert _strassen_complex128_two_level_enabled(dim)
    # Full-sweep paired measurements keep these sizes on one-level Strassen.
    for dim in (4352, 5376):
        assert not _strassen_complex128_two_level_enabled(dim)

    assert not _strassen_complex128_enabled(
        2, 4096, 4096, 4096, torch.complex128, 80 * 2**30
    )
    assert not _strassen_complex128_enabled(
        1, 3840, 3840, 3840, torch.complex128, 80 * 2**30
    )
    assert not _strassen_complex128_enabled(
        1, 8448, 8448, 8448, torch.complex128, 80 * 2**30
    )
    assert not _strassen_complex128_enabled(
        1, 4096, 4096, 2048, torch.complex128, 80 * 2**30
    )
    assert not _strassen_complex128_enabled(
        1, 4096, 4096, 4096, torch.complex64, 80 * 2**30
    )
    assert not _strassen_complex128_enabled(
        1, 4096, 4096, 4096, torch.complex128, 2 * 192 * 4096 * 4096 - 1
    )
    assert _strassen_complex128_enabled(
        1, 4096, 4096, 4096, torch.complex128, 2 * 192 * 4096 * 4096
    )


def test_strassen_complex64_dispatch_boundaries() -> None:
    # One level of Strassen only pays for itself from 4096 upward on FP32.
    for dim in (4096, 6144, 8192):
        assert _strassen_complex64_enabled(
            1, dim, dim, dim, torch.complex64, 80 * 2**30
        )

    assert not _strassen_complex64_enabled(
        1, 2048, 2048, 2048, torch.complex64, 80 * 2**30
    )
    assert not _strassen_complex64_enabled(
        1, 4096, 4096, 2048, torch.complex64, 80 * 2**30
    )
    assert not _strassen_complex64_enabled(
        2, 4096, 4096, 4096, torch.complex64, 80 * 2**30
    )
    assert not _strassen_complex64_enabled(
        1, 3840, 3840, 3840, torch.complex64, 80 * 2**30
    )
    assert not _strassen_complex64_enabled(
        1, 8448, 8448, 8448, torch.complex64, 80 * 2**30
    )
    assert not _strassen_complex64_enabled(
        1, 4096, 4096, 4096, torch.complex128, 80 * 2**30
    )
    assert not _strassen_complex64_enabled(
        1, 4096, 4096, 4096, torch.complex64, 2 * 66 * 4096 * 4096 - 1
    )
    assert _strassen_complex64_enabled(
        1, 4096, 4096, 4096, torch.complex64, 2 * 66 * 4096 * 4096
    )
