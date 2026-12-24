import pytest
import torch

pytest.importorskip("triton")

from flagquantum.simulation.kernels.triton.numerics.complex_bmm import (
    _complex128_layout_tile,
    _four_dot_complex128_tile,
    _packed_complex_tile,
    _split_dot_blocks,
    _three_m_complex128_tile,
    fused_complex_bmm,
    fused_complex_layout_bmm,
)

pytestmark = [pytest.mark.unit, pytest.mark.triton, pytest.mark.gpu]


def test_complex128_layout_tile_uses_measured_fp64_dispatch() -> None:
    scattered = tuple(range(23))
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
    assert (
        _complex128_layout_tile(16, 2**24 - 1, 16, torch.complex128, scattered) is None
    )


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

    assert _three_m_complex128_tile(512, 512, 512, torch.complex128) is None
    assert _three_m_complex128_tile(1024, 1024, 767, torch.complex128) is None
    assert _three_m_complex128_tile(1024, 1024, 776, torch.complex128) is None
    assert _three_m_complex128_tile(128, 1024, 1024, torch.complex128) is None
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
