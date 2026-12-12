"""Fixed-order complex trace values and gradients across reduction boundaries."""

import pytest
import torch

from flagquantum.simulation.density_matrix.reduction import (
    _complex_projection_product,
    _pairwise_complex_trace,
)

pytestmark = pytest.mark.unit
np = pytest.importorskip("numpy")


@pytest.mark.parametrize(
    "size", (0, 1, 2, 3, 4, 5, 7, 16, 31, 32, 33, 63, 64, 65, 127, 129)
)
@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_complete_complex_trace_matches_pairwise_reference(
    size: int, dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(286)
    matrix = torch.randn(3, size, size, generator=generator, dtype=dtype)
    # Distinct binary scales expose reassociation beyond ordinary allclose tests.
    scales = torch.logspace(-8, 8, size, dtype=matrix.real.dtype)
    matrix = (matrix * scales).requires_grad_()
    actual = _pairwise_complex_trace(matrix)
    expected = np.trace(matrix.detach().numpy(), axis1=-2, axis2=-1)
    np.testing.assert_array_equal(actual.detach().numpy(), expected)
    actual_gradient = torch.autograd.grad(
        actual.real.sum() + 2 * actual.imag.sum(), matrix
    )[0]
    diagonal = torch.eye(size, dtype=dtype).expand(3, -1, -1)
    torch.testing.assert_close(actual_gradient, diagonal * (1 + 2j), atol=0, rtol=0)


def test_projection_product_preserves_complex_values_and_gradients() -> None:
    generator = torch.Generator().manual_seed(1084)
    left = torch.randn(
        32, 32, generator=generator, dtype=torch.complex128
    ).requires_grad_()
    right = torch.randn(
        32, 32, generator=generator, dtype=torch.complex128
    ).requires_grad_()
    actual = _complex_projection_product(left, right)
    expected = left @ right
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
    gradients = torch.autograd.grad(actual.abs().square().sum(), (left, right))
    reference = torch.autograd.grad(expected.abs().square().sum(), (left, right))
    for actual_gradient, expected_gradient in zip(gradients, reference, strict=True):
        torch.testing.assert_close(
            actual_gradient, expected_gradient, rtol=1e-13, atol=1e-12
        )
