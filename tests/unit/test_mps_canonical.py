import pytest
import torch

from flagquantum.simulation.mps.canonicalization import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
    deterministic_mps_qr,
    factor_left_canonical_site,
    factor_right_canonical_site,
    local_mixed_canonical_residual,
    mps_center_norms,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_deterministic_qr_fixes_diagonal_phase_and_reconstructs(dtype):
    matrix = torch.tensor([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]], dtype=dtype)
    first_q, first_r = deterministic_mps_qr(matrix)
    second_q, second_r = deterministic_mps_qr(matrix)
    torch.testing.assert_close(first_q, second_q)
    torch.testing.assert_close(first_r, second_r)
    torch.testing.assert_close(first_q @ first_r, matrix)
    diagonal = torch.diagonal(first_r)
    torch.testing.assert_close(
        diagonal.imag if diagonal.is_complex() else diagonal * 0,
        torch.zeros_like(diagonal.real),
    )
    assert torch.all(diagonal.real >= 0)


def test_left_and_right_canonical_steps_preserve_two_site_state():
    generator = torch.Generator().manual_seed(50)
    left = torch.randn((2, 2, 2, 3), dtype=torch.complex128, generator=generator)
    right = torch.randn((2, 3, 2, 2), dtype=torch.complex128, generator=generator)
    expected = torch.einsum("blsm,bmtr->blstr", left, right)

    canonical_left, right_transfer = factor_left_canonical_site(left)
    updated_right = absorb_left_canonical_transfer(right_transfer, right)
    torch.testing.assert_close(
        torch.einsum("blsm,bmtr->blstr", canonical_left, updated_right), expected
    )

    left_transfer, canonical_right = factor_right_canonical_site(right)
    updated_left = absorb_right_canonical_transfer(left, left_transfer)
    torch.testing.assert_close(
        torch.einsum("blsm,bmtr->blstr", updated_left, canonical_right), expected
    )


@pytest.mark.parametrize("direction", ["left", "right"])
def test_canonical_transfer_bmm_lowering_preserves_values_and_gradients(direction):
    generator = torch.Generator().manual_seed(51)
    left = torch.randn((2, 3, 4), dtype=torch.complex128, generator=generator)
    right = torch.randn((2, 4, 2, 5), dtype=torch.complex128, generator=generator)
    if direction == "left":
        actual_left = left.clone().requires_grad_()
        actual_right = right.clone().requires_grad_()
        expected_left = left.clone().requires_grad_()
        expected_right = right.clone().requires_grad_()
        actual = absorb_left_canonical_transfer(actual_left, actual_right)
        expected = torch.einsum("bij,bjsk->bisk", expected_left, expected_right)
    else:
        previous = right.permute(0, 3, 2, 1).contiguous()
        transfer = left.transpose(-2, -1).contiguous()
        actual_left = previous.clone().requires_grad_()
        actual_right = transfer.clone().requires_grad_()
        expected_left = previous.clone().requires_grad_()
        expected_right = transfer.clone().requires_grad_()
        actual = absorb_right_canonical_transfer(actual_left, actual_right)
        expected = torch.einsum("blpa,bac->blpc", expected_left, expected_right)

    torch.testing.assert_close(actual, expected)
    gradient = torch.randn(actual.shape, dtype=actual.dtype, generator=generator)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(actual_left.grad, expected_left.grad)
    torch.testing.assert_close(actual_right.grad, expected_right.grad)


def test_canonical_residual_and_center_norms_are_local_numerics():
    center = torch.tensor([[[[1.0], [0.0]]], [[[0.0], [2.0]]]], dtype=torch.complex128)
    canonical = torch.eye(2, dtype=torch.complex128).reshape(1, 1, 2, 2)

    residual = local_mixed_canonical_residual({0: canonical, 1: center}, center=1)

    torch.testing.assert_close(residual, torch.zeros((), dtype=torch.float64))
    torch.testing.assert_close(
        mps_center_norms(center), torch.tensor([1.0, 4.0], dtype=torch.float64)
    )


def _reference_local_mixed_canonical_residual(
    tensors: dict[int, torch.Tensor],
    center: int,
) -> torch.Tensor:
    reference = next(iter(tensors.values()))
    residual = torch.zeros((), dtype=torch.float64, device=reference.device)
    for wire, tensor in tensors.items():
        if wire == center:
            continue
        for batch_tensor in tensor:
            if wire < center:
                matrix = batch_tensor.reshape(-1, batch_tensor.shape[-1])
                gram = matrix.mH @ matrix
            else:
                matrix = batch_tensor.reshape(batch_tensor.shape[0], -1)
                gram = matrix @ matrix.mH
            eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
            residual = torch.maximum(
                residual, torch.max(torch.abs(gram - eye)).double()
            )
    return residual


def _embedded_orthonormal_site(
    rows: int,
    columns: int,
    batch_size: int,
    *,
    left_canonical: bool,
) -> torch.Tensor:
    matrices = torch.zeros((batch_size, rows, columns), dtype=torch.complex128)
    diagonal = torch.arange(min(rows, columns))
    matrices[:, diagonal, diagonal] = 1
    if left_canonical:
        return matrices.reshape(batch_size, rows // 2, 2, columns)
    return matrices.reshape(batch_size, rows, 2, columns // 2)


def test_local_mixed_canonical_residual_groups_matching_shapes():
    left_small = _embedded_orthonormal_site(4, 2, 2, left_canonical=True)
    left_small[1, 0, 0, 0] += 2e-4
    left_large = _embedded_orthonormal_site(8, 4, 3, left_canonical=True)
    right_small = _embedded_orthonormal_site(2, 4, 2, left_canonical=False)
    right_large = _embedded_orthonormal_site(3, 6, 2, left_canonical=False)
    right_small[1, 0, 0, 0] -= 3e-4
    center = torch.full((2, 2, 2, 2), float("nan"), dtype=torch.complex128)
    tensors = {
        0: left_small,
        1: left_large,
        2: center,
        3: right_small,
        4: right_large,
    }

    actual = local_mixed_canonical_residual(tensors, center=2)
    expected = _reference_local_mixed_canonical_residual(tensors, center=2)

    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
    assert torch.isfinite(actual)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_local_mixed_canonical_residual_preserves_nonfinite_propagation(value):
    left = _embedded_orthonormal_site(4, 2, 2, left_canonical=True)
    left[1, 0, 0, 0] = value
    right = _embedded_orthonormal_site(2, 4, 2, left_canonical=False)
    tensors = {0: left, 2: right}

    actual = local_mixed_canonical_residual(tensors, center=1)
    expected = _reference_local_mixed_canonical_residual(tensors, center=1)

    torch.testing.assert_close(actual, expected, equal_nan=True)
    assert not torch.isfinite(actual)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("center", [-1, 5])
def test_residual_concatenates_whole_site_batches(
    dtype: torch.dtype, center: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = torch.Generator().manual_seed(158)
    a = torch.randn(3, 4, 2, 4, generator=generator, dtype=dtype, requires_grad=True)
    b = torch.randn(1, 4, 2, 4, generator=generator, dtype=dtype, requires_grad=True)
    c = torch.randn(2, 3, 2, 3, generator=generator, dtype=dtype, requires_grad=True)
    sites = {0: a.transpose(1, 3), 1: b.conj(), 2: c.transpose(1, 3), 3: a[:0]}
    expected = _reference_local_mixed_canonical_residual(sites, center)
    expected_grad = torch.autograd.grad(expected, (a, b, c))
    shapes: list[list[int]] = []
    cat = torch.cat

    def record(parts: list[torch.Tensor]) -> torch.Tensor:
        shapes.append([part.shape[0] for part in parts])
        return cat(parts)

    with monkeypatch.context() as scoped:
        scoped.setattr(torch, "cat", record)
        actual = local_mixed_canonical_residual(sites, center)
    assert shapes == [[3, 1]]
    tol = 2e-5 if dtype == torch.complex64 else 1e-12
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (a, b, c)), expected_grad, rtol=tol, atol=tol
    )
