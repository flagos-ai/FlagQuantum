"""Tensor-level nonfinite diagnostics in explicit TN reverse mode."""

import pytest
import torch

from flagquantum.runtime.executors.tensor_network.finite_checks import (
    _count_nonfinite_tensors,
)

pytestmark = pytest.mark.unit


def test_nonfinite_counts_tensors_including_complex_and_empty_inputs() -> None:
    assert _count_nonfinite_tensors(()) == 0
    values = [
        torch.tensor(float("nan")),
        torch.tensor(0.0),
        torch.empty(0, 2),
        torch.tensor([complex(0, float("inf"))]),
        torch.full((2, 2), float("nan")),
        torch.ones(2, 2),
        torch.full((5, 5), float("-inf")),
    ]
    assert _count_nonfinite_tensors(iter(values)) == 4


def test_nonfinite_slice_batches_cross_chunk_boundary() -> None:
    inputs = torch.zeros(260, 8, 4, 4, dtype=torch.complex128)
    inputs[[0, 127, 128, 259], 1, 2, 3] = inputs.new_tensor(complex(0, float("inf")))
    assert _count_nonfinite_tensors(inputs.unbind()) == 4


def test_nonfinite_counts_large_views_and_repeated_references() -> None:
    large = torch.ones(17, 19, dtype=torch.complex128, requires_grad=True)
    with torch.no_grad():
        large[3, 4] = large.new_tensor(complex(float("inf"), float("nan")))
    small = large[:4, :6].t().conj()
    values = [
        large,
        large.t(),
        small,
        small,
        small.real,
        small.imag,
        large[:0],
        large[:0],
    ]
    assert _count_nonfinite_tensors(values) == 6
    assert large.grad is None
    with torch.no_grad():
        large[3, 4] = 1
    assert _count_nonfinite_tensors(values) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.gpu
@pytest.mark.distributed_accel
def test_nonfinite_counts_mixed_devices_and_dtypes() -> None:
    values = [
        torch.tensor(float("nan")),
        torch.tensor(float("inf"), device="cuda"),
        torch.ones(5, device="cuda", dtype=torch.float64),
        torch.zeros(5, device="cuda", dtype=torch.float64),
        torch.full((129,), -float("inf"), device="cuda"),
    ]
    assert _count_nonfinite_tensors(values) == 3


def test_nonfinite_scalar_fast_path() -> None:
    assert _count_nonfinite_tensors([torch.tensor(float("nan"))]) == 1
    assert _count_nonfinite_tensors([torch.ones(2), torch.empty(0)]) == 0
