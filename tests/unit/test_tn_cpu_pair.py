"""Check complex contractions for projected, batched CPU training."""

import pytest
import torch

from flagquantum.runtime.executors.tensor_network.cpu_pair import cpu_pair, cpu_pullback

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_batched_pair_and_conjugate_pullback(dtype: torch.dtype) -> None:
    a = torch.randn(3, 4, dtype=dtype).expand(2, 3, 4).requires_grad_()
    b = torch.randn(2, 5, 4, dtype=dtype).transpose(1, 2).conj().requires_grad_()
    equation = "bij,bjk->kbi"
    expected = torch.einsum(equation, a, b)
    seed = torch.randn_like(expected)
    torch.testing.assert_close(cpu_pair(equation, a, b), expected)
    grads = torch.autograd.grad(expected, (a, b), grad_outputs=seed)
    actual = cpu_pullback("kbi,bjk->bij", "bij,kbi->bjk", seed, a, b)
    torch.testing.assert_close(actual, grads)


@pytest.mark.parametrize(
    "equation, left, right",
    [
        ("i,j->ji", (3,), (4,)),
        ("ij,ij->", (3, 4), (3, 4)),
        ("iij,j->i", (3, 3, 4), (4,)),
        ("bij,bjk->bik", (2, 3, 1), (2, 4, 5)),
        ("ij,jk->ik", (3, 0), (0, 4)),
        ("ab,c->bc", (2, 3), (4,)),
    ],
)
def test_regular_and_fallback_pairs(
    equation: str, left: tuple[int, ...], right: tuple[int, ...]
) -> None:
    x = torch.randn(left, dtype=torch.complex128)
    y = torch.randn(right, dtype=torch.complex128)
    torch.testing.assert_close(cpu_pair(equation, x, y), torch.einsum(equation, x, y))
