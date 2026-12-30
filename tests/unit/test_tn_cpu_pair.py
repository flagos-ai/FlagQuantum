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


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize(
    "lhs,rhs,out",
    [
        ("abcde", "decfa", "bcaf"),
        ("ij", "ji", ""),
        ("i", "j", "ji"),
        ("ij", "jk", "ik"),
    ],
)
def test_seed_layout_with_independent_equation_labels(
    dtype: torch.dtype, lhs: str, rhs: str, out: str
) -> None:
    def operand(labels: str) -> torch.Tensor:
        shape = tuple(2 + ord(k) % 3 for k in labels)
        return torch.randn(shape, dtype=dtype).requires_grad_()

    a, b = operand(lhs), operand(rhs)
    value = torch.einsum(f"{lhs},{rhs}->{out}", a, b)
    seed = torch.randn((*value.shape, 2), dtype=dtype)[..., 0].conj()
    expected = torch.autograd.grad(value, (a, b), grad_outputs=seed)
    actual = cpu_pullback(
        f"{out},{rhs}->{lhs}", f"{lhs},{out}->{rhs}".upper(), seed, a, b
    )
    torch.testing.assert_close(actual, expected)


def test_unrelated_equations_retain_separate_layouts() -> None:
    a, b, seed = torch.randn(3, 3, 3, dtype=torch.complex128).unbind()
    actual = cpu_pullback("ij,jk->ik", "ij,jk->ik", seed, a, b)
    torch.testing.assert_close(actual, (seed @ b.conj(), a.conj() @ seed))


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_saved_pair_layout_is_reusable_for_both_adjoints(dtype: torch.dtype) -> None:
    from flagquantum.runtime.executors.tensor_network.cpu_pair import (
        matrix_pair_with_tape,
    )

    a = torch.randn(2, 3, 4, 5, dtype=dtype).conj().requires_grad_()
    b = torch.randn(5, 6, 3, 2, dtype=dtype).requires_grad_()
    equation = "bikj,jlib->lbk"
    expected = torch.einsum(equation, a, b)
    actual, left, right = matrix_pair_with_tape(equation, a, b)
    torch.testing.assert_close((actual, left, right), (expected, a, b))
    # Both contracted axes can now be merged without another copy.
    left.permute(0, 2, 1, 3).view(2, 4, 15)
    right.permute(3, 2, 0, 1).view(2, 15, 6)
    seed = torch.randn_like(expected)
    grads = torch.autograd.grad(expected, (a, b), grad_outputs=seed)
    observed = cpu_pullback("lbk,jlib->bikj", "bikj,lbk->jlib", seed, left, right)
    torch.testing.assert_close(observed, grads)


def test_row_batched_product_shares_rhs_and_preserves_adjoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.tensor_network.cpu_pair import (
        _row_batched_product,
    )

    a = torch.randn(1, 32, 7, dtype=torch.float64, requires_grad=True)
    b = torch.randn(1, 7, 13, dtype=torch.float64, requires_grad=True)
    original = torch.bmm
    expected = original(a, b)

    def check(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        assert left.shape == (4, 8, 7)
        assert right.shape == (4, 7, 13)
        assert right.stride(0) == 0
        assert left.data_ptr() == a.data_ptr()
        assert right.data_ptr() == b.data_ptr()
        return original(left, right)

    monkeypatch.setattr(torch, "bmm", check)
    actual = _row_batched_product(a, b)
    torch.testing.assert_close(actual, expected)
    seed = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (a, b), seed),
        torch.autograd.grad(expected, (a, b), seed),
    )


@pytest.mark.parametrize("m,n", [(1, 1), (1, 8), (8, 1)])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_unit_seed_axes_use_outer_products(
    m: int, n: int, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = torch.randn(2, 4, m, dtype=dtype).transpose(1, 2).requires_grad_()
    b = torch.randn(2, n, 4, dtype=dtype).mH.requires_grad_()
    output = torch.einsum("bij,bjk->kbi", a, b)
    seed = torch.randn_like(output).conj()
    expected = torch.autograd.grad(output, (a, b), grad_outputs=seed)
    product = torch.bmm

    def check_inner(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        assert x.size(2) > 1
        return product(x, y)

    monkeypatch.setattr(torch, "bmm", check_inner)
    actual = cpu_pullback("kbi,bjk->bij", "bij,kbi->bjk", seed, a, b)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("left_adjoint", [False, True])
@pytest.mark.parametrize("parts", [4, 8, 16])
def test_split_k_pullback_preserves_complex_views_and_gradients(
    left_adjoint: bool, parts: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.simulation.tensor_network.stages import _split_k_pullback

    a = torch.randn(1, 48, 7, dtype=torch.complex128)
    b = torch.randn(1, 48, 5, dtype=torch.complex128)
    if left_adjoint:
        lhs, rhs = a.mH, b
    else:
        lhs, rhs = a.mT.contiguous(), b.mT.contiguous().mH
    lhs.requires_grad_()
    rhs.requires_grad_()
    original = torch.bmm
    expected = original(lhs, rhs)

    def check(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        assert x.shape == (parts, 7, 48 // parts)
        assert y.shape == (parts, 48 // parts, 5)
        assert x.data_ptr() == lhs.data_ptr() and y.data_ptr() == rhs.data_ptr()
        assert x.is_conj() == left_adjoint and y.is_conj() != left_adjoint
        return original(x, y)

    monkeypatch.setattr(torch, "bmm", check)
    actual = _split_k_pullback(lhs, rhs, parts)
    torch.testing.assert_close(actual, expected)
    seed = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (lhs, rhs), seed),
        torch.autograd.grad(expected, (lhs, rhs), seed),
    )


def test_paired_grid_preserves_the_extra_leading_row_axis() -> None:
    from flagquantum.runtime.executors.tensor_network.cpu_pair import (
        _layout,
        matrix_pair_with_tape,
    )

    # Model a compact 25-axis operand with the two local rows prepended.
    # Unit extents keep the test small without changing the label mapping.
    axes = "abcdefghijklmnopqrstuvw"
    equation = f"Z{axes}xy,ZyA->Z{axes}xA"
    a = torch.randn(
        (2,) + (1,) * len(axes) + (3, 4), dtype=torch.complex128, requires_grad=True
    )
    b = torch.randn(2, 4, 5, dtype=torch.complex128, requires_grad=True)
    assert _layout(equation, a.shape, b.shape) is not None
    assert (
        _layout(equation, torch.Size((3, *a.shape[1:])), torch.Size((3, 4, 5))) is None
    )
    value, x, y = matrix_pair_with_tape(equation, a, b)
    expected = torch.bmm(a.reshape(2, 3, 4), b).view_as(value)
    torch.testing.assert_close(value, expected)
    seed = torch.randn_like(value)
    gradients = cpu_pullback(
        f"Z{axes}xA,ZyA->Z{axes}xy",
        f"Z{axes}xy,Z{axes}xA->ZyA",
        seed,
        x,
        y,
    )
    torch.testing.assert_close(gradients, torch.autograd.grad(expected, (a, b), seed))


def test_paired_splits_bound_partials_and_require_adjoint_layouts() -> None:
    from flagquantum.runtime.executors.tensor_network.cpu_pair import (
        _PAIRED_LEFT_SPLITS,
        _PAIRED_RIGHT_SPLITS,
        _paired_splits,
    )

    def matrix(rows: int, columns: int) -> torch.Tensor:
        return torch.empty(2, rows, columns, device="meta", dtype=torch.complex128)

    for left, table in ((True, _PAIRED_LEFT_SPLITS), (False, _PAIRED_RIGHT_SPLITS)):
        for (m, k, n), parts in table.items():
            a = matrix(k, m).mH if left else matrix(m, k)
            b = matrix(k, n) if left else matrix(n, k).mH
            assert _paired_splits(a, b) == parts
            assert k % parts == 0 and m * n * parts <= 2**20
            assert _paired_splits(a.conj(), b) is None
            assert _paired_splits(a, b.conj()) is None
            assert _paired_splits(a, matrix(k, 2 * n)[:, :, ::2]) is None
    assert _paired_splits(matrix(128, 8).mH, matrix(128, 8)) is None


def test_paired_splits_preserve_broadcast_seed() -> None:
    from flagquantum.runtime.executors.tensor_network.cpu_pair import _paired_splits
    from flagquantum.simulation.tensor_network.stages import _split_k_pullback

    a = torch.empty(2, 262144, 128, device="meta", dtype=torch.complex128).mH
    b = torch.empty(1, 262144, 64, device="meta", dtype=torch.complex128)
    assert _paired_splits(a, b.expand(2, -1, -1)) == 128

    lhs = torch.randn(2, 512, 7, dtype=torch.complex128).mH.requires_grad_()
    seed = torch.randn(1, 512, 5, dtype=torch.complex128, requires_grad=True)
    rhs = seed.expand(2, -1, -1)
    expected = torch.bmm(lhs, rhs)
    actual = torch.cat(
        [_split_k_pullback(lhs[i : i + 1], rhs[i : i + 1], 128) for i in range(2)]
    )
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (lhs, seed), grad),
        torch.autograd.grad(expected, (lhs, seed), grad),
    )


def test_single_row_rank_26_requires_compact_binary_axes() -> None:
    from flagquantum.runtime.executors.tensor_network.cpu_pair import _layout

    outer = "abcdefghijklmnopqr"
    inner = "stuvwxyz"
    rows = "ABCDEFGH"
    equation = f"{rows}{inner},{inner}{outer}->{rows}{outer}"
    left = torch.Size([2] * 16)
    right = torch.Size([2] * 26)
    layout = _layout(equation, left, right)
    assert layout is not None
    assert layout.lhs == (1, 256, 256)
    assert layout.rhs == (1, 256, 262144)
    assert _layout(equation, left, torch.Size((*right[:-1], 3))) is None
    assert (
        _layout(
            f"{rows}{inner},{inner}{outer}Z->{rows}{outer}Z",
            left,
            torch.Size((*right, 2)),
        )
        is None
    )


def test_square_grid_adjoint_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import cpu_pair as kernel

    # Meta layouts reproduce the gate strides without allocating large tapes.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: self.is_meta))
    capability = Mock(return_value=(8, 0))
    split = Mock(return_value=torch.empty(1, 256, 256, device="meta"))
    monkeypatch.setattr(kernel, "cuda_device_capability", capability)
    monkeypatch.setattr(kernel, "_split_k_pullback", split)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    for k, parts in ((2048, 8), (4096, 16), (8192, 16), (16384, 16)):
        a = torch.empty(1, k, 256, device="meta", dtype=torch.complex128)
        b = torch.empty(1, 256, k, device="meta", dtype=torch.complex128)
        for x, y in ((a.mH, a), (b, b.mH)):
            split.reset_mock()
            kernel._adjoint_product(x, y)
            split.assert_called_once_with(x, y, parts)
            assert 256 * 256 * parts <= 2**20
    split.reset_mock()
    kernel._adjoint_product(a.mT, a)
    kernel._adjoint_product(a[:, :1024].mH, a[:, :1024])
    capability.return_value = (9, 0)
    kernel._adjoint_product(a.mH, a)
    capability.return_value = (8, 0)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    kernel._adjoint_product(b, b.mH)
    split.assert_not_called()


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("right", [False, True])
def test_three_real_products_preserve_adjoint_views(left: bool, right: bool) -> None:
    from flagquantum.runtime.executors.tensor_network.cpu_pair import _three_m_product

    generator = torch.Generator().manual_seed(392)
    a = torch.randn(3, 13, 17, dtype=torch.complex128, generator=generator)
    b = torch.randn(3, 17, 11, dtype=torch.complex128, generator=generator)
    if left:
        a = a.mT.contiguous().mH
    if right:
        b = b.mT.contiguous().mH
    expected = torch.bmm(a, b)
    torch.testing.assert_close(_three_m_product(a, b), expected, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(torch.bmm(a, b), expected)


@torch.no_grad()
def test_grid_product_bounds_scratch_and_packing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextvars import copy_context
    from unittest.mock import Mock

    from flagquantum.runtime.executors.tensor_network import cpu_pair as pair

    candidate = Mock()
    monkeypatch.setattr(pair, "_three_m_product", candidate)
    monkeypatch.setattr(torch, "bmm", Mock())
    context = copy_context()
    a = torch.empty((1, 256, 1024), dtype=torch.complex128, device="meta")
    context.run(pair._wide_row_product, a, a.mH)
    context.run(pair._grid_three_m.set, True)
    for other in (a[:, :32], a[:, :128], a.to(torch.complex64), a.expand(128, -1, -1)):
        context.run(pair._wide_row_product, other, other.mH)
    candidate.assert_not_called()
    context.run(pair._wide_row_product, a, a.mH)
    candidate.assert_called_once()
