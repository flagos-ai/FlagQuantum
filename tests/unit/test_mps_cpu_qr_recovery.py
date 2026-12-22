"""Protect exact MPS splits against nonfinite complex64 CPU QR factors."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.factorization import _pair_qr

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("shape", [(4, 8), (1, 16, 16), (3, 2, 8, 4)])
@pytest.mark.parametrize("factor", ["q", "r"])
@torch.no_grad()
def test_only_failed_factors_are_replaced(monkeypatch, shape, factor):
    native = torch.linalg.qr
    matrix = torch.randn(*shape, dtype=torch.complex64)
    matrix[..., -1] = 0
    original_q, original_r = native(matrix, mode="reduced")
    calls = []

    def solver(x, *, mode):
        calls.append((x.dtype, x.shape, mode))
        q, r = native(x, mode=mode)
        if x.dtype == torch.complex64:
            damaged = q if factor == "q" else r
            damaged[(0,) * damaged.ndim] = complex(1, float("nan"))
        return q, r

    monkeypatch.setattr(torch.linalg, "qr", solver)
    q, r = _pair_qr(matrix)
    assert calls == [
        (torch.complex64, shape, "reduced"),
        (torch.complex128, (1, *shape[-2:]), "reduced"),
    ]
    assert q.shape == original_q.shape and r.shape == original_r.shape
    assert q.dtype == r.dtype == matrix.dtype
    torch.testing.assert_close(q @ r, matrix, rtol=1e-5, atol=1e-5)
    gram = q.mH @ q
    identity = torch.eye(gram.size(-1), dtype=q.dtype)
    torch.testing.assert_close(gram, identity.expand_as(gram), atol=1e-5, rtol=1e-5)
    if len(shape) == 4:
        for actual, original in ((q, original_q), (r, original_r)):
            assert torch.equal(actual.flatten(0, 1)[1:], original.flatten(0, 1)[1:])


@pytest.mark.parametrize("reason", ["input", "retry", "cast"])
def test_bad_inputs_and_failed_retries_raise(monkeypatch, reason):
    native = torch.linalg.qr
    matrix = torch.eye(4, dtype=torch.complex64)
    if reason == "input":
        matrix[0, 0] = float("inf")
    calls = []

    def solver(x, *, mode):
        calls.append(x.dtype)
        q, r = native(torch.eye(4, dtype=x.dtype).expand_as(x), mode=mode)
        if x.dtype == torch.complex64 or reason == "retry":
            q.fill_(float("nan"))
        else:
            r.fill_(1e100)
        return q, r

    monkeypatch.setattr(torch.linalg, "qr", solver)
    with pytest.raises(
        RuntimeError,
        match="non-finite input" if reason == "input" else "non-finite factors",
    ):
        _pair_qr(matrix)
    assert len(calls) == (1 if reason == "input" else 2)


def test_finite_factors_with_overflowing_sum_are_kept(monkeypatch):
    x = torch.eye(4, dtype=torch.complex64) * 1e38
    assert not torch.isfinite(x.sum())
    calls = []

    def solver(matrix, *, mode):
        calls.append(matrix.dtype)
        return torch.eye(4, dtype=matrix.dtype), matrix.clone()

    monkeypatch.setattr(torch.linalg, "qr", solver)
    _, r = _pair_qr(x)
    assert torch.equal(r, x)
    assert calls == [torch.complex64]


@torch.no_grad()
def test_rank_deficient_remote_pairs_against_dense(monkeypatch):
    # On Linux with MKL the 29th QR can return nonfinite factors for a
    # finite 16-by-16 matrix. Other backends can solve it on the first try.
    monkeypatch.delenv("FQ_MPS_PRODUCT_LAYERS", raising=False)
    dtype = torch.complex64
    swap = torch.eye(4, dtype=dtype)[[0, 2, 1, 3]]
    cx = torch.eye(4, dtype=dtype)[[0, 1, 3, 2]]
    h = torch.tensor([[1, 1], [1, -1]], dtype=dtype) / 2**0.5
    x = torch.eye(2, dtype=dtype).flip(0)
    c = fq.Circuit(10, dtype=dtype)
    c.any(0, matrix=h, name="prebuilt")
    c.any(0, 9, matrix=swap, name="prebuilt")
    c.any(0, 9, matrix=cx, name="prebuilt")
    for wire in range(9):
        c.any(wire, matrix=x if wire % 2 else h, name="prebuilt")
    c.any(2, 8, matrix=swap, name="prebuilt")
    for wire in range(10):
        c.any(wire, matrix=h if wire % 3 else x, name="prebuilt")
    c.any(1, 6, matrix=swap, name="prebuilt")
    result = run_mps(c, max_bond=32)
    assert result.local_swap_count > 0
    assert not result.truncation_records
    torch.testing.assert_close(result.to_statevector(), c.state(), rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_vectorized_forward_keeps_tensor_only_qr():
    def simulate(gate):
        circuit = fq.Circuit(2, dtype=torch.complex64)
        circuit.any(0, 1, matrix=gate, name="prebuilt")
        return run_mps(circuit, max_bond=2).to_statevector()

    eye = torch.eye(4, dtype=torch.complex64)
    gates = torch.stack((eye, eye.flip(0)))
    actual = torch.vmap(simulate)(gates)
    expected = torch.stack([simulate(gate) for gate in gates])
    torch.testing.assert_close(actual, expected)


def test_compiled_qr_keeps_tensor_only_path():
    x = torch.randn(2, 4, 4, dtype=torch.complex64)
    compiled = torch.compile(_pair_qr, backend="eager", fullgraph=True)
    q, r = compiled(x)
    torch.testing.assert_close(q @ r, x)
