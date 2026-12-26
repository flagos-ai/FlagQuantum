"""Small forward QR must preserve phase-independent MPS observables."""

import pytest
import torch

from flagquantum.simulation.kernels.triton.mps.qr_validation import (
    _defer_qr_validation,
    _native_qr_only,
    _native_qr_only_scope,
    _record_qr_invalid,
)
from flagquantum.simulation.mps import qr_dispatch
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


def test_qr_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FQ_TRITON_MPS_QR", raising=False)
    monkeypatch.delenv("FQ_TRITON_MPS_QR_RECOVERY", raising=False)
    assert not qr_dispatch._allow_pair_qr(MPSConfig(), 12)
    assert not qr_dispatch._allow_pair_qr_recovery()
    monkeypatch.setenv("FQ_TRITON_MPS_QR", "1")
    assert qr_dispatch._allow_pair_qr(MPSConfig(max_bond=64), 12)
    assert not qr_dispatch._allow_pair_qr_recovery()
    assert not qr_dispatch._allow_pair_qr(MPSConfig(max_bond=63), 12)
    assert not qr_dispatch._allow_pair_qr(MPSConfig(cutoff=1e-8), 12)
    assert qr_dispatch._try_pair_qr(torch.eye(4).unsqueeze(0)) is None
    monkeypatch.setenv("FQ_TRITON_MPS_QR_RECOVERY", "1")
    assert qr_dispatch._allow_pair_qr_recovery()
    monkeypatch.setenv("FQ_TRITON_MPS_QR", "0")
    assert not qr_dispatch._allow_pair_qr(MPSConfig(max_bond=64), 12)
    assert qr_dispatch._allow_pair_qr_recovery()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "m,n",
    [
        (2, 2),
        (4, 4),
        (8, 8),
        (16, 16),
        (32, 32),
        (64, 64),
        (17, 29),
        (32, 16),
        (32, 64),
        (64, 32),
    ],
)
def test_householder_reconstruction(m: int, n: int) -> None:
    x = torch.randn(4, 1, n, m, device="cuda", dtype=torch.complex64).mH
    x[1, ..., n // 2 :] = 0
    x[2] = 0
    x[3, ..., 0, 0] = 0
    factors = qr_dispatch._try_pair_qr(x)
    assert factors is not None
    q, r = factors
    torch.testing.assert_close(q @ r, x, atol=1e-5, rtol=1e-5)
    identity = torch.eye(min(m, n), device=x.device, dtype=x.dtype)
    torch.testing.assert_close(
        q.mH @ q, identity.expand_as(q.mH @ q), atol=5e-6, rtol=5e-6
    )
    assert not r.tril(-1).count_nonzero()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exact_circuit_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import flagquantum as fq
    from flagquantum.simulation.mps import run_mps

    monkeypatch.setenv("FQ_TRITON_MPS_QR", "1")
    launcher = qr_dispatch._qr_launcher()
    shapes = []

    def record(matrix):
        shapes.append(matrix.shape)
        return launcher(matrix)

    monkeypatch.setattr(qr_dispatch, "_qr_launcher", lambda: record)
    c = fq.Circuit(6, device="cuda")
    for layer in range(4):
        for i in range(6):
            c.ry(i, theta=0.23 + i)
        for i in range(layer % 2, 5, 2):
            c.cx(i, i + 1)
    state = run_mps(c, device="cuda", max_bond=8)
    assert shapes
    torch.testing.assert_close(
        state.to_statevector().flatten(), c.state().flatten(), atol=1e-5, rtol=1e-5
    )
    shapes.clear()
    run_mps(c, device="cuda", max_bond=4)
    assert not shapes


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("shape", "dispatches"),
    [
        ((1, 16, 64), True),
        ((1, 64, 16), True),
        ((1, 32, 64), True),
        ((1, 64, 32), True),
        ((1, 48, 64), False),
        ((1, 64, 64), False),
        ((1, 128, 16), False),
    ],
)
def test_single_matrix_qr_dispatch_boundary(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int, int],
    dispatches: bool,
) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_QR", "1")
    matrix = torch.empty(shape, device="cuda", dtype=torch.complex64)
    calls = 0

    def launch(operand: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal calls
        calls += 1
        return operand, operand

    monkeypatch.setattr(qr_dispatch, "_qr_launcher", lambda: launch)
    assert (qr_dispatch._try_pair_qr(matrix) is not None) is dispatches
    assert calls == int(dispatches)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qr_rejects_nonfinite_and_unsupported_inputs() -> None:
    matrix = torch.eye(8, device="cuda", dtype=torch.complex64).repeat(2, 1, 1)
    matrix[1, 2, 3] = complex(float("nan"))
    assert qr_dispatch._try_pair_qr(matrix) is None
    assert qr_dispatch._try_pair_qr(matrix.to(torch.complex128)) is None
    assert qr_dispatch._try_pair_qr(matrix.requires_grad_()) is None
    assert qr_dispatch._try_pair_qr(matrix.new_empty((2, 65, 8))) is None


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "value",
    [
        complex(float("nan"), 0.0),
        complex(float("inf"), 0.0),
        complex(0.0, -float("inf")),
    ],
)
def test_deferred_qr_validation_defers_nonfinite_failure(value: complex) -> None:
    matrix = torch.eye(8, device="cuda", dtype=torch.complex64).repeat(2, 1, 1)
    matrix[1, 2, 3] = value

    with _defer_qr_validation() as validation:
        assert qr_dispatch._try_pair_qr(matrix) is not None
        assert validation.read_invalid()
        assert not validation.read_invalid()

    assert qr_dispatch._try_pair_qr(matrix) is None
    with _native_qr_only_scope():
        assert qr_dispatch._try_pair_qr(matrix) is None


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["zero", "rank_one"])
def test_deferred_qr_validation_accepts_degenerate_finite_inputs(kind: str) -> None:
    matrix = torch.zeros(2, 1, 8, 8, device="cuda", dtype=torch.complex64)
    if kind == "rank_one":
        left = torch.randn(2, 1, 8, 1, device="cuda", dtype=torch.complex64)
        right = torch.randn(2, 1, 1, 8, device="cuda", dtype=torch.complex64)
        matrix = left @ right

    with _defer_qr_validation() as validation:
        factors = qr_dispatch._try_pair_qr(matrix)
        assert factors is not None
        assert not validation.read_invalid()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_invalid_gate_qr_replays_the_complete_forward_natively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flagquantum as fq
    from flagquantum.simulation.mps import entrypoints, run_mps

    for flag in (
        "FQ_TRITON_MPS_QR",
        "FQ_TRITON_MPS_TWO_SITE",
        "FQ_TRITON_MPS_GATE_QR",
    ):
        monkeypatch.setenv(flag, "1")
    circuit = fq.Circuit(8, device="cuda")
    for layer in range(4):
        for qubit in range(8):
            circuit.ry(qubit, theta=0.21 + qubit).rz(qubit, theta=0.37 - layer)
        for qubit in range(layer % 2, 7, 2):
            circuit.cx(qubit, qubit + 1)

    launcher = qr_dispatch._gate_qr_launcher()
    launched = 0

    def invalidate_first_launch(
        left: torch.Tensor, gate: torch.Tensor, right: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        nonlocal launched
        pair = launcher(left, gate, right)
        launched += 1
        if launched == 1:
            assert not _native_qr_only()
            assert not _record_qr_invalid(
                torch.ones(left.shape[0], device=left.device, dtype=torch.int32)
            )
        return pair

    monkeypatch.setattr(
        qr_dispatch,
        "_gate_qr_launcher",
        lambda: invalidate_first_launch,
    )
    original_run = entrypoints.run_local_mps
    runs = 0

    def counted_run(*args: object, **kwargs: object) -> object:
        nonlocal runs
        runs += 1
        return original_run(*args, **kwargs)

    monkeypatch.setattr(entrypoints, "run_local_mps", counted_run)
    with torch.no_grad():
        state = run_mps(circuit, device="cuda", max_bond=16)

    assert runs == 2
    assert launched > 0
    torch.testing.assert_close(
        state.to_statevector(),
        circuit.state(),
        atol=1e-5,
        rtol=1e-5,
    )
