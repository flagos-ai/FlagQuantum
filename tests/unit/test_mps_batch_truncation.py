"""Batched MPS truncation must retain the subspace needed by every sample."""

import pytest
import torch

from flagquantum.simulation.mps.factorization import (
    _split_pair_matrix,
    _split_pair_matrix_bucket,
)
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def test_statevector_conversion_preserves_batched_entanglement() -> None:
    states = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [2**-0.5, 0.0, 0.0, 2**-0.5]],
        dtype=torch.complex128,
    )
    result = MPSState.from_statevector(states, 2, config=MPSConfig(cutoff=0.05))
    torch.testing.assert_close(result.to_statevector(), states)
    assert result.bond_dims == (2,)
    assert result.truncation_records[0].discarded_weight == 0.0


@pytest.mark.parametrize("bucketed", [False, True])
@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("max_bond", [None, 2])
def test_shared_rank_preserves_each_samples_cutoff(
    bucketed: bool, requires_grad: bool, max_bond: int | None
) -> None:
    spectra = torch.tensor(
        [[0.9, 0.01, 0.005, 0.001], [0.8, 0.5, 0.3, 0.002]],
        dtype=torch.float64,
    )
    matrix = torch.diag_embed(spectra).requires_grad_(requires_grad)
    # This cell characterizes the rule a truncated split applies to its retained
    # subspace, which is an approximation of the derivative rather than the
    # derivative (see tests/unit/test_mps_truncated_gradient_policy.py). Ask for
    # it explicitly so the assertion below records an authorized rule instead of
    # relying on a silent default.
    config = MPSConfig(
        cutoff=0.05,
        max_bond=max_bond,
        truncated_gradient="projected_stop_subspace",
    )
    if bucketed:
        # Each bond chooses its own rank, while samples share a rank per bond.
        low_rank_bond = matrix[:1].expand_as(matrix)
        result, other_result = _split_pair_matrix_bucket(
            torch.stack((matrix, low_rank_bond)),
            left_dim=2,
            right_dim=2,
            config=config,
        )
        assert other_result[2]["rank"] == 1
    else:
        result = _split_pair_matrix(matrix, left_dim=2, right_dim=2, config=config)

    left, right, diagnostics = result
    rank = 3 if max_bond is None else max_bond
    assert diagnostics["rank"] == rank
    reconstructed = left.reshape(2, 4, rank) @ right.reshape(2, rank, 4)
    expected = matrix.detach().clone()
    expected[:, rank:, :] = 0
    torch.testing.assert_close(reconstructed, expected)
    discarded = spectra[:, rank:].square().sum(dim=-1).max().item()
    assert diagnostics["discarded_weight"] == pytest.approx(discarded)
    if requires_grad:
        reconstructed.square().sum().backward()
        torch.testing.assert_close(matrix.grad, 2 * expected)


@pytest.mark.parametrize("bucketed", [False, True])
@pytest.mark.parametrize("failure", ["none", "q", "r", "persistent"])
def test_cuda_pair_qr_recovery(monkeypatch, bucketed: bool, failure: str) -> None:
    from flagquantum.simulation.mps import factorization

    monkeypatch.delenv("FQ_TRITON_MPS_QR_RECOVERY", raising=False)
    monkeypatch.setattr(factorization, "_is_cuda_tensor", lambda _: True)
    monkeypatch.setattr(factorization, "cuda_stream_is_capturing", lambda device: False)
    monkeypatch.setattr(
        factorization,
        "_try_pair_qr",
        lambda matrix: pytest.fail("disabled recovery must not call Triton"),
    )
    original = torch.linalg.qr
    calls = []

    def solver(matrix: torch.Tensor, *, mode: str):
        calls.append(matrix.dtype)
        q, r = original(matrix, mode=mode)
        if failure == "persistent" or (failure == "q" and len(calls) == 1):
            q.fill_(float("nan"))
        if failure == "r" and len(calls) == 1:
            r.fill_(float("nan"))
        return q, r

    monkeypatch.setattr(torch.linalg, "qr", solver)
    matrix = torch.randn(2, 4, 6, dtype=torch.complex64)
    matrix[..., 2:] = 0

    def split():
        if bucketed:
            return _split_pair_matrix_bucket(
                matrix.unsqueeze(1), left_dim=2, right_dim=3, config=MPSConfig()
            )
        return (
            _split_pair_matrix(matrix, left_dim=2, right_dim=3, config=MPSConfig()),
        )

    if failure == "persistent":
        with pytest.raises(RuntimeError, match="non-finite factors"):
            split()
    else:
        results = split()
        for index, (left, right, info) in enumerate(results):
            assert info["method"] == "qr" and info["rank"] == 4
            expected = matrix[index : index + 1] if bucketed else matrix
            torch.testing.assert_close(left.flatten(1, 2) @ right.flatten(2), expected)
    assert calls == (
        [torch.complex64] if failure == "none" else [torch.complex64, torch.complex128]
    )


@pytest.mark.parametrize("triton_result", ["finite", "none", "nonfinite"])
def test_cuda_pair_qr_triton_failure_recovery(
    monkeypatch, triton_result: str
) -> None:
    from flagquantum.simulation.mps import factorization

    monkeypatch.setenv("FQ_TRITON_MPS_QR_RECOVERY", "1")
    monkeypatch.setattr(factorization, "_is_cuda_tensor", lambda _: True)
    monkeypatch.setattr(factorization, "cuda_stream_is_capturing", lambda device: False)
    original = torch.linalg.qr
    calls = []
    triton_calls = []

    def solver(matrix: torch.Tensor, *, mode: str):
        calls.append(matrix.dtype)
        q, r = original(matrix, mode=mode)
        if len(calls) == 1:
            q.fill_(float("nan"))
        return q, r

    def triton(matrix: torch.Tensor):
        triton_calls.append(matrix.dtype)
        assert calls == [torch.complex64]
        if triton_result == "none":
            return None
        q, r = original(matrix, mode="reduced")
        if triton_result == "nonfinite":
            r.fill_(float("nan"))
        return q, r

    monkeypatch.setattr(torch.linalg, "qr", solver)
    monkeypatch.setattr(factorization, "_try_pair_qr", triton)
    matrix = torch.randn(2, 4, 6, dtype=torch.complex64)
    matrix[..., 2:] = 0

    split = _split_pair_matrix_bucket(
        matrix.unsqueeze(1),
        left_dim=2,
        right_dim=3,
        config=MPSConfig(),
    )

    assert triton_calls == [torch.complex64]
    if triton_result == "finite":
        assert calls == [torch.complex64]
    else:
        assert calls == [torch.complex64, torch.complex128]
    for index, (left, right, info) in enumerate(split):
        assert info["method"] == "qr" and info["rank"] == 4
        torch.testing.assert_close(
            left.flatten(1, 2) @ right.flatten(2), matrix[index : index + 1]
        )


def test_cuda_pair_qr_recovery_preserves_persistent_failure(monkeypatch) -> None:
    from flagquantum.simulation.mps import factorization

    monkeypatch.setenv("FQ_TRITON_MPS_QR_RECOVERY", "1")
    monkeypatch.setattr(factorization, "_is_cuda_tensor", lambda _: True)
    monkeypatch.setattr(factorization, "cuda_stream_is_capturing", lambda device: False)
    original = torch.linalg.qr
    calls = []

    def solver(matrix: torch.Tensor, *, mode: str):
        calls.append(matrix.dtype)
        q, r = original(matrix, mode=mode)
        q.fill_(float("nan"))
        return q, r

    monkeypatch.setattr(torch.linalg, "qr", solver)
    monkeypatch.setattr(factorization, "_try_pair_qr", lambda matrix: None)
    with pytest.raises(RuntimeError, match="non-finite factors"):
        _split_pair_matrix(
            torch.randn(2, 4, 6, dtype=torch.complex64),
            left_dim=2,
            right_dim=3,
            config=MPSConfig(),
        )
    assert calls == [torch.complex64, torch.complex128]


def test_cuda_pair_qr_recovery_skips_successful_native_batches(monkeypatch) -> None:
    from flagquantum.simulation.mps import factorization

    monkeypatch.setenv("FQ_TRITON_MPS_QR_RECOVERY", "1")
    monkeypatch.setattr(factorization, "_is_cuda_tensor", lambda _: True)
    monkeypatch.setattr(factorization, "cuda_stream_is_capturing", lambda device: False)
    monkeypatch.setattr(
        factorization,
        "_try_pair_qr",
        lambda matrix: pytest.fail("successful native QR must not call Triton"),
    )
    matrix = torch.eye(6, dtype=torch.complex64).repeat(2, 1, 1)
    q, r = factorization._pair_qr(matrix)
    torch.testing.assert_close(q @ r, matrix)


def test_cuda_pair_qr_direct_triton_failure_is_not_retried(monkeypatch) -> None:
    from flagquantum.simulation.mps import factorization

    monkeypatch.setenv("FQ_TRITON_MPS_QR_RECOVERY", "1")
    monkeypatch.setattr(factorization, "_is_cuda_tensor", lambda _: True)
    monkeypatch.setattr(factorization, "cuda_stream_is_capturing", lambda device: False)
    original = torch.linalg.qr
    calls = []
    triton_calls = []

    def solver(matrix: torch.Tensor, *, mode: str):
        calls.append(matrix.dtype)
        q, r = original(matrix, mode=mode)
        if len(calls) == 1:
            q.fill_(float("nan"))
        return q, r

    def triton(matrix: torch.Tensor):
        triton_calls.append(matrix.dtype)
        return None

    monkeypatch.setattr(torch.linalg, "qr", solver)
    monkeypatch.setattr(factorization, "_try_pair_qr", triton)
    matrix = torch.randn(2, 4, 6, dtype=torch.complex64)
    matrix[..., 2:] = 0
    q, r = factorization._pair_qr(matrix, allow_triton=True)
    torch.testing.assert_close(q @ r, matrix)
    assert triton_calls == [torch.complex64]
    assert calls == [torch.complex64, torch.complex128]


def test_cuda_pair_qr_recovery_skips_capture_and_wide_inputs(monkeypatch) -> None:
    from flagquantum.simulation.mps import factorization

    monkeypatch.setenv("FQ_TRITON_MPS_QR_RECOVERY", "1")
    monkeypatch.setattr(factorization, "_is_cuda_tensor", lambda _: True)
    monkeypatch.setattr(
        factorization,
        "_try_pair_qr",
        lambda matrix: pytest.fail("unsupported recovery input must not call Triton"),
    )
    matrix = torch.eye(6, dtype=torch.complex64).repeat(2, 1, 1)

    monkeypatch.setattr(factorization, "cuda_stream_is_capturing", lambda device: True)
    q, r = factorization._pair_qr(matrix)
    torch.testing.assert_close(q @ r, matrix)

    monkeypatch.setattr(factorization, "cuda_stream_is_capturing", lambda device: False)
    wide = matrix.to(torch.complex128)
    q, r = factorization._pair_qr(wide)
    torch.testing.assert_close(q @ r, wide)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_exact_cuda_brickwork_qr_preserves_state(monkeypatch) -> None:
    """Seed 302 produces rank-deficient 16x16 QR batches on the fourth layer."""
    import flagquantum as fq
    from flagquantum.simulation.mps import run_mps

    monkeypatch.setenv("FQ_TRITON_MPS_TWO_SITE", "0")
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "1")
    generator = torch.Generator().manual_seed(302)
    circuit = fq.Circuit(12, device="cuda")
    for layer in range(4):
        for wire in range(12):
            circuit.ry(wire, theta=float(torch.randn((), generator=generator)))
            circuit.rz(wire, theta=float(torch.randn((), generator=generator)))
        for wire in range(layer % 2, 11, 2):
            circuit.cx(wire, wire + 1)
    state = run_mps(circuit, device="cuda", cutoff=0.0, max_bond=64)
    assert state.summary()["spatial_two_site_bucket_count"] > 0
    torch.testing.assert_close(
        state.to_statevector().flatten(),
        circuit.state().flatten(),
        atol=2e-6,
        rtol=1e-5,
    )


@pytest.mark.parametrize("cap", [None, 2])
@pytest.mark.parametrize("cutoff", [0.0, 0.25])
def test_bucket_diagnostics_match_per_sample_reductions(
    cap: int | None, cutoff: float
) -> None:
    from flagquantum.simulation.mps.factorization import (
        _bucket_truncation,
        _discarded_weight,
        _select_rank,
    )

    spectra = torch.tensor(
        [
            [[1.0, 0.25, 0.1, 0.01], [0.8, 0.2, 0.05, 0.0]],
            [[1.0, 0.6, 0.4, 0.02], [0.9, 0.5, 0.3, 0.1]],
            [[1.0, 0.7, 0.5, 0.4], [0.9, 0.8, 0.7, 0.3]],
        ]
    )
    ranks, gaps, errors = _bucket_truncation(
        spectra, MPSConfig(max_bond=cap, cutoff=cutoff)
    )
    for i, samples in enumerate(spectra):
        rank = max(_select_rank(s, cap, cutoff) for s in samples)
        assert ranks[i] == rank
        assert errors[i] == pytest.approx(
            max(_discarded_weight(s, rank) for s in samples)
        )
        if rank == samples.shape[-1]:
            assert gaps[i] is None
        else:
            assert gaps[i] == pytest.approx(
                min(float(s[rank - 1] - s[rank]) for s in samples)
            )
