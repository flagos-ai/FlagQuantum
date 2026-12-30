"""Numerical checks for open-chain MPO construction, reuse and pair splits."""

import pytest
import torch

from flagquantum.algorithms.many_body.spin import transverse_field_ising
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.mpo import MPOEnvironment, local_mpo
from flagquantum.simulation.mps.state import MPSState
from flagquantum.simulation.mps.tebd import run_tebd
from flagquantum.simulation.tensor_network.observables import _compress_pauli_sum_mpo

pytestmark = pytest.mark.unit


def _state() -> MPSState:
    generator = torch.Generator().manual_seed(13)
    psi = torch.randn(2, 32, dtype=torch.complex128, generator=generator)
    return MPSState.from_statevector(psi / psi.norm(dim=1, keepdim=True), 5)


def test_local_energy_and_gradient_match_termwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _state()
    state.tensors[2].requires_grad_()
    h = Hamiltonian(
        [
            pauli_term(0.1, "I", 0),
            pauli_term(-0.4, "Y", 4),
            pauli_term(0.8, "YX", (0, 1)),
            pauli_term(-0.2, "YZ", (0, 1)),
            pauli_term(0.5, "ZX", (0, 1)),
            pauli_term(0.2, "XY", (1, 2)),
            pauli_term(0.5, "XY", (1, 2)),
            pauli_term(-0.6, "ZZ", (3, 4)),
        ]
    )
    expected = torch.stack([t.expectation(state) for t in h.terms]).sum(0)

    def reject(*args: object, **kwargs: object) -> None:
        pytest.fail("Local energy should use a single MPO pass")

    monkeypatch.setattr(MPSState, "expectation_ps", reject)
    actual = h.expectation(state)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), state.tensors[2])[0],
        torch.autograd.grad(expected.sum(), state.tensors[2])[0],
    )


def test_incremental_environments_reuse_only_untouched_sites() -> None:
    state = _state()
    h = transverse_field_ising(5)
    cores, _ = local_mpo([(-1.0, t.ops) for t in h.terms], 5, state.tensors[0])
    assert max(c.shape[1] for c in cores) == 3
    cache = MPOEnvironment(state.tensors, cores)
    left, right = cache.outside(2, 3)
    cache.outside(0, 0)
    cache.outside(5, 5)
    state.tensors[2] = state.tensors[2].flip(2)
    cache.invalidate(2, 3)
    assert cache.outside(2, 3)[0] is left
    assert cache.outside(2, 3)[1] is right
    psi = state.to_statevector().reshape(2, -1)
    expected = ((psi @ h.matrix().T) * psi.conj()).sum(-1)
    for cut in range(6):
        prefix, suffix = cache.outside(cut, cut)
        torch.testing.assert_close((prefix * suffix).sum((1, 2, 3)), expected)


@pytest.mark.parametrize("move_left", [True, False])
@pytest.mark.parametrize("rank", [1, 4])
def test_sweep_split_matches_dense_svd(move_left: bool, rank: int) -> None:
    state = _state()
    state.move_orthogonality_center(2)
    state.config = MPSConfig(max_bond=rank, cutoff=1e-13)
    theta = torch.einsum("baic,bcjd->baijd", *state.tensors[1:3])
    matrix = state.to_statevector().reshape(2, 4, 8)
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    expected = (u[:, :, :rank] * s[:, None, :rank]) @ vh[:, :rank]
    state._split_pair(theta, 1, move_left=move_left)
    assert state.orthogonality_center == (1 if move_left else 2)
    assert state.mixed_canonical_residual() < 1e-10
    torch.testing.assert_close(state.to_statevector().reshape_as(expected), expected)
    assert state.truncation_records[-1].discarded_weight == pytest.approx(
        s[:, rank:].square().sum(1).max().item()
    )


@pytest.mark.parametrize("n", [1, 2, 5])
def test_streamed_pauli_sum_matches_product_terms(
    n: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = torch.Generator().manual_seed(4)
    products = torch.randn(9, n, 2, 2, dtype=torch.complex128, generator=generator)
    weights = torch.randn(9, dtype=torch.complex128, generator=generator)

    def reject(*args: object, **kwargs: object) -> None:
        pytest.fail("Compression allocated a dense diagonal")

    monkeypatch.setattr(torch, "eye", reject)
    cores = _compress_pauli_sum_mpo(weights, [list(term) for term in products])
    out = cores[0][0]
    for core in cores[1:]:
        out = torch.einsum("aij,abkl->bikjl", out, core).reshape(
            core.shape[1], out.shape[1] * 2, -1
        )
    expected = torch.zeros_like(out[0])
    for weight, term in zip(weights, products, strict=True):
        op = term[0]
        for matrix in term[1:]:
            op = torch.kron(op, matrix)
        expected += weight * op
    torch.testing.assert_close(out[0], expected)


def test_tebd_compiles_once_and_preserves_identity_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = torch.matrix_exp
    calls = 0

    def counted(matrix: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original(matrix)

    monkeypatch.setattr(torch, "matrix_exp", counted)
    h = Hamiltonian(
        [
            pauli_term(0.5, "I", 0),
            pauli_term(0.2, "Y", 0),
            pauli_term(-1.0, "XZ", (0, 1)),
            pauli_term(0.4, "ZY", (1, 2)),
        ]
    )
    result = run_tebd(h, n_qubits=3, total_time=0.1, time_step=0.02, max_bond=8)
    assert calls == 3
    psi = result.state.to_statevector().reshape(-1)
    torch.testing.assert_close(
        torch.vdot(psi, h.matrix() @ psi).real, psi.real.new_tensor(result.final_energy)
    )


def test_nonlocal_and_trainable_terms_keep_coefficient_gradients() -> None:
    state = _state()
    scale = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    h = Hamiltonian([pauli_term(scale, "XY", (0, 4)), pauli_term(0.2, "Z", 1)])
    energy = h.expectation(state)
    expected = state.expectation_ps(x=[0], y=[4])
    torch.testing.assert_close(
        energy, scale * expected + 0.2 * state.expectation_ps(z=[1])
    )
    torch.testing.assert_close(
        torch.autograd.grad(energy.sum(), scale)[0], expected.sum()
    )


def test_long_chain_has_bounded_channels() -> None:
    n = 512
    terms = [(1.0, ((i, p), (i + 1, p))) for i in range(n - 1) for p in "xyz"]
    cores, _ = local_mpo(terms, n, torch.empty((), dtype=torch.complex64))
    assert sum(core.numel() for core in cores) == 100 * (n - 2) + 40
