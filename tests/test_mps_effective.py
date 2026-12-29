"""Check projected local actions against independently embedded dense operators."""

import json
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.runners.tn import mps_effective
from flagquantum.algorithms.many_body.spin import transverse_field_ising
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term
from flagquantum.simulation.mps.effective import (
    _bind_two_site,
    centered_dmrg_actions,
    effective_hamiltonian,
)
from flagquantum.simulation.mps.mpo import MPOEnvironment, local_mpo
from flagquantum.simulation.mps.state import MPSState
from flagquantum.simulation.numerics.matrix_free.lanczos import (
    _cuda_step,
    _exclude_ritz_check,
    _reorthogonalize,
    lowest_ritz_pair,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "start,width", [(0, 1), (2, 1), (4, 1), (0, 2), (1, 2), (3, 2)]
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_local_projection(start: int, width: int, device: str) -> None:
    generator = torch.Generator().manual_seed(237)
    psi = torch.randn(32, dtype=torch.complex128, generator=generator).to(device)
    state = MPSState.from_statevector(psi / psi.norm(), 5)
    state.move_orthogonality_center(start)
    terms = [(0.31, ()), (-0.4, ((0, "y"),)), (0.22, ((4, "x"),))]
    terms.extend([(float(i + 1), ((i, "z"), (i + 1, "y"))) for i in range(4)])
    cores, shift = local_mpo(terms, 5, psi)
    env = MPOEnvironment(state.tensors, cores)
    action = effective_hamiltonian(env, start, width, offset=shift)
    stop = start + width
    left = psi.new_ones((1, 1))
    for site in state.tensors[:start]:
        left = torch.einsum("ia,apb->ipb", left, site[0]).reshape(-1, site.shape[-1])
    right = psi.new_ones((1, 1))
    for site in reversed(state.tensors[stop:]):
        right = torch.einsum("apb,bj->apj", site[0], right).reshape(site.shape[1], -1)
    local = torch.eye(2**width, dtype=psi.dtype, device=device)
    embedding = torch.kron(torch.kron(left.contiguous(), local), right.T.contiguous())
    h = Hamiltonian([pauli_term(c, dict(ops)) for c, ops in terms])
    projected = embedding.mH @ h.matrix(device=device) @ embedding
    shape = (left.shape[1],) + (2,) * width + (right.shape[0],)
    seed = torch.randn(shape, dtype=psi.dtype, generator=generator).to(device)
    torch.testing.assert_close(action(seed).flatten(), projected @ seed.flatten())
    pair = lowest_ritz_pair(action, seed, max_iterations=seed.numel(), tolerance=1e-10)
    assert pair.converged and pair.residual <= 1e-10
    assert pair.value == pytest.approx(
        torch.linalg.eigvalsh(projected)[0].item(), abs=1e-10
    )
    assert pair.vector.shape == seed.shape
    assert pair.vector.norm().item() == pytest.approx(1.0)
    assert (
        action(pair.vector) - pair.value * pair.vector
    ).norm().item() == pytest.approx(pair.residual)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_packed_two_site_action_reuses_asymmetric_operands(dtype: torch.dtype) -> None:
    gen = torch.Generator().manual_seed(1727)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=dtype, generator=gen)

    left = rand(3, 2, 3).transpose(0, 2)
    right = rand(7, 4, 7).transpose(0, 2)
    first = rand(2, 5, 2, 2)
    second = rand(5, 4, 2, 2)
    apply = _bind_two_site(left, first, second, right)
    for theta in (rand(3, 2, 2, 7), rand(7, 2, 2, 3).transpose(0, 3)):
        # Round the reference only once. Different contraction orders can
        # otherwise accumulate complex64 rounding errors in opposite directions.
        operands = (left, first, second, right, theta)
        expected = torch.einsum(
            "alc,lmpq,mrij,srd,cqjd->apis",
            *(t.to(torch.complex128) for t in operands),
        )
        torch.testing.assert_close(apply(theta), expected.to(dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_bound_action_respects_grad_mode_and_offset() -> None:
    gen = torch.Generator().manual_seed(1727)
    psi = torch.randn(16, dtype=torch.complex128, generator=gen).cuda()
    state = MPSState.from_statevector(psi / psi.norm(), 4)
    state.move_orthogonality_center(1)
    cores, _ = local_mpo([(0.75, ((1, "y"), (2, "x")))], 4, psi)
    cores[1].requires_grad_()
    env = MPOEnvironment(state.tensors, cores)
    theta = (
        torch.randn(2, 2, 2, 2, dtype=psi.dtype, generator=gen).cuda().transpose(1, 2)
    )
    ref = effective_hamiltonian(env, 1, 2)
    with torch.no_grad():
        apply = effective_hamiltonian(env, 1, 2, offset=0.5)
        for x in (theta, theta.conj()):
            torch.testing.assert_close(apply(x), ref(x) + 0.5 * x)
    expected = torch.autograd.grad(ref(theta).real.sum(), cores[1])[0]
    actual = torch.autograd.grad(apply(theta).real.sum(), cores[1])[0]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_packed_lanczos_checks_preserve_thresholds(dtype: torch.dtype) -> None:
    # Exercise the same packing and scalar comparisons on CPU-only CI.
    scale = torch.tensor(0.75, dtype=dtype)
    eps = torch.finfo(dtype).eps
    threshold = eps * scale
    above = torch.nextafter(threshold, torch.ones_like(scale))
    alpha = torch.complex(scale, 64 * threshold)
    assert _cuda_step(alpha, threshold, scale, eps) == (
        True,
        threshold.item(),
        scale.item(),
    )
    assert not _cuda_step(alpha, above, scale, eps)[0]
    assert not _cuda_step(scale, above, scale, eps)[0]
    invalid = torch.complex(scale, 64 * above)
    with pytest.raises(ValueError, match="Hermitian"):
        _cuda_step(invalid, threshold, scale, eps)
    for beta, norm in [(threshold * torch.nan, scale), (threshold, scale * torch.inf)]:
        with pytest.raises(ValueError, match="Non-finite"):
            _cuda_step(invalid, beta, norm, eps)


@pytest.mark.parametrize("scale", [1e-80, 1.0, 1e80])
def test_tridiagonal_screen_never_excludes_a_passing_ritz_vector(scale: float) -> None:
    gen = torch.Generator().manual_seed(173)
    for n in (2, 3, 8, 16, 32, 64):
        for spread in (0, 3, 12):
            diagonal = scale * torch.rand(n, generator=gen, dtype=torch.float64)
            beta = scale * 10 ** (
                -spread * torch.rand(n, generator=gen, dtype=torch.float64)
            )
            tri = diagonal.diag() + beta[:-1].diag(1) + beta[:-1].diag(-1)
            _, vectors = torch.linalg.eigh(tri)
            estimate = (beta[-1] * vectors[-1, 0].abs()).item()
            assert not _exclude_ritz_check(diagonal.tolist(), beta.tolist(), estimate)
            tol = 1e-10 * scale
            if _exclude_ritz_check(diagonal.tolist(), beta.tolist(), tol):
                assert estimate > tol
    assert _exclude_ritz_check([0.0] * 4, [scale] * 4, 1e-10 * scale)


def test_tridiagonal_screen_defers_uncertain_cases() -> None:
    for beta in ([1.0], [0.0, 1.0], [1.0, 0.0], [1e-15, 1.0], [1.0] * 65):
        assert not _exclude_ritz_check([1.0] * len(beta), beta, 1e-12)
    for scale in (1e-200, 1e200):
        assert not _exclude_ritz_check([0.0, 0.0], [scale, scale], scale * 1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_screen_preserves_final_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes: list[int] = []
    eigh = torch.linalg.eigh

    def record(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sizes.append(matrix.shape[0])
        return eigh(matrix)

    monkeypatch.setattr(torch.linalg, "eigh", record)
    diagonal = torch.arange(8, device="cuda", dtype=torch.float64)
    pair = lowest_ritz_pair(
        diagonal.mul, torch.ones_like(diagonal), max_iterations=4, tolerance=1e-12
    )
    assert sizes == [4]
    assert pair.iterations == 4 and not pair.converged
    residual = diagonal * pair.vector - pair.value * pair.vector
    assert pair.residual == pytest.approx(residual.norm().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_large_cuda_reorthogonalization(dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cuda").manual_seed(173)
    active = torch.randn(64, 65536, device="cuda", dtype=dtype, generator=gen) / 256
    w = torch.randn(65536, device="cuda", dtype=dtype, generator=gen)
    expected = w
    for _ in range(2):
        expected = expected - (active.conj() @ expected) @ active
    torch.testing.assert_close(_reorthogonalize(active, w), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_single_iteration_checks_residual_without_eigh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_eigh(matrix: torch.Tensor) -> None:
        pytest.fail("A scalar projection does not require eigendecomposition.")

    monkeypatch.setattr(torch.linalg, "eigh", unexpected_eigh)
    diagonal = torch.tensor([1.0, 3.0], dtype=torch.complex128, device="cuda")
    pair = lowest_ritz_pair(
        diagonal.mul, torch.ones_like(diagonal), max_iterations=1, tolerance=1e-10
    )
    assert not pair.converged and pair.iterations == 1
    assert pair.value == pytest.approx(2.0)
    assert pair.residual == pytest.approx(1.0)
    invariant = lowest_ritz_pair(
        diagonal.mul, diagonal.new_tensor([0, 1]), max_iterations=2, tolerance=1e-10
    )
    assert invariant.converged and invariant.value == 3.0


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
def test_lanczos_iteration_limit_and_invariant_seed(dtype: torch.dtype) -> None:
    diagonal = torch.tensor([1.0, -2.0, 4.0], dtype=dtype)
    limited = lowest_ritz_pair(
        diagonal.mul, torch.ones_like(diagonal), max_iterations=1, tolerance=1e-5
    )
    assert not limited.converged and limited.iterations == 1 and limited.residual > 1
    exact = lowest_ritz_pair(
        diagonal.mul, torch.ones_like(diagonal), max_iterations=5, tolerance=1e-5
    )
    assert exact.converged and exact.value == pytest.approx(-2.0, abs=1e-5)
    invariant = lowest_ritz_pair(
        diagonal.mul, diagonal.new_tensor([0, 0, 1]), max_iterations=3, tolerance=1e-5
    )
    assert invariant.converged and invariant.value == 4.0 and invariant.iterations == 1


def test_lanczos_rejects_invalid_inputs() -> None:
    x = torch.ones(4, dtype=torch.complex128)
    for seed in [x * 0, x * torch.inf]:
        with pytest.raises(ValueError, match="seed"):
            lowest_ritz_pair(torch.neg, seed, max_iterations=1, tolerance=0.01)
    with pytest.raises(ValueError, match="Hermitian"):
        lowest_ritz_pair(lambda v: 1j * v, x, max_iterations=2, tolerance=0.01)
    with pytest.raises(ValueError, match="Non-finite"):
        lowest_ritz_pair(lambda v: v * torch.nan, x, max_iterations=2, tolerance=0.01)
    with pytest.raises(ValueError, match="shape"):
        lowest_ritz_pair(lambda v: v[:1], x, max_iterations=2, tolerance=0.01)


def test_benchmark_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "local.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mps_effective",
            "--sites",
            "8",
            "--bonds",
            "4",
            "--iterations",
            "2",
            "--repeats",
            "1",
            "--output",
            str(output),
        ],
    )
    mps_effective.main()
    payload = json.loads(output.read_text())
    assert payload["distribution_semantics"] == "single_device_fast_path"
    assert payload["scalability_claim_allowed"] is False
    (row,) = payload["rows"]
    assert row["bond"] == 4 and row["iterations"] == 2
    assert all(t > 0 for t in row["median_ms"].values())
    with pytest.raises(ValueError, match="external bonds"):
        mps_effective.measure(8, 16, torch.empty((), dtype=torch.complex128), 1, 2)


def test_two_site_update_reuses_environments_after_split() -> None:
    # With a full basis on each outer qubit the central problem spans all 16 states.
    psi = torch.randn(
        16, generator=torch.Generator().manual_seed(42), dtype=torch.complex128
    )
    state = MPSState.from_statevector(psi / psi.norm(), 4)
    state.move_orthogonality_center(1)
    terms = [(-0.7, ((i, "x"),)) for i in range(4)]
    cores, _ = local_mpo(
        terms + [(-1.0, ((i, "z"), (i + 1, "z"))) for i in range(3)], 4, psi
    )
    env = MPOEnvironment(state.tensors, cores)
    theta = torch.einsum("aib,bjc->aijc", state.tensors[1][0], state.tensors[2][0])
    pair = lowest_ritz_pair(
        effective_hamiltonian(env, 1, 2), theta, max_iterations=16, tolerance=1e-10
    )
    assert pair.converged
    state._split_pair(pair.vector.unsqueeze(0), 1)
    env.invalidate(1, 3)
    action = effective_hamiltonian(env, 2, 1)
    center = state.tensors[2][0]
    torch.testing.assert_close(
        action(center), pair.value * center, atol=1e-10, rtol=1e-10
    )
    exact = transverse_field_ising(4, field=0.7).ground_energy()
    assert pair.value == pytest.approx(exact.item(), abs=1e-10)


def test_invalid_window_and_tensor_are_rejected() -> None:
    site = torch.ones((1, 1, 2, 1), dtype=torch.complex128)
    cores, _ = local_mpo([(1.0, ((0, "z"),))], 1, site)
    env = MPOEnvironment([site], cores)
    with pytest.raises(ValueError, match="one or two"):
        effective_hamiltonian(env, 0, 3)
    with pytest.raises(ValueError, match="outside"):
        effective_hamiltonian(env, 0, 2)
    with pytest.raises(ValueError, match="shape"):
        effective_hamiltonian(env, 0, 1)(site)
    with pytest.raises(ValueError, match="single MPS"):
        effective_hamiltonian(MPOEnvironment([site.expand(2, -1, -1, -1)], cores), 0, 1)


@pytest.mark.parametrize("start", [0, 1, 2])
def test_centered_actions_preserve_noncanonical_overlaps(start: int) -> None:
    generator = torch.Generator().manual_seed(823)
    bonds = [1, 2, 3, 2, 1]
    sites = [
        torch.randn(1, a, 2, b, dtype=torch.complex64, generator=generator) / 2
        for a, b in zip(bonds[:-1], bonds[1:], strict=True)
    ]
    terms = [(0.7, ((0, "y"),)), (-1.3, ((3, "x"),))]
    terms.extend([(1.0, ((i, "z"), (i + 1, "y"))) for i in range(3)])
    cores, _ = local_mpo(terms, 4, sites[0].to(torch.complex128))
    env = MPOEnvironment(sites, cores)
    left, right = env.outside(start, start + 2)
    saved = left.clone(), right.clone()
    shift = (left[0, 0, -1, 0].real if start else 0.0) + (
        right[0, 0, 0, 0].real if start < 2 else 0.0
    )
    apply, verify = centered_dmrg_actions(env, start)
    reference = effective_hamiltonian(env, start, 2)
    x = torch.randn(
        bonds[start], 2, 2, bonds[start + 2], dtype=torch.complex64, generator=generator
    )
    expected = reference(x.to(torch.complex128)) - shift * x.to(torch.complex128)
    torch.testing.assert_close(verify(x.to(torch.complex128)), expected)
    torch.testing.assert_close(
        apply(x), expected.to(torch.complex64), atol=2e-6, rtol=2e-6
    )
    torch.testing.assert_close((left, right), saved, atol=0, rtol=0)


def test_rounded_operator_cannot_certify_a_ritz_pair() -> None:
    diagonal = torch.tensor([1.0, 1.0 + 2e-8], dtype=torch.float64)
    pair = lowest_ritz_pair(
        lambda x: diagonal.float() * x,
        torch.ones(2, dtype=torch.float32),
        verify=lambda x: diagonal * x,
        max_iterations=2,
        tolerance=1e-10,
    )
    assert not pair.converged
    assert pair.vector.dtype == torch.float32
    assert pair.value == pytest.approx(1.0 + 1e-8, abs=1e-14)
    assert pair.residual == pytest.approx(1e-8, abs=1e-14)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("tile", [1, 3, 9])
def test_tiled_update_matches_strided_environment(reverse: bool, tile: int) -> None:
    from flagquantum.simulation.mps.mpo import _advance, _advance_tiled

    generator = torch.Generator().manual_seed(172)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.complex128, generator=generator)

    site = sample(1, 5, 2, 7)
    core = sample(3, 4, 2, 2)
    if reverse:
        site = site.transpose(1, 3)
        core = core.transpose(0, 1)
    env = sample(1, site.shape[1], core.shape[0], site.shape[1]).transpose(1, 3)
    torch.testing.assert_close(
        _advance_tiled(env, site, core, tile), _advance(env, site, core)
    )


def test_restarted_lanczos_shares_budget_and_verifies_candidates() -> None:
    diagonal = torch.tensor([-3.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
    seed = torch.ones(6)
    checks = []

    def verify(x: torch.Tensor) -> torch.Tensor:
        checks.append(x.dtype)
        return diagonal * x

    pair = lowest_ritz_pair(
        diagonal.float().mul,
        seed,
        max_iterations=32,
        krylov_dim=3,
        tolerance=1e-5,
        verify=verify,
    )
    assert pair.converged and 6 < pair.iterations <= 32
    assert pair.value == pytest.approx(-3.0, abs=1e-6)
    assert len(checks) > 1 and set(checks) == {torch.float64}
    expected = (diagonal - pair.value) * pair.vector.double()
    assert pair.residual == pytest.approx(float(expected.norm()), abs=1e-12)
    limited = lowest_ritz_pair(
        diagonal.mul, seed.double(), max_iterations=5, krylov_dim=3, tolerance=1e-12
    )
    assert limited.iterations == 5 and not limited.converged
    invariant = lowest_ritz_pair(
        diagonal.mul,
        torch.eye(6, dtype=diagonal.dtype)[0],
        max_iterations=20,
        krylov_dim=3,
        tolerance=1e-12,
    )
    assert invariant.iterations == 1 and invariant.converged


def test_window_benchmark_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.runners.tn import dmrg_window

    output = tmp_path / "window.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dmrg_window",
            "--bond",
            "5",
            "--iterations",
            "6",
            "--krylov-dim",
            "3",
            "--output",
            str(output),
        ],
    )
    dmrg_window.main()
    row = json.loads(output.read_text())
    assert row["shape"] == [5, 2, 2, 5]
    assert row["krylov_dim"] == 3 and row["iterations"] <= 6
    assert row["split"]["rank"] == 5
    assert row["reconstruction_weight"] == pytest.approx(
        row["split"]["discarded_weight"], abs=1e-6
    )
    assert row["distribution_semantics"] == "single_device_fast_path"
    assert row["scalability_claim_allowed"] is False
    assert all(stage["extra_bytes"] is None for stage in row["stages"].values())


@pytest.mark.parametrize("precondition", [False, True])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_subspace_restarts_against_dense(
    dtype: torch.dtype, precondition: bool
) -> None:
    from flagquantum.simulation.numerics.matrix_free.subspace import subspace_pair

    g = torch.Generator().manual_seed(61)
    a = torch.randn(24, 24, generator=g, dtype=dtype)
    h = a + a.mH
    seed = torch.randn(6, 4, generator=g, dtype=dtype)

    def apply(x: torch.Tensor) -> torch.Tensor:
        return (h @ x.flatten()).view_as(x)

    diagonal = h.diagonal().real.reshape_as(seed) if precondition else None
    pair = subspace_pair(
        apply, seed, krylov_dim=6, max_iterations=150, tolerance=1e-9, diagonal=diagonal
    )
    assert pair.converged and 6 < pair.iterations <= 150
    assert pair.value == pytest.approx(torch.linalg.eigvalsh(h)[0].item(), abs=1e-10)
    assert pair.residual == pytest.approx(
        float((apply(pair.vector) - pair.value * pair.vector).norm()), abs=1e-13
    )
    limited = subspace_pair(
        apply, seed, krylov_dim=4, max_iterations=7, tolerance=1e-12, diagonal=diagonal
    )
    assert limited.iterations == 7 and not limited.converged


def test_davidson_diagonal_fallback() -> None:
    from flagquantum.simulation.numerics.matrix_free.subspace import subspace_pair

    d = torch.arange(8, dtype=torch.float64)
    p = subspace_pair(
        d.mul, torch.ones_like(d), diagonal=d, max_iterations=40, tolerance=1e-11
    )
    assert p.converged and abs(p.value) < 1e-11


def test_verified_restart_corrects_rounded_action() -> None:
    from flagquantum.simulation.numerics.matrix_free.subspace import subspace_pair

    d = torch.arange(1, 13, dtype=torch.float64)

    # The low precision action has a perturbed ground vector.
    def rounded(x: torch.Tensor) -> torch.Tensor:
        return d.float() * x + 2e-6 * x.flip(0)

    p = subspace_pair(
        rounded,
        torch.ones_like(d).float(),
        verify=d.mul,
        krylov_dim=6,
        max_iterations=90,
        tolerance=1e-7,
    )
    assert p.converged and p.residual <= 1e-7
    assert p.vector.dtype == torch.float32
    assert float((d * p.vector - p.value * p.vector).norm()) == pytest.approx(
        p.residual, abs=1e-12
    )


@pytest.mark.parametrize("start", [0, 1, 2])
@pytest.mark.parametrize("centered", [True, False])
def test_two_site_diagonal_matches_matrix_columns(start: int, centered: bool) -> None:
    from flagquantum.simulation.mps.effective import two_site_diagonal

    g = torch.Generator().manual_seed(42)
    bonds = [1, 2, 3, 2, 1]
    sites = [
        torch.randn(1, a, 2, b, generator=g, dtype=torch.complex128)
        for a, b in zip(bonds[:-1], bonds[1:], strict=True)
    ]
    cores, _ = local_mpo(
        [(0.3, ((0, "y"),)), (-0.7, ((1, "z"), (2, "z"))), (1.5, ((3, "x"),))],
        4,
        sites[0],
    )
    env = MPOEnvironment(sites, cores)
    apply = (
        centered_dmrg_actions(env, start)[1]
        if centered
        else effective_hamiltonian(env, start, 2)
    )
    diagonal = two_site_diagonal(env, start, centered=centered)
    eye = torch.eye(diagonal.numel(), dtype=torch.complex128)
    expected = torch.stack(
        [apply(x.view_as(diagonal)).flatten()[k].real for k, x in enumerate(eye)]
    )
    torch.testing.assert_close(diagonal.flatten(), expected)


def test_cached_readout_after_center_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.mps import mpo

    g = torch.Generator().manual_seed(24)
    bonds = [1, 2, 3, 2, 1]
    sites = [
        torch.randn(1, a, 2, b, generator=g, dtype=torch.complex64)
        for a, b in zip(bonds[:-1], bonds[1:], strict=True)
    ]
    cores, _ = local_mpo(
        [(0.9, ((0, "x"), (1, "y"))), (-0.3, ((3, "z"),))], 4, sites[0].cdouble()
    )
    env = MPOEnvironment(sites, cores)
    env.outside(0, 1)
    sites[0] = sites[0] * 3
    env.invalidate(0, 1)
    expected = mpo.local_energy_and_norm(sites, cores)
    calls = 0
    advance = mpo._advance

    def count(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return advance(a, b, c)

    monkeypatch.setattr(mpo, "_advance", count)
    assert env.local_energy_and_norm() == pytest.approx(expected, rel=1e-12)
    assert calls == 2


@pytest.mark.parametrize("solver", ["thick_restart", "davidson"])
def test_new_window_benchmark_stages(solver: str) -> None:
    from benchmarks.runners.tn.dmrg_window import measure

    row = measure(4, 8, 4, "auto", "cpu", 143, solver, 1e-6)
    assert row["solver"] == solver and row["local_tolerance"] == 1e-6
    assert isinstance(row["stages"], dict) and solver in row["stages"]
    assert row["requested_driver"] == "auto"
