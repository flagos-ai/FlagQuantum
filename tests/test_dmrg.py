"""End-to-end single-device two-site DMRG checks."""

import json
import sys
from pathlib import Path

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.many_body.spin import (
    heisenberg_chain_hamiltonian,
    transverse_field_ising,
)
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.integration


def test_singlet_workflow() -> None:
    h = heisenberg_chain_hamiltonian(2)
    result = fq.experimental.simulation.run_dmrg(h, n_qubits=2, max_bond=4)
    assert result.converged
    assert result.energy == pytest.approx(-3.0, abs=1e-10)
    assert result.energy_variance < 1e-18
    assert result.sweeps == len(result.energy_history)
    assert "run_dmrg" not in fq.__all__
    metadata = result.to_dict()
    assert "state" not in metadata
    assert metadata["distribution_semantics"] == "single_device_fast_path"
    assert not metadata["scalability_claim_allowed"]
    json.dumps(metadata, allow_nan=False)


@pytest.mark.parametrize(
    "h",
    [
        transverse_field_ising(6, field=0.7),
        heisenberg_chain_hamiltonian(6),
        heisenberg_chain_hamiltonian(8, anisotropy=0.7, field=0.1),
        Hamiltonian(
            [
                pauli_term(0.3, "I", 0),
                pauli_term(-0.6, "YX", (0, 1)),
                pauli_term(0.4, "YZ", (1, 2)),
                pauli_term(0.2, "Y", 2),
            ]
        ),
    ],
)
def test_dense_reference_and_no_dense_solver(
    h: Hamiltonian, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = h.ground_energy().item()

    def reject(*args: object, **kwargs: object) -> None:
        pytest.fail("DMRG must not materialize a global state or Hamiltonian")

    monkeypatch.setattr(MPSState, "to_statevector", reject)
    monkeypatch.setattr(Hamiltonian, "matrix", reject)
    result = fq.experimental.simulation.run_dmrg(h, n_qubits=h.n_qubits, max_bond=16)
    assert result.converged
    assert result.energy == pytest.approx(reference, abs=1e-9)
    assert result.energy_variance < 1e-15
    assert result.state.mixed_canonical_residual() < 1e-10
    assert result.state.orthogonality_center == 0
    assert result.residual_history[-1] <= result.local_tolerance


def test_truncation_and_variance_measure_returned_state() -> None:
    h = transverse_field_ising(6, field=0.7)
    result = fq.experimental.simulation.run_dmrg(h, n_qubits=6, max_bond=2)
    assert result.maximum_bond_dimension == 2
    assert sum(result.discarded_weights) > 0
    psi = result.state.to_statevector().flatten()
    torch.testing.assert_close(psi.norm(), psi.real.new_tensor(1.0))
    applied = h.matrix() @ psi
    assert result.energy == pytest.approx(
        torch.vdot(psi, applied).real.item(), abs=1e-12
    )
    assert result.energy_variance == pytest.approx(
        (applied - result.energy * psi).norm().square().item(), abs=1e-12
    )
    assert result.energy_variance > 1e-4
    assert result.energy > h.ground_energy().item()


def test_warm_start_preserves_input_and_global_rng() -> None:
    h = heisenberg_chain_hamiltonian(4)
    state = MPSState.zero(4, device="cpu", dtype=torch.complex128)
    original = state.to_statevector().clone()
    rng = torch.random.get_rng_state()
    result = fq.experimental.simulation.run_dmrg(
        h, n_qubits=4, initial_state=state, seed=123
    )
    assert result.energy == pytest.approx(h.ground_energy().item(), abs=1e-9)
    torch.testing.assert_close(state.to_statevector(), original)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert result.state is not state


def test_low_iteration_budget_does_not_claim_convergence() -> None:
    result = fq.experimental.simulation.run_dmrg(
        transverse_field_ising(4),
        n_qubits=4,
        max_iterations=1,
        max_sweeps=2,
        tolerance=100.0,
    )
    assert not result.converged
    assert result.sweeps == 2
    assert result.residual_history[-1] > result.local_tolerance


def test_single_precision_and_zero_cutoff() -> None:
    h = transverse_field_ising(4)
    r = fq.experimental.simulation.run_dmrg(
        h,
        n_qubits=4,
        dtype=torch.complex64,
        cutoff=0.0,
        tolerance=1e-5,
        local_tolerance=1e-5,
    )
    assert r.energy == pytest.approx(h.ground_energy().item(), abs=1e-5)
    assert r.precision == "complex64"
    assert r.converged


@pytest.mark.parametrize(
    "h",
    [
        Hamiltonian([pauli_term(1.0, "XX", (0, 3))]),
        Hamiltonian([pauli_term(1.0, "XYZ", (0, 1, 2))]),
        Hamiltonian([pauli_term(1j, "Z", 1)]),
        Hamiltonian([pauli_term(float("nan"), "Z", 0)]),
        Hamiltonian([pauli_term(torch.tensor(1.0, requires_grad=True), "Z", 0)]),
    ],
)
def test_reject_invalid_hamiltonian(h: Hamiltonian) -> None:
    with pytest.raises(ValueError):
        fq.experimental.simulation.run_dmrg(h, n_qubits=4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_sweeps": 0},
        {"max_iterations": -1},
        {"max_bond": True},
        {"cutoff": 1.0},
        {"tolerance": float("nan")},
        {"local_tolerance": 0.0},
        {"initial_state": "unknown"},
        {"dtype": torch.float32},
        {"device": "meta"},
        {"svd_driver": "gram_eigh"},
        {"svd_driver": "gram_eigh_fp64", "device": "cpu"},
    ],
)
def test_reject_invalid_options(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        fq.experimental.simulation.run_dmrg(
            transverse_field_ising(3), n_qubits=3, **kwargs
        )


def test_cli_reference_is_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.runners.tn import benchmark_dmrg

    output = tmp_path / "dmrg.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_dmrg", "--sites", "4", "--exact", "--output", str(output)],
    )
    benchmark_dmrg.main()
    data = json.loads(output.read_text())
    assert data["absolute_error"] < 1e-9
    assert data["converged"] and data["actual_device"] == "cpu"
    assert data["svd_driver"] == "gesvd"
    assert data["split_counts"] == {"gesvd": 6 * data["sweeps"]}
    assert data["schema"] == "flagquantum.dmrg_benchmark.v1"


def test_seeded_restart_and_nonzero_constant() -> None:
    h = transverse_field_ising(4, field=0.7)
    shifted = Hamiltonian([*h.terms, pauli_term(123.0, "I", 0)])
    result = fq.experimental.simulation.run_dmrg(shifted, n_qubits=4, max_sweeps=1)
    assert not result.converged
    restarted = fq.experimental.simulation.run_dmrg(
        shifted, n_qubits=4, initial_state=result.state
    )
    assert restarted.converged
    assert restarted.energy == pytest.approx(123.0 + h.ground_energy().item(), abs=1e-9)
    assert restarted.energy_variance < 1e-15


@pytest.mark.gpu
def test_cuda_matches_exact_energy() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    h = heisenberg_chain_hamiltonian(6)
    result = fq.experimental.simulation.run_dmrg(
        h, n_qubits=6, max_bond=8, device="cuda"
    )
    assert result.converged and result.state.device.type == "cuda"
    assert result.energy == pytest.approx(h.ground_energy().item(), abs=1e-9)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_normalized_readout_and_stopping_ignore_center_scale(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.simulation.mps import dmrg

    def rescale(
        state: MPSState, *args: object, **kwargs: object
    ) -> tuple[float, float, int]:
        state.tensors[0] = state.tensors[0] * 3
        return 0.0, 0.0, 1

    monkeypatch.setattr(dmrg, "_sweep", rescale)
    h = Hamiltonian(
        [
            pauli_term(0.125, "I", 0),
            pauli_term(0.700000002, "Z", 2),
            pauli_term(0.300000004, "YX", (0, 1)),
        ]
    )
    initial = MPSState.zero(3, device="cpu", dtype=dtype)
    result = dmrg.run_dmrg(
        h, n_qubits=3, initial_state=initial, dtype=dtype, tolerance=1e-12
    )
    assert result.converged and result.sweeps == 2
    assert result.energy_history == pytest.approx([0.825000002] * 2, abs=1e-13)
    assert result.energy_variance == pytest.approx(0.300000004**2, abs=1e-13)
    assert all(site.dtype == dtype for site in result.state.tensors)


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_invalid_measurement_norm_fails_closed(value: float) -> None:
    from flagquantum.simulation.mps.mpo import local_energy_and_norm, local_mpo

    state = MPSState.zero(3, device="cpu", dtype=torch.complex64)
    cores, _ = local_mpo([], 3, torch.empty((), dtype=torch.complex128))
    state.tensors[-1] = state.tensors[-1] * value
    with pytest.raises(RuntimeError, match="state norm"):
        local_energy_and_norm(state.tensors, cores)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="requires CUDA"
                ),
            ],
        ),
    ],
)
def test_single_precision_measurements_match_normalized_dense_state(
    device: str,
) -> None:
    h = heisenberg_chain_hamiltonian(6, anisotropy=0.72914329, field=0.18431574)
    result = fq.experimental.simulation.run_dmrg(
        h,
        n_qubits=6,
        device=device,
        dtype=torch.complex64,
        max_bond=2,
        max_sweeps=2,
        local_tolerance=1e-5,
    )
    # Promote before the first contraction to avoid rounding the reference.
    psi = torch.ones((1, 1), dtype=torch.complex128)
    for site in result.state.tensors:
        assert site.dtype == torch.complex64
        psi = (
            psi @ site[0].to(device="cpu", dtype=torch.complex128).flatten(1)
        ).reshape(-1, site.shape[-1])
    psi = psi.flatten() / psi.norm()
    applied = h.matrix() @ psi
    energy = torch.vdot(psi, applied).real.item()
    variance = (applied - energy * psi).norm().square().item()
    assert result.energy == pytest.approx(energy, abs=1e-12)
    assert result.energy_variance == pytest.approx(variance, abs=1e-12)
    assert sum(result.discarded_weights) > 0


def test_single_precision_ising_residuals() -> None:
    n = 16
    result = fq.experimental.simulation.run_dmrg(
        transverse_field_ising(n, field=0.7),
        n_qubits=n,
        max_bond=64,
        max_sweeps=4,
        dtype=torch.complex64,
        cutoff=1e-6,
        tolerance=1e-5,
        local_tolerance=1e-5,
    )
    # Open-chain free-fermion ground energy.
    chain = 0.7 * torch.eye(n, dtype=torch.float64) + torch.diag(torch.ones(n - 1), 1)
    assert result.energy == pytest.approx(
        -torch.linalg.svdvals(chain).sum().item(), abs=2e-6
    )
    assert result.converged and result.residual_history[-1] <= 1e-5
    assert all(site.dtype == torch.complex64 for site in result.state.tensors)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("cutoff", [0.0, 1e-6])
def test_cuda_gram_truncation_readout(cutoff: float) -> None:
    h = heisenberg_chain_hamiltonian(6)
    result = fq.experimental.simulation.run_dmrg(
        h,
        n_qubits=6,
        max_bond=2,
        max_sweeps=2,
        cutoff=cutoff,
        device="cuda",
        dtype=torch.complex64,
        svd_driver="gram_eigh_fp64",
        local_tolerance=1e-5,
    )
    assert result.svd_driver == "gram_eigh_fp64"
    assert result.split_counts["gram_eigh_fp64"] > 0
    assert sum(result.split_counts.values()) == 10 * result.sweeps
    assert ("qr" in result.split_counts) == (cutoff == 0)
    assert sum(result.discarded_weights) > 0
    psi = (
        result.state.to_statevector().flatten().to(device="cpu", dtype=torch.complex128)
    )
    psi = psi / psi.norm()
    applied = h.matrix() @ psi
    energy = torch.vdot(psi, applied).real.item()
    assert result.energy == pytest.approx(energy, abs=1e-6)
    assert result.energy_variance == pytest.approx(
        (applied - energy * psi).norm().square().item(), abs=2e-6
    )


@pytest.mark.parametrize("size", [1, 0, -1, True, 2.5])
def test_reject_invalid_krylov_dim(size: object) -> None:
    with pytest.raises(ValueError, match="krylov_dim"):
        fq.experimental.simulation.run_dmrg(
            heisenberg_chain_hamiltonian(4), n_qubits=4, krylov_dim=size
        )


def test_warm_bond_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.runners.tn import benchmark_dmrg

    output = tmp_path / "restart.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_dmrg",
            "--sites",
            "6",
            "--bond",
            "4",
            "--initial-bond",
            "4",
            "--krylov-dim",
            "8",
            "--cutoff",
            "0",
            "--exact",
            "--output",
            str(output),
        ],
    )
    benchmark_dmrg.main()
    data = json.loads(output.read_text())
    assert data["krylov_dim"] == 8
    assert data["initial_state"] == "mps" and data["initial_bond"] == 4
    assert data["maximum_bond_dimension"] == 4
    assert data["split_counts"]["qr"] and data["split_counts"]["gesvd"]
    assert data["absolute_error"] < 1e-3


@pytest.mark.parametrize("solver", ["thick_restart", "davidson"])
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
@pytest.mark.parametrize("dtype", [torch.complex128, torch.complex64])
def test_adaptive_solver_accuracy(device: str, solver: str, dtype: torch.dtype) -> None:
    single = dtype == torch.complex64
    h = transverse_field_ising(8, field=0.7)
    r = fq.experimental.simulation.run_dmrg(
        h,
        n_qubits=8,
        max_bond=32,
        solver=solver,
        adaptive=True,
        device=device,
        dtype=dtype,
        svd_driver="auto",
        krylov_dim=8,
        local_tolerance=1e-5 if single else 1e-9,
        cutoff=1e-6 if single else 1e-12,
    )
    assert r.converged and r.energy == pytest.approx(h.ground_energy().item(), abs=1e-8)
    assert r.solver == solver and r.adaptive and r.svd_driver == "auto"
    assert r.bond_limits[0] == 8 and r.bond_limits[-2:] == (32, 32)
    assert r.cutoffs[-2:] == (r.cutoff,) * 2
    assert r.local_tolerances[-2:] == (r.local_tolerance,) * 2
    assert r.residual_history[-1] <= r.local_tolerance
    assert len(r.iteration_history) == r.sweeps
    assert all(14 <= n <= 14 * r.max_iterations for n in r.iteration_history)
    assert r.state.config.max_bond == 32
    assert r.energy_variance < (1e-7 if single else 1e-14)


@pytest.mark.parametrize("solver", ["thick_restart", "davidson"])
def test_adaptive_tfim_free_fermion_reference(solver: str) -> None:
    n = 12
    r = fq.experimental.simulation.run_dmrg(
        transverse_field_ising(n, field=0.7),
        n_qubits=n,
        max_bond=64,
        adaptive=True,
        solver=solver,
        local_tolerance=1e-9,
    )
    matrix = 0.7 * torch.eye(n, dtype=torch.float64) + torch.diag(
        torch.ones(n - 1, dtype=torch.float64), 1
    )
    assert r.converged
    assert r.energy == pytest.approx(
        -float(torch.linalg.svdvals(matrix).sum()), abs=1e-9
    )


def test_auto_driver_is_conservative() -> None:
    from flagquantum.simulation.mps.dmrg import _split_driver

    for name in ["cpu", "NVIDIA H800", "other"]:
        assert _split_driver(name, torch.complex64, 8192, 8192) == "gesvd"
    for rows, cols in [(2048, 2048), (4096, 8192), (9000, 9000)]:
        assert _split_driver("NVIDIA A800", torch.complex64, rows, cols) == "gesvd"
    assert _split_driver("NVIDIA A800", torch.complex128, 8192, 8192) == "gesvd"
    assert (
        _split_driver("NVIDIA A800-SXM4-80GB", torch.complex64, 4096, 4096)
        == "gram_eigh_fp64"
    )


def test_solver_validation_and_short_schedule() -> None:
    h = transverse_field_ising(4, field=0.7)
    with pytest.raises(ValueError, match="solver"):
        fq.experimental.simulation.run_dmrg(h, n_qubits=4, solver="unknown")
    r = fq.experimental.simulation.run_dmrg(h, n_qubits=4, adaptive=True, max_sweeps=2)
    assert r.bond_limits == (r.max_bond,) * 2
    assert r.local_tolerances == (r.local_tolerance,) * 2


def test_solver_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.runners.tn import benchmark_dmrg

    output = tmp_path / "adaptive.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_dmrg",
            "--adaptive",
            "--solver",
            "davidson",
            "--sites",
            "6",
            "--local-tolerance",
            "1e-9",
            "--svd-driver",
            "auto",
            "--exact",
            "--output",
            str(output),
        ],
    )
    benchmark_dmrg.main()
    row = json.loads(output.read_text())
    assert row["solver"] == "davidson" and row["adaptive"]
    assert row["local_tolerance"] == 1e-9
    assert row["converged"] and row["absolute_error"] < 1e-9


def test_adaptive_truncation_grows_cap_before_stopping() -> None:
    from benchmarks.runners.tn.benchmark_dmrg import _initial_state

    initial = _initial_state(10, 8, "cpu", torch.complex128, 143)
    r = fq.experimental.simulation.run_dmrg(
        heisenberg_chain_hamiltonian(10),
        n_qubits=10,
        solver="thick_restart",
        adaptive=True,
        max_bond=32,
        initial_state=initial,
        tolerance=1.0,
    )
    assert r.discarded_weights[0] > 0 and r.discarded_weights[1] > 0
    assert r.bond_limits[:4] == (8, 16, 32, 32)
    assert r.cutoffs[:4] == (1e-7, 1e-7, r.cutoff, r.cutoff)
    assert r.converged and r.sweeps >= 4
    assert initial.max_bond == 8
