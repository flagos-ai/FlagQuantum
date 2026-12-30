"""Charge-resolved DMRG checks against independent sector projections."""

from __future__ import annotations

import json
import math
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
from flagquantum.simulation.mps import u1, u1_mpo
from flagquantum.simulation.mps.dmrg import run_dmrg
from flagquantum.simulation.mps.state import MPSState
from flagquantum.simulation.mps.u1_batch import Batch

pytestmark = pytest.mark.integration


def _chiral(n: int) -> Hamiltonian:
    return Hamiltonian(
        [pauli_term(0.35, "I", 0), pauli_term(0.7, "Z", n - 1)]
        + [
            pauli_term(v, p, (i, i + 1))
            for i in range(n - 1)
            for v, p in [
                (0.25, "XX"),
                (0.75, "XX"),
                (1.0, "YY"),
                (0.5, "XY"),
                (-0.5, "YX"),
                (0.9, "ZZ"),
            ]
        ]
    )


@pytest.mark.parametrize("particles", [0, 1, 3, 4, 6])
@pytest.mark.parametrize("solver", ["lanczos", "thick_restart", "davidson"])
def test_sector_against_dense(particles: int, solver: str) -> None:
    h = _chiral(6)
    matrix = h.matrix()
    mask = torch.tensor([i.bit_count() == particles for i in range(64)])
    exact = torch.linalg.eigvalsh(matrix[mask][:, mask])[0]
    r = fq.experimental.simulation.run_dmrg(
        h, n_qubits=6, n_particles=particles, solver=solver, max_bond=16, adaptive=True
    )
    assert r.converged
    assert r.energy == pytest.approx(float(exact), abs=1e-9)
    assert r.state.n_particles == particles
    assert r.state.bonds[0] == {0: 1} and r.state.bonds[-1] == {particles: 1}
    dense = r.state.to_mps()
    assert dense.mixed_canonical_residual() < 1e-10
    v = dense.to_statevector()[0]
    assert torch.count_nonzero(v[~mask]) == 0
    assert float(v.norm()) == pytest.approx(1.0, abs=1e-12)
    assert float((matrix @ v - r.energy * v).norm()) < 1e-8
    assert r.energy_variance < 1e-15
    assert r.split_counts == {"u1_svd": 10 * r.sweeps}
    data = json.loads(json.dumps(r.to_dict(), allow_nan=False))
    assert (
        data["n_particles"] == particles
        and data["stored_elements"] < data["dense_elements"]
    )
    assert data["dense_elements"] == sum(x.numel() for x in dense.tensors)
    assert data["peak_window_elements"] < data["peak_dense_window_elements"]
    assert not data["scalability_claim_allowed"] and "state" not in data


@pytest.mark.parametrize("cap", [1, 2, 5])
def test_truncated_state_and_residual(cap: int) -> None:
    h = _chiral(8)
    r = run_dmrg(h, n_qubits=8, n_particles=4, max_bond=cap)
    state = r.state
    assert isinstance(state, u1.U1State)
    assert max(map(lambda b: sum(b.values()), state.bonds)) <= cap
    assert sum(r.discarded_weights) > 0
    v = state.to_mps().to_statevector()[0]
    y = h.matrix() @ v
    assert r.energy == pytest.approx(float(torch.vdot(v, y).real), abs=1e-10)
    assert r.energy_variance == pytest.approx(
        float((y - r.energy * v).norm().square()), abs=1e-10
    )
    assert r.energy_variance > 1e-4


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    ("cap", "cutoff", "rank"), [(2, 0.0, 2), (4, 0.35, 2), (1, 0.95, 1), (4, 0.0, 4)]
)
def test_global_singular_value_budget(
    reverse: bool, cap: int, cutoff: float, rank: int
) -> None:
    # Three middle charges with singular values 0.4, (0.8,0.3), 0.2.
    w = u1.Window({0: 1, 1: 1}, {1: 1, 2: 1})
    x = torch.zeros(w.size, dtype=torch.complex128)
    for key, value in [
        ((0, 0, 1), 0.4),
        ((1, 0, 0), 0.8),
        ((0, 1, 1), 0.3),
        ((1, 1, 0), 0.2),
    ]:
        w.view(x, key).fill_(value)
    first, second, bond, loss = w.split(x, cap, cutoff, reverse)
    assert sum(bond.values()) == rank and 1 in bond
    if rank == 2:
        assert bond == {0: 1, 1: 1}
    expected = sum(v * v for v in (0.8, 0.4, 0.3, 0.2)[rank:])
    assert loss == pytest.approx(expected, abs=1e-14)
    assert float(w.join(first, second).norm()) == pytest.approx(1.0, abs=1e-14)


def test_random_packed_action_and_diagonal() -> None:
    h = _chiral(8)
    state = run_dmrg(h, n_qubits=8, n_particles=3).state
    assert isinstance(state, u1.U1State)
    cores, _ = u1_mpo.compile_mpo([(float(t.coefficient), t.ops) for t in h.terms], 8)
    env = u1_mpo.Environments(state, cores)
    for i in (0, 2, 3, 6):
        window = u1.Window(state.bonds[i], state.bonds[i + 2])
        action = u1_mpo.Action(window, env, i)
        batch = Batch.bind(window, action.paths)
        assert batch is not None
        x = torch.randn(
            window.size,
            generator=torch.Generator().manual_seed(3),
            dtype=torch.complex128,
        )
        torch.testing.assert_close(batch(x), action(x))
        local = torch.stack(
            [action(row) for row in torch.eye(window.size, dtype=x.dtype)], dim=1
        )
        torch.testing.assert_close(local, local.mH)
        torch.testing.assert_close(action.diagonal(x), local.diagonal().real)


def test_resume_is_private_and_sector_checked() -> None:
    h = heisenberg_chain_hamiltonian(8)
    state = run_dmrg(h, n_qubits=8, n_particles=4, max_sweeps=1).state
    assert isinstance(state, u1.U1State)
    saved = state.to_mps().to_statevector().clone()
    resumed = run_dmrg(h, n_qubits=8, n_particles=4, initial_state=state)
    assert resumed.converged and resumed.initial_state == "mps"
    torch.testing.assert_close(state.to_mps().to_statevector(), saved, rtol=0, atol=0)
    with pytest.raises(ValueError, match="boundaries"):
        run_dmrg(h, n_qubits=8, n_particles=3, initial_state=state)
    with pytest.raises(ValueError, match="n_particles"):
        run_dmrg(h, n_qubits=8, initial_state=state)
    with pytest.raises(ValueError, match="matching"):
        run_dmrg(h, n_qubits=8, n_particles=4, initial_state=state.to_mps())
    next(iter(state.blocks[0].values())).fill_(10)
    with pytest.raises(ValueError, match="right-canonical"):
        run_dmrg(h, n_qubits=8, n_particles=4, initial_state=state)


@pytest.mark.parametrize("particles", [-1, 5, True, 1.5])
def test_invalid_sector(particles: object) -> None:
    with pytest.raises(ValueError, match="n_particles"):
        fq.experimental.simulation.run_dmrg(
            heisenberg_chain_hamiltonian(4), n_qubits=4, n_particles=particles
        )


@pytest.mark.parametrize(
    "h",
    [
        transverse_field_ising(4),
        Hamiltonian([pauli_term(1, "XX", (0, 1))]),
        Hamiltonian([pauli_term(1, "XZ", (0, 1))]),
        Hamiltonian([pauli_term(1, "YX", (0, 1)), pauli_term(1, "XY", (0, 1))]),
        Hamiltonian([pauli_term(1, "ZZ", (0, 2))]),
    ],
)
def test_reject_nonconserving_or_nonlocal(h: Hamiltonian) -> None:
    with pytest.raises(ValueError, match="conserve|adjacent"):
        run_dmrg(h, n_qubits=4, n_particles=2)


def test_identity_and_cancellation() -> None:
    h = Hamiltonian(
        [pauli_term(1e8, "I", 0), pauli_term(-1, "Y", 1), pauli_term(1, "Y", 1)]
    )
    r = run_dmrg(h, n_qubits=4, n_particles=2, cutoff=0.0)
    assert r.converged and r.energy == 1e8 and r.energy_variance == 0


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
def test_no_expansion_in_solver(
    device: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject(*args: object, **kwargs: object) -> None:
        pytest.fail("The block solve must not expand the state or Hamiltonian.")

    monkeypatch.setattr(u1.U1State, "to_mps", reject)
    monkeypatch.setattr(MPSState, "to_statevector", reject)
    monkeypatch.setattr(Hamiltonian, "matrix", reject)
    n = 10
    k = 4
    h = Hamiltonian(
        [
            pauli_term(1.0, name, (i, i + 1))
            for i in range(n - 1)
            for name in ("XX", "YY")
        ]
    )
    exact = -4 * sum(math.cos(math.pi * j / (n + 1)) for j in range(1, k + 1))
    single = dtype == torch.complex64
    r = run_dmrg(
        h,
        n_qubits=n,
        n_particles=k,
        device=device,
        dtype=dtype,
        solver="thick_restart",
        local_tolerance=1e-5 if single else 1e-9,
        cutoff=1e-6 if single else 1e-12,
    )
    assert r.converged and r.energy == pytest.approx(exact, abs=1e-8)
    assert r.actual_device.startswith(device)


def test_sector_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.runners.tn import benchmark_dmrg

    out = tmp_path / "sector.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_dmrg",
            "--model",
            "heisenberg",
            "--sites",
            "6",
            "--particles",
            "1",
            "--exact",
            "--output",
            str(out),
        ],
    )
    benchmark_dmrg.main()
    row = json.loads(out.read_text())
    assert row["reference_dimension"] == 6 and row["n_particles"] == 1
    assert row["absolute_error"] < 1e-9
    assert row["energy"] > heisenberg_chain_hamiltonian(6).ground_energy().item()
