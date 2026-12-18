"""Verify the S resource, ideal 15-to-1 enumeration and noisy factory handoff."""

from __future__ import annotations

from itertools import product

import pytest

pytest.importorskip("numpy")

import torch

from examples.qec import surgery_distillation as distill
from examples.qec import surgery_injection as inject
from examples.qec import surgery_phase as phase
from flagquantum.compiler.resource_analysis.resource_model import GateCost
from flagquantum.qec.resources.fifteen_to_one import FifteenToOneFactory

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit


def test_old_phase_fault_rejected_before_data_coupling() -> None:
    sim = phase._reference(11)
    assert not phase._apply(
        sim, phase._preparation(phase_fault=True), phase._transfer()
    )
    for word in ("X30*X0*X3*X6", "Z30*Z0*Z1*Z2"):
        assert sim.peek_observable_expectation(stim.PauliString(word)) == 1
    # Discard only the auxiliary block. The same untouched data can be reused.
    assert phase._apply(sim, phase._preparation(), phase._transfer())
    assert phase._recovery(sim) == "clean"
    with pytest.raises(ValueError, match="rejected"):
        inject._instrument(inject._magic(), phase_fault=True)


def test_verified_phase_all_single_faults() -> None:
    faults = list(phase._sweep())
    assert len({(stage, name) for stage, name, _ in faults}) == len(faults) == 1761
    assert sum(result == "rejected" for _, _, result in faults) == 1374
    assert sum(result == "clean" for _, _, result in faults) == 234
    assert not any(result == "failed" for _, _, result in faults)
    assert all(
        stage == "preparation" for stage, _, result in faults if result == "rejected"
    )


def test_incoming_single_error_does_not_spread() -> None:
    preparation, transfer = phase._preparation(), phase._transfer()
    for wire, axis in product(range(9), "XYZ"):
        sim = phase._reference(wire)
        sim.do_pauli_string(stim.PauliString(f"{axis}{wire}"))
        assert phase._apply(sim, preparation, transfer)
        assert phase._recovery(sim) != "failed"


def test_ideal_weight_distribution() -> None:
    counts = distill._accepted_counts()
    assert counts[:4] == (1, 0, 0, 35)
    assert counts == counts[::-1]
    assert sum(counts) == 2048
    for p in (0, 0.001, 0.01, 0.1, 0.5, 1):
        acceptance, error = distill._ideal_factory(p)
        t = 1 - 2 * p
        assert acceptance == pytest.approx((1 + 15 * t**8) / 16, abs=1e-14)
        assert error == pytest.approx(
            (1 - (t**15 + 15 * t**7) / (1 + 15 * t**8)) / 2, abs=1e-14
        )


@pytest.mark.parametrize(
    "distances,p", [((7, 3, 3), 1e-4), ((9, 3, 3), 1e-3), ((17, 7, 7), 1e-3)]
)
def test_native_output_through_injection(
    distances: tuple[int, int, int], p: float
) -> None:
    factory = FifteenToOneFactory(*distances)
    estimate = factory.estimate(GateCost(t=1), physical_error=p, error_rate_scaler=0.1)
    acceptance, rho = distill._factory_state(factory, p, 0.1)
    assert 1 - acceptance == pytest.approx(estimate.rejection_probability, abs=1e-13)
    assert torch.linalg.eigvalsh(rho).min() >= 0
    choi = distill._injected_choi(rho)
    assert distill._infidelity(choi) == pytest.approx(
        estimate.conditional_output_error, abs=1e-13
    )
    marginal = choi.reshape(2, 2, 2, 2).diagonal(dim1=0, dim2=2).sum(-1)
    torch.testing.assert_close(
        marginal, torch.eye(2, dtype=torch.complex128) / 2, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("x,z", list(product((False, True), repeat=2)))
def test_mixed_magic_channel_all_frames(x: bool, z: bool) -> None:
    magic = inject._magic()
    damaged = magic * torch.tensor([1, -1])
    rho = 0.97 * torch.outer(magic, magic.conj()) + 0.03 * torch.outer(
        damaged, damaged.conj()
    )
    choi = distill._injected_choi(rho, inject._Pauli(x, z))
    expected = torch.zeros_like(choi)
    expected[::3, ::3] = rho
    torch.testing.assert_close(choi, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "state", [[[1, 0], [0, 1]], [[1, 1], [0, 0]], [[2, 0], [0, -1]]]
)
def test_bad_resource_density_rejected(state: list[list[int]]) -> None:
    with pytest.raises(ValueError):
        distill._injected_choi(torch.tensor(state))


def test_y_verification_uses_absolute_signs() -> None:
    # A fixed Z gate changes the reference of a relative detector sampler.
    for fault in (False, True):
        circuit = phase._preparation(phase_fault=fault)
        samples = circuit.compile_sampler(seed=1).sample(shots=128)
        checks = samples[:, list(phase._verification_bits(circuit))]
        assert not checks[:, :-1].any()
        assert (checks[:, -1] == fault).all()
