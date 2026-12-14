"""Check unnormalized injection maps against independent logical operators."""

from __future__ import annotations

from cmath import exp
from itertools import product
from math import pi, sqrt

import pytest
import torch

from examples.qec import surgery_injection as injection
from examples.qec import surgery_sequence as sequence

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit

_T = torch.diag(torch.tensor([1, exp(1j * pi / 4)], dtype=torch.complex128))
_S = torch.diag(torch.tensor([1, 1j], dtype=torch.complex128))
_ID = torch.eye(2, dtype=torch.complex128)


def _assert_phase(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Allow a single global phase while preserving the branch weight."""
    phase = actual[0, 0] / expected[0, 0]
    assert abs(phase.item()) == pytest.approx(1, abs=1e-12)
    torch.testing.assert_close(actual, phase * expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("x,z", list(product((False, True), repeat=2)))
def test_t_instrument_all_frames(x: bool, z: bool) -> None:
    frame = injection._Pauli(x, z)
    observed = set()
    for seed in range(8):
        branches = injection._instrument(injection._magic(), incoming=frame, seed=seed)
        assert [b.readout for b in branches] == [0, 1]
        assert sorted(b.corrected_bit for b in branches) == [0, 1]
        for branch in branches:
            observed.add((branch.readout, branch.corrected_bit))
            assert branch.apply_s == bool(branch.corrected_bit ^ x)
            gate = branch.logical()
            _assert_phase(gate, _T / sqrt(2))
            torch.testing.assert_close(gate.mH @ gate, _ID / 2, atol=1e-12, rtol=0)
    assert len(observed) == 4


@pytest.mark.parametrize("x,z", list(product((False, True), repeat=2)))
def test_two_injections_without_intermediate_correction(x: bool, z: bool) -> None:
    incoming = injection._Pauli(x, z)
    for first in injection._instrument(injection._magic(), incoming=incoming, seed=0):
        for second in injection._instrument(
            injection._magic(), incoming=first.outgoing, seed=42
        ):
            physical = second.operator @ first.operator
            logical = second.outgoing.matrix().mH @ physical @ incoming.matrix()
            _assert_phase(logical, _S / 2)


def test_swap_to_injection_uses_live_record() -> None:
    circuit = stim.Circuit()
    pending = sequence._swap(circuit, 0)
    for seed in range(4):
        sim = sequence._initialize("0", "+", seed)
        sim.do(circuit)
        incoming = injection._Pauli.resolve(
            pending, 0, sim.current_measurement_record()
        )
        # The transferred plus has a measurable physical X sign before correction.
        assert (
            sim.peek_observable_expectation(stim.PauliString("X0*X3*X6"))
            == (-1) ** incoming.z
        )
        physical = incoming.matrix() @ torch.ones(2, dtype=torch.complex128) / sqrt(2)
        for branch in injection._instrument(
            injection._magic(), incoming=incoming, seed=seed
        ):
            output = branch.outgoing.matrix().mH @ branch.operator @ physical
            assert abs(
                torch.vdot(injection._magic(), output).item()
            ) ** 2 == pytest.approx(0.5)


def test_magic_z_fault_survives_feedforward() -> None:
    damaged = injection._magic() * torch.tensor([1, -1])
    for branch in injection._instrument(damaged):
        _assert_phase(branch.logical(), torch.diag(damaged))
        output = branch.logical() @ torch.ones(2, dtype=torch.complex128) / sqrt(2)
        assert abs(torch.vdot(injection._magic(), output).item()) < 1e-12


def test_unequal_branches_keep_zero_weight() -> None:
    branches = injection._instrument(torch.tensor([1.0, 0.0]))
    data = torch.tensor([1.0, 0.0], dtype=torch.complex128)
    for branch in branches:
        probability = (branch.logical() @ data).norm().square().item()
        assert probability == pytest.approx(1 - branch.corrected_bit)
    total = sum(b.logical().mH @ b.logical() for b in branches)
    torch.testing.assert_close(total, _ID, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "resource", [[0.0, 0.0], [1.0, 1.0], [1.0], [float("nan"), 0.0]]
)
def test_invalid_resource(resource: list[float]) -> None:
    with pytest.raises(ValueError, match="normalized"):
        injection._instrument(torch.tensor(resource))


def test_conditional_s_single_phase_fault_escapes_code_checks() -> None:
    logical_z = torch.diag(torch.tensor([1, -1], dtype=torch.complex128))
    for branch in injection._instrument(
        injection._magic(), phase_fault=True, verified=False
    ):
        expected = logical_z @ _T if branch.apply_s else _T
        _assert_phase(branch.logical(), expected / sqrt(2))
