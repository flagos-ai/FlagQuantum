"""Rank-one planning proof admits closed basis permutations without guessing."""

from dataclasses import replace

import pytest

from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.runtime.planner.estimates import exact_basis_mps_bond

pytestmark = pytest.mark.unit


def test_basis_permutations_and_signs_have_rank_one() -> None:
    source = CircuitIR(
        n_wires=64,
        instructions=(
            Instruction("x", (0,)),
            Instruction("z", (0,)),
            Instruction("ccx", (0, 63, 2)),
        ),
    )
    assert exact_basis_mps_bond(source) == 1
    assert exact_basis_mps_bond(replace(source, instructions=())) == 1


@pytest.mark.parametrize(
    "gate",
    [
        Instruction("h", (0,)),
        Instruction("cx", (0, 63)),
        Instruction("swap", (0, 63)),
        Instruction("rx", (0,), params={"theta": 0.0}),
        Instruction("x", (0,), params={"theta": 0.0}),
        Instruction("x", (0,), metadata={"condition": 1}),
    ],
)
def test_unproven_gate_cannot_certify_rank_one(gate: Instruction) -> None:
    assert exact_basis_mps_bond(CircuitIR(n_wires=64, instructions=(gate,))) is None


def test_cx_requires_local_cpu_basis_execution() -> None:
    gate = Instruction("cx", (0, 1))
    source = CircuitIR(40, (gate,))
    assert exact_basis_mps_bond(source, cpu_basis_controls=True) == 1
    assert exact_basis_mps_bond(CircuitIR(32, (gate,)), cpu_basis_controls=True) == 1
    assert exact_basis_mps_bond(CircuitIR(32, (gate,))) is None
    for circuit in (
        CircuitIR(40, (Instruction("h", (0,)), gate)),
        CircuitIR(40, (Instruction("cx", (0, 1), metadata={"condition": 1}),)),
        CircuitIR(40, (Instruction("swap", (0, 1)),)),
    ):
        assert exact_basis_mps_bond(circuit, cpu_basis_controls=True) is None
