"""Check exact carried-matrix rank bounds without relying on a gate label."""

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.controlled import prebuilt_controlled_rank

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("wires", [(0, 1), (1, 0)])
def test_block_structure_is_exact(wires):
    gate = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
    op = Instruction("prebuilt", wires, matrix=gate)
    assert prebuilt_controlled_rank([op])
    gate[0, 2] = 1e-30j
    assert not prebuilt_controlled_rank([op])
    gate[0, 2] = 0
    gate[3, 1] = 1e-30
    assert not prebuilt_controlled_rank([op])
    gate[3, 1] = 0
    gate[0, 0] = float("nan")
    assert not prebuilt_controlled_rank([op])


def test_reject_unproved_operations():
    x = torch.eye(4, dtype=torch.complex128)
    good = Instruction("prebuilt", (0, 1), matrix=x)
    assert not prebuilt_controlled_rank([])
    for invalid in (
        Instruction("prebuilt", (0, 2), matrix=x),
        Instruction("prebuilt", (0, 1), matrix=x.cfloat()),
        Instruction("prebuilt", (0, 1), matrix=x.clone().requires_grad_()),
        Instruction("prebuilt", (0, 1), matrix=x[None]),
        Instruction("prebuilt", (0, 1), matrix=x[[0, 2, 1, 3]]),
        Instruction("swap", (0, 1)),
    ):
        assert not prebuilt_controlled_rank([good, invalid])


@torch.no_grad()
def test_opt_in_rank_preserves_state(monkeypatch):
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    monkeypatch.setenv("FQ_MPS_STRUCTURAL_RANK", "0")
    gate = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
    circ = fq.Circuit(6, dtype=torch.complex128)
    for i in range(6):
        circ.ry(i, 0.5 + i / 7)
    for i in [0, 2, 4, 1, 3, 2]:
        circ.any(i, i + 1, matrix=gate, name="prebuilt")
    monkeypatch.setenv("FQ_MPS_PREBUILT_RANK", "0")
    base = run_mps(circ, max_bond=32)
    monkeypatch.setenv("FQ_MPS_PREBUILT_RANK", "1")
    reduced = run_mps(circ, max_bond=32)
    assert not base.structural_rank_count and reduced.structural_rank_count > 0
    torch.testing.assert_close(
        reduced.to_statevector(), base.to_statevector(), atol=1e-12, rtol=0
    )
    assert not run_mps(circ, max_bond=16).structural_rank_count
    assert not run_mps(circ, max_bond=32, cutoff=1e-9).structural_rank_count
