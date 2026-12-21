"""Validate exact support proofs on product inputs, including mutable gates."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.local import _inactive_controls, run_local_mps
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
@torch.no_grad()
def test_swap_support(monkeypatch, device, dtype, reverse, batch):
    monkeypatch.setenv("FQ_MPS_STRUCTURAL_RANK", "1")
    eye = torch.eye(4, dtype=dtype, device=device)
    swap = eye[[0, 2, 1, 3]]
    control = eye[[0, 1, 3, 2]] if not reverse else eye[[0, 3, 2, 1]]
    c = fq.Circuit(5, bsz=batch, device=device, dtype=dtype).h(0).ry(1, 0.31)
    c.any(0, 4, matrix=swap, name="prebuilt")
    c.any(*((4, 0) if reverse else (0, 4)), matrix=control, name="prebuilt")
    c.any(0, 1, matrix=swap, name="prebuilt").any(2, 3, matrix=control, name="prebuilt")
    c.rz(4, 0.47)
    result = run_mps(c, max_bond=8)
    assert result.max_bond == 1 and not result.local_swap_count
    assert result.eager_two_site_regions == 4
    expected = c.state().clone()
    torch.testing.assert_close(result.to_statevector(), expected)
    control.mul_(1j)
    changed = run_mps(c, max_bond=8)
    assert changed.local_swap_count > 0
    torch.testing.assert_close(
        changed.to_statevector(), -expected, atol=1e-5, rtol=1e-5
    )


@torch.no_grad()
def test_no_partial_elision(monkeypatch):
    monkeypatch.setenv("FQ_MPS_STRUCTURAL_RANK", "1")
    phase = torch.eye(4, dtype=torch.complex64)
    phase[3, 3] = -1
    c = fq.Circuit(4).h(0).any(0, 3, matrix=phase, name="prebuilt")
    ir = c.to_ir()
    mps = MPSState.zero(4)
    assert _inactive_controls(tuple(ir), mps) == {1}
    with torch.enable_grad():
        assert not _inactive_controls(tuple(ir), mps)
    mps.tensors[3][:, :, 1, :] = 1e-20
    assert not _inactive_controls(tuple(ir), mps)
    mps = MPSState.zero(4)
    phase[2, 0] = 1e-20j
    assert not _inactive_controls(tuple(ir), mps)
    phase[2, 0] = 0
    phase[3, 3] = float("nan")
    assert not _inactive_controls(tuple(ir), mps)
    phase[3, 3] = -1
    c.h(3).any(0, 3, matrix=phase, name="prebuilt")
    assert not _inactive_controls(tuple(c.to_ir()), mps)
    result = run_local_mps(c.to_ir(), mps)
    torch.testing.assert_close(result.to_statevector(), c.state(), atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_batch_support_and_fallback(monkeypatch):
    monkeypatch.setenv("FQ_MPS_STRUCTURAL_RANK", "1")
    gate = torch.eye(4, dtype=torch.complex64)
    gate[3, 3] = -1
    c = fq.Circuit(3, bsz=2).h(0).any(0, 2, matrix=gate, name="prebuilt")
    ir = tuple(c.to_ir())
    state = MPSState.zero(3, bsz=2)
    assert _inactive_controls(ir, state) == {1}
    state.tensors[2] = state.tensors[2].clone()
    state.tensors[2][1] = state.tensors[2][1].flip(1)
    assert not _inactive_controls(ir, state)
    assert not _inactive_controls(ir * 1025, MPSState.zero(3))
    monkeypatch.setenv("FQ_MPS_STRUCTURAL_RANK", "0")
    assert not _inactive_controls(ir, MPSState.zero(3))
