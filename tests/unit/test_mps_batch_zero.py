"""Batched zero initialization for long single-sample A800 forwards."""

import pytest
import torch

from flagquantum.simulation.mps import state

pytestmark = pytest.mark.unit


@torch.no_grad()
def test_zero_sites_are_disjoint_and_match_scalar_initialization(monkeypatch):
    monkeypatch.setattr(state, "_auto_enabled", lambda device: True)
    monkeypatch.delenv("FQ_MPS_BATCH_ZERO", raising=False)
    actual = state.MPSState.zero(257, dtype=torch.complex64)
    monkeypatch.setenv("FQ_MPS_BATCH_ZERO", "0")
    expected = state.MPSState.zero(257, dtype=torch.complex64)
    assert actual.orthogonality_center == 0 and actual._canonical_center_valid
    assert actual.tensors[1].storage_offset() == 2
    assert expected.tensors[1].storage_offset() == 0
    for a, b in zip(actual.tensors, expected.tensors, strict=True):
        assert torch.equal(a, b)
    actual.tensors[1].zero_()
    assert not actual.tensors[1].any()
    for i, site in enumerate(actual.tensors):
        if i != 1:
            assert torch.equal(site, expected.tensors[i])


@pytest.mark.parametrize(
    "n,bsz,dtype,grad,auto",
    [
        (255, 1, torch.complex64, False, True),
        (256, 2, torch.complex64, False, True),
        (256, 1, torch.complex128, False, True),
        (256, 1, torch.complex64, True, True),
        (256, 1, torch.complex64, False, False),
    ],
)
def test_zero_fallback(monkeypatch, n, bsz, dtype, grad, auto):
    monkeypatch.setattr(state, "_auto_enabled", lambda device: auto)
    monkeypatch.setenv("FQ_MPS_BATCH_ZERO", "1")
    with torch.set_grad_enabled(grad):
        result = state.MPSState.zero(n, bsz=bsz, dtype=dtype)
    assert result.tensors[1].storage_offset() == 0
    assert result.tensors[1].shape == (bsz, 1, 2, 1)
    assert result.tensors[1].dtype == dtype
