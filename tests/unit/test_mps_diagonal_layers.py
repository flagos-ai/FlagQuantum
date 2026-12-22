"""Verify expansion through nonuniform site histories and both open boundaries."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import local, run_mps
from flagquantum.simulation.mps.diagonal_layers import try_diagonal_layers
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def chain(n, depth, device="cpu"):
    gen = torch.Generator().manual_seed(2026 + n + depth)
    c = fq.Circuit(n, dtype=torch.complex64, device=device)
    pairs = []
    for layer in range(depth + 1):
        if layer:
            for q in range(n - 1):
                phase = torch.randn(4, generator=gen)
                pair = torch.diag(torch.exp(1j * phase)).to(device)
                c.any(q, q + 1, name="prebuilt", matrix=pair)
                pairs.append(pair)
        for q in range(n):
            angle, phase = torch.randn(2, generator=gen)
            a, b = angle.cos(), angle.sin() * torch.exp(1j * phase)
            u = torch.stack([a, b, -b.conj(), a]).reshape(2, 2).to(device)
            c.any(q, name="prebuilt", matrix=u)
    return c, pairs


@pytest.mark.parametrize("depth", [2, 3, 4])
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
@torch.no_grad()
def test_alternating_layers(monkeypatch, depth, device):
    monkeypatch.setattr(local, "_auto_enabled", lambda _: True)
    for key in (
        "FQ_MPS_CONTROLLED_EXPANSION",
        "FQ_MPS_SPATIAL_ONE_SITE",
        "FQ_TRITON_MPS_CONTROLLED",
        "FQ_MPS_SPATIAL_BUCKET",
        "FQ_TRITON_MPS_QR",
    ):
        monkeypatch.setenv(key, "1")
    c, pairs = chain(10, depth, device)
    for change in (False, True):
        if change:
            pairs[-1].mul_(1j)
        monkeypatch.setenv("FQ_MPS_DIAGONAL_LAYERS", "0")
        expected = run_mps(c, max_bond=2**depth, device=device)
        monkeypatch.setenv("FQ_MPS_DIAGONAL_LAYERS", "1")
        for qr in ("0", "1"):
            monkeypatch.setenv("FQ_MPS_DIAGONAL_QR", qr)
            actual = run_mps(c, max_bond=2**depth, device=device)
            assert actual.spatial_one_site_bucket_count == depth + 1
            assert actual.controlled_expansion_count == 9 * depth
            assert actual.orthogonality_center == 9
            assert actual.left_canonical_residual() < 2e-5
            assert actual.bond_dims == expected.bond_dims
            torch.testing.assert_close(
                actual.to_statevector(), expected.to_statevector(), atol=3e-6, rtol=3e-5
            )
    pairs[0][0, 1] = 1e-6
    assert run_mps(c, max_bond=2**depth, device=device).controlled_expansion_count == 0


@torch.no_grad()
def test_nonzero_initial_sites():
    c, _ = chain(10, 3)
    state = MPSState.zero(10, config=MPSConfig(max_bond=8))
    for q in (0, 4, 9):
        state.tensors[q] = state.tensors[q].flip(2)
    initial = state.copy()
    assert try_diagonal_layers(tuple(c.to_ir()), state)
    expected = local.run_local_mps(c.to_ir(), initial, spatial_bucket=False)
    torch.testing.assert_close(
        state.to_statevector(), expected.to_statevector(), atol=4e-6, rtol=3e-5
    )


@pytest.mark.parametrize(
    "reason",
    ["cap", "cutoff", "grad", "params", "wire", "missing", "bond", "matrix", "dtype"],
)
def test_rejection_keeps_input(reason):
    c, _ = chain(10, 2)
    gates = list(c.to_ir())
    config = MPSConfig(
        max_bond=3 if reason == "cap" else 4, cutoff=0.01 if reason == "cutoff" else 0
    )
    state = MPSState.zero(10, config=config)
    if reason == "params":
        gates[-1] = replace(gates[-1], params={"theta": 1.0})
    if reason == "wire":
        gates[10] = replace(gates[10], wires=(1, 0))
    if reason == "missing":
        gates.pop()
    if reason == "bond":
        state.tensors[0] = state.tensors[0].expand(1, 1, 2, 2)
    if reason == "matrix":
        gates[-1] = replace(gates[-1], matrix=gates[-1].matrix.requires_grad_())
    if reason == "dtype":
        gates[10] = replace(gates[10], matrix=gates[10].matrix.to(torch.complex128))
    before = [x.clone() for x in state.tensors]
    with torch.set_grad_enabled(reason == "grad"):
        assert not try_diagonal_layers(tuple(gates), state)
    assert not state.controlled_expansion_count
    for a, b in zip(before, state.tensors, strict=True):
        assert torch.equal(a, b)
