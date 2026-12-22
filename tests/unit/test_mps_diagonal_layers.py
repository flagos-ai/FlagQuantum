"""Verify expansion through nonuniform site histories and both open boundaries."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import local, run_mps
from flagquantum.simulation.mps.diagonal_layers import try_diagonal_layers
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def chain(
    n: int, depth: int, device: str = "cpu"
) -> tuple[fq.Circuit, list[torch.Tensor]]:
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


def reference(c: fq.Circuit, index: int = 0) -> torch.Tensor:
    """Apply contiguous operators directly to a complex128 statevector."""
    x = torch.zeros(1024, dtype=torch.complex128)
    x[index] = 1
    for g in c.to_ir():
        assert g.matrix is not None
        k = 2 ** len(g.wires)
        x = g.matrix.cpu().to(torch.complex128) @ x.reshape(2 ** g.wires[0], k, -1)
    return x.flatten().to(torch.complex64)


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
def test_alternating_layers(
    monkeypatch: pytest.MonkeyPatch, depth: int, device: str
) -> None:
    monkeypatch.setattr(local, "_auto_enabled", lambda _: True)
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "1")
    monkeypatch.setenv("FQ_MPS_DIAGONAL_LAYERS", "1")
    c, pairs = chain(10, depth, device)
    for change in (False, True):
        if change:
            pairs[-1].mul_(1j)
        actual = run_mps(c, max_bond=2**depth, device=device)
        assert actual.eager_two_site_regions == 9 * depth
        assert not actual.truncation_records
        assert actual.max_bond <= 2**depth
        assert actual.orthogonality_center == 9
        assert actual.left_canonical_residual() < 2e-5
        torch.testing.assert_close(
            actual.to_statevector().cpu().flatten(), reference(c), atol=3e-6, rtol=3e-5
        )
    pairs[0][0, 1] = 1e-7
    assert not try_diagonal_layers(
        tuple(c.to_ir()),
        MPSState.zero(10, device=device, config=MPSConfig(max_bond=2**depth)),
    )


@torch.no_grad()
def test_nonzero_initial_sites() -> None:
    c, _ = chain(10, 3)
    state = MPSState.zero(10, dtype=torch.complex64, config=MPSConfig(max_bond=8))
    for q in (0, 4, 9):
        state.tensors[q] = state.tensors[q].flip(2)
    assert try_diagonal_layers(tuple(c.to_ir()), state)
    torch.testing.assert_close(
        state.to_statevector().flatten(), reference(c, 545), atol=3e-6, rtol=3e-5
    )


@pytest.mark.parametrize(
    "reason",
    [
        "cap",
        "cutoff",
        "grad",
        "params",
        "wire",
        "missing",
        "bond",
        "matrix",
        "dtype",
        "nan",
        "inf",
        "batch",
        "depth",
        "size",
    ],
)
def test_rejection_keeps_input(reason: str) -> None:
    n = 9 if reason == "size" else 10
    c, pairs = chain(n, 5 if reason == "depth" else 2)
    gates = list(c.to_ir())
    config = MPSConfig(
        max_bond=3 if reason == "cap" else 32, cutoff=0.01 if reason == "cutoff" else 0
    )
    state = MPSState.zero(
        n, dtype=torch.complex64, config=config, bsz=2 if reason == "batch" else 1
    )
    if reason == "params":
        gates[-1] = replace(gates[-1], params={"theta": 1.0})
    if reason == "wire":
        gates[10] = replace(gates[10], wires=(1, 0))
    if reason == "missing":
        gates.pop()
    if reason == "bond":
        state.tensors[0] = state.tensors[0].expand(1, 1, 2, 2)
    if reason == "matrix":
        m = gates[-1].matrix
        assert m is not None
        m.requires_grad_()
    if reason == "dtype":
        gates[10] = replace(gates[10], matrix=pairs[0].to(torch.complex128))
    if reason == "nan":
        pairs[0][0, 0] = torch.nan
    if reason == "inf":
        m = gates[0].matrix
        assert m is not None
        m[0, 0] = torch.inf
    before = [x.clone() for x in state.tensors]
    with torch.set_grad_enabled(reason == "grad"):
        assert not try_diagonal_layers(tuple(gates), state)
    assert state.eager_two_site_regions == 0
    for a, b in zip(before, state.tensors, strict=True):
        assert torch.equal(a, b)


@torch.no_grad()
def test_requires_explicit_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local, "_auto_enabled", lambda _: True)
    monkeypatch.delenv("FQ_MPS_DIAGONAL_LAYERS", raising=False)
    c, _ = chain(10, 2)
    with patch(
        "flagquantum.simulation.mps.diagonal_layers.try_diagonal_layers"
    ) as route:
        run_mps(c, max_bond=32)
        route.assert_not_called()
