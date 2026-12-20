"""Exact controlled expansion must agree with dense gates and fall back atomically."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.controlled import (
    controlled_fits,
    expand_controlled_site,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["cx", "cz"])
@pytest.mark.parametrize("reverse", [False, True])
def test_factors_with_nontrivial_outer_bonds(name, reverse):
    rng = torch.Generator().manual_seed(751)
    a = torch.randn(2, 3, 2, 5, generator=rng, dtype=torch.complex128)
    b = torch.randn(2, 5, 2, 7, generator=rng, dtype=torch.complex128)
    left = expand_controlled_site(a, control=not reverse, left=True, gate=name)
    right = expand_controlled_site(b, control=reverse, left=False, gate=name)
    expected = torch.einsum("blim,bmjr->blijr", a, b).flatten(2, 3)
    if name == "cx":
        expected = expected[:, :, [0, 3, 2, 1] if reverse else [0, 1, 3, 2]]
    else:
        expected[:, :, 3] *= -1
    actual = torch.einsum("blim,bmjr->blijr", left, right).flatten(2, 3)
    torch.testing.assert_close(actual, expected)


def test_whole_program_proof():
    gate = fq.Circuit(3).cx(0, 1).to_ir().instructions[0]
    assert controlled_fits([gate] * 5, 32)
    assert not controlled_fits([gate] * 5, 31)
    assert not controlled_fits([gate] * 7, 1024)
    for g in (
        replace(gate, matrix=torch.eye(4)),
        replace(gate, name="swap"),
        replace(gate, wires=(0, 2)),
        replace(gate, metadata={"is_channel": True}),
        replace(gate, params={"theta": 0.2}),
    ):
        assert not controlled_fits([gate, g], 16)


@pytest.mark.parametrize(
    "cap,cutoff,grad,active",
    [
        (8, 0.0, False, True),
        (3, 0.0, False, False),
        (8, 1e-6, False, False),
        (8, 0.0, True, False),
    ],
)
def test_local_route(monkeypatch, cap, cutoff, grad, active):
    from flagquantum.simulation.mps import local

    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    c = fq.Circuit(6, dtype=torch.complex128)
    for i in range(6):
        c.ry(i, 0.13 + i * 0.29).rz(i, 0.2 * i)
    c.cx(1, 0).cz(2, 3).cx(4, 5).h(1).cx(1, 2).cz(4, 3).cx(0, 1)
    calls = []

    def tracked(*a, **kw):
        calls.append(kw)
        return expand_controlled_site(*a, **kw)

    monkeypatch.setattr(local, "expand_controlled_site", tracked)
    with torch.set_grad_enabled(grad):
        result = run_mps(c, max_bond=cap, cutoff=cutoff)
    assert len(calls) == (12 if active else 0)
    if active:
        assert result.max_bond <= cap and not result.truncation_errors
        torch.testing.assert_close(
            result.to_statevector(), c.state(), atol=1e-9, rtol=1e-9
        )


@pytest.mark.parametrize("rounded_once", [False, True])
def test_spectral_reference_and_local_accuracy(monkeypatch, rounded_once):
    from benchmarks.mps_controlled_forward import rotations, spectral_reference
    from benchmarks.mps_forward_parity import Case, dense, flatten, gates_for

    case = Case("brickwork", 10, 6, 8, 302)
    gates = rotations(case) if rounded_once else gates_for(case)
    expected = dense(case.wires, gates)
    torch.testing.assert_close(
        flatten(spectral_reference(case, gates)), expected, atol=1e-11, rtol=1e-11
    )
    c = fq.Circuit(case.wires)
    for wires, g in gates:
        if len(wires) == 1:
            c.any(*wires, matrix=g, name="prebuilt")
        else:
            c.cx(*wires)
    with torch.no_grad():
        for enabled in ("0", "1"):
            monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", enabled)
            result = run_mps(c, max_bond=case.cap)
            torch.testing.assert_close(
                result.to_statevector().flatten().to(expected.dtype),
                expected,
                atol=2e-5,
                rtol=2e-5,
            )
