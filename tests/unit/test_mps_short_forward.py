"""Hybrid MPS forward tests without requiring an accelerator."""

import numpy as np
import pytest
import torch

from flagquantum.simulation.mps import short_forward as sf


def gates():
    x = torch.eye(2, dtype=torch.complex128).flip(0)
    cx = torch.eye(4, dtype=x.dtype)[[0, 1, 3, 2]]
    return [((2,), x), ((2, 0), cx)]


def test_reversed_nonlocal():
    state = sf._host_forward(gates(), 3, 2)
    expected = torch.eye(8, dtype=torch.complex128)[5:6]
    torch.testing.assert_close(state.to_statevector(), expected)
    assert state.local_swap_count == 2
    assert state.eager_two_site_regions == 3


def test_truncation():
    rng = np.random.default_rng(3)
    ops = [
        (w, torch.from_numpy(np.linalg.qr(rng.normal(size=(4, 4)))[0]).cdouble())
        for w in [(0, 1), (2, 3), (1, 2)]
    ]
    state = sf._host_forward(ops, 4, 2)
    assert len(state.truncation_records) == 1
    assert len(state.truncation_errors) == 1
    full = sf._host_forward(ops, 4, 4)
    assert not full.truncation_records


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(sf, "_inputs", lambda c, cap: (3, c))
    return gates()


def test_refresh_and_ownership(inputs):
    plan = sf.ShortForward(inputs, 2)
    a, report = plan(inputs)
    assert report.reason == "accepted"
    inputs[0][1].copy_(torch.eye(2))
    b, report = plan(inputs)
    assert report.reason == "accepted"
    assert a.to_statevector().abs().argmax() == 5
    assert b.to_statevector().abs().argmax() == 0
    with pytest.raises(ValueError, match="topology"):
        plan(inputs[::-1])


@pytest.mark.parametrize("diff,reason", [(0.1, "disagreement"), (np.nan, "invalid")])
def test_retry(inputs, monkeypatch, diff, reason):
    marker = object()
    monkeypatch.setattr(sf, "_probe", lambda *args: (diff, 0.0))
    monkeypatch.setattr(sf, "run_guarded_mps", lambda *a, **kw: (marker, None))
    state, report = sf.ShortForward(inputs, 2)(inputs)
    assert state is marker and report.reason == reason


def test_reject_grad():
    with torch.enable_grad(), pytest.raises(ValueError, match="no_grad"):
        sf.ShortForward(None, 2)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@torch.no_grad()
def test_qaoa_cap_three_against_independent_reference(monkeypatch, device):
    """An unframed phase check can accept two wrong truncations together."""
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    import flagquantum as fq
    from benchmarks.mps_forward_parity import fidelity, inner
    from benchmarks.mps_layer_parity import reference
    from benchmarks.mps_mutable_forward import GRID, PAIRS, variants

    source, case = next(
        (s, c) for s, c in PAIRS + GRID if c.name == "qaoa-12-5-3-123"
    )
    inputs = variants(source)
    target, _ = reference(case, inputs[0])
    assert target is not None
    if device == "cpu":
        # Bypass only the CUDA input restriction for the host calculation.
        monkeypatch.setattr(sf, "_inputs", lambda x, cap: (case.wires, current))
    for index, current in enumerate(inputs):
        circuit = fq.Circuit(
            case.wires, device=torch.device(device), dtype=torch.complex128
        )
        for wires, op in current:
            circuit.any(*wires, matrix=op.cdouble().to(device), name="prebuilt")
        if not index:
            plan = sf.ShortForward(circuit, case.cap)
        state, _ = plan(circuit)
        sites = [a[0].cpu() for a in state.tensors]
        ref = [x.conj_physical() for x in target] if index else target
        assert abs(1 - fidelity(sites, ref)) <= 1e-5
        assert abs(inner(sites, sites).real - inner(ref, ref).real) <= 1e-4
