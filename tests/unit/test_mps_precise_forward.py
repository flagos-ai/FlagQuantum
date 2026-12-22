"""High-precision working sites for bounded, balanced MPS forwards."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import precise_forward as precise
from flagquantum.simulation.mps import run_mps

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    for name in (
        "PRECISE_FORWARD",
        "STRUCTURAL_RANK",
        "BALANCED_SVD",
        "SPATIAL_BUCKET",
    ):
        monkeypatch.setenv("FQ_MPS_" + name, "1")


def circuit():
    c = fq.Circuit(8, dtype=torch.complex64)
    for layer in range(6):
        for q in range(8):
            name = ("rx", "ry", "rz")[(q + layer) % 3]
            getattr(c, name)(q, (q - layer) * 0.39)
        for q in range(layer % 2, 7, 2):
            c.cx(q, q + 1)
    return c


@torch.no_grad()
def test_balanced_forward_precision_and_metadata(monkeypatch):
    c = circuit()
    result = run_mps(c, max_bond=2)
    assert result.spatial_one_site_bucketed_gate_count == 48
    assert result.dtype == torch.complex64
    assert result.config.svd_driver == "gesvd"
    assert result.max_bond == 2 and not result._structural_rank
    assert result.truncation_records
    monkeypatch.setenv("FQ_MPS_PRECISE_FORWARD", "0")
    reference = run_mps(c, max_bond=2)
    assert reference.spatial_one_site_bucketed_gate_count == 0
    torch.testing.assert_close(
        result.to_statevector(), reference.to_statevector(), atol=1e-5, rtol=1e-4
    )
    for a, b in zip(
        result.truncation_records, reference.truncation_records, strict=True
    ):
        assert (a.bond, a.kept_rank, a.original_rank, a.source) == (
            b.bond,
            b.kept_rank,
            b.original_rank,
            b.source,
        )
        assert a.discarded_weight == pytest.approx(b.discarded_weight, abs=2e-5)


@torch.no_grad()
def test_dense_order_and_live_matrix():
    c = fq.Circuit(6, dtype=torch.complex64)
    m = torch.eye(2, dtype=torch.complex64)
    c.ry(0, 0.75)
    c.rx(1, 0.86)
    c.rz(0, -0.27)
    c.cx(0, 1)
    c.cx(1, 2)
    c.cx(3, 4)
    c.any(5, matrix=m, name="prebuilt")
    first = run_mps(c, max_bond=16)
    assert first.spatial_one_site_bucketed_gate_count == 4
    saved = first.to_statevector().clone()
    torch.testing.assert_close(saved, c.state())
    m.copy_(m.flip(0))
    second = run_mps(c, max_bond=16)
    expected = saved.reshape(1, -1, 2).flip(-1).reshape_as(saved)
    torch.testing.assert_close(second.to_statevector(), expected)
    assert not torch.equal(saved, second.to_statevector())
    assert torch.equal(saved, first.to_statevector())


@pytest.mark.parametrize(
    "mode", ["gradient", "tensor", "reverse", "cutoff", "wide", "off", "inference"]
)
def test_precise_fallbacks(monkeypatch, mode):
    c = circuit()
    if mode == "tensor":
        c.rx(2, torch.tensor(0.1))
    if mode == "reverse":
        c.cx(1, 0)
    if mode == "off":
        monkeypatch.setenv("FQ_MPS_STRUCTURAL_RANK", "0")

    def fail(*args):
        pytest.fail("ineligible instruction reached the grouped execution path")

    monkeypatch.setattr(precise, "_apply_layer", fail)
    with (
        torch.inference_mode(mode == "inference"),
        torch.set_grad_enabled(mode == "gradient"),
    ):
        run_mps(
            c,
            max_bond=32 if mode == "wide" else 16,
            cutoff=1e-6 if mode == "cutoff" else 0.0,
        )


@torch.no_grad()
@pytest.mark.parametrize("balanced", ["auto", "1"])
def test_precise_exact_start(monkeypatch, balanced):
    from flagquantum.simulation.mps.entrypoints import run_mps_adaptive

    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", balanced)
    c = circuit()
    result = run_mps_adaptive(c, exact_start=True, initial_max_bond=2, max_bond_cap=32)
    state = result.state
    assert state.config.max_bond == 8
    assert state.max_bond <= 8
    assert state.controlled_expansion_count == 21
    assert state.spatial_one_site_bucketed_gate_count == 48
    assert not result.rerun and result.final_plan.budget_satisfied
    assert not state.truncation_records and not state.truncation_errors
    assert state._canonical_center_valid and state.orthogonality_center == 7
    assert state.dtype == torch.complex64
    torch.testing.assert_close(state.to_statevector(), c.state(), atol=2e-6, rtol=1e-5)


@torch.no_grad()
def test_expansion_honors_insufficient_cap(monkeypatch):
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    state = run_mps(circuit(), max_bond=4)
    assert state.max_bond <= 4
    assert not state.controlled_expansion_count
    assert state.truncation_records
    assert not state.adaptive_bond_plan(global_error_budget=0).budget_satisfied


@torch.no_grad()
def test_repeated_control_and_arbitrary_packed_endpoints(monkeypatch):
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    c = fq.Circuit(8, dtype=torch.complex64)
    for q in range(8):
        c.rx(q, 0.16 * q)
    for q in (2, 0, 6, 2, 1, 5, 3, 4, 2, 2, 2, 2):
        c.cx(q, q + 1)
        if q == 1:
            c.rz(2, -0.71)
    state = run_mps(c, max_bond=64)
    assert state.controlled_expansion_count == 12
    assert state.spatial_one_site_bucketed_gate_count == 9
    torch.testing.assert_close(state.to_statevector(), c.state(), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("n", [3, 6, 9])
@pytest.mark.parametrize("zero", [None, 0, 1])
@torch.no_grad()
def test_width_two_scan_matches_full_complex_state(n, zero):
    rng = torch.Generator().manual_seed(344 + n)
    sites = [
        torch.randn(
            1,
            1 if i == 0 else 2,
            2,
            1 if i == n - 1 else 2,
            dtype=torch.complex128,
            generator=rng,
        )
        / 2
        for i in range(n)
    ]
    if zero is not None:
        sites[0][..., zero] = 0
    state = precise.MPSState(sites)
    reference = state.to_statevector()
    assert precise._width_two_prefix(state)
    assert state._canonical_center_valid
    assert state.orthogonality_center == n - 1
    assert state.bond_dims == (2,) * (n - 1)
    torch.testing.assert_close(
        state.to_statevector(), reference, rtol=1e-11, atol=1e-12
    )
    for t in state.tensors[:-1]:
        q = t.reshape(-1, 2)
        torch.testing.assert_close(
            q.mH @ q, torch.eye(2, dtype=q.dtype), rtol=0, atol=1e-9
        )


@torch.no_grad()
def test_width_two_rejects_ill_conditioned_metrics_without_mutation():
    eye = torch.eye(2, dtype=torch.complex128)
    x = torch.tensor([[1, 1], [0, 1e-9]], dtype=torch.complex128)
    state = precise.MPSState(
        [
            x.reshape(1, 1, 2, 2),
            torch.stack([eye, eye], dim=1).unsqueeze(0),
            eye.reshape(1, 2, 2, 1),
        ]
    )
    original = [v.clone() for v in state.tensors]
    assert not precise._width_two_prefix(state)
    assert not state._canonical_center_valid
    for old, new in zip(original, state.tensors, strict=True):
        assert torch.equal(old, new)
    expected = state.to_statevector()
    state.orthogonalize_left()
    torch.testing.assert_close(state.to_statevector(), expected)
    assert not precise._width_two_prefix(precise.MPSState.zero(32))


@torch.no_grad()
def test_wide_exact_start_and_dense_parity(monkeypatch):
    from flagquantum.simulation.mps.entrypoints import run_mps_adaptive

    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    monkeypatch.setenv("FQ_MPS_WIDE_EXACT", "1")
    c = fq.Circuit(16, dtype=torch.complex64)
    for layer in range(14):
        for q in range(16):
            c.ry(q, 0.2 * (layer - q))
        for q in range(layer % 2, 15, 2):
            c.cx(q, q + 1)
    result = run_mps_adaptive(
        c, exact_start=True, initial_max_bond=16, max_bond_cap=256
    )
    state = result.state
    assert state.config.max_bond == 128
    assert state.controlled_expansion_count == 105
    assert not result.rerun and result.final_plan.budget_satisfied
    assert not state.truncation_records
    assert state._canonical_center_valid and state.orthogonality_center == 15
    torch.testing.assert_close(state.to_statevector(), c.state(), atol=2e-6, rtol=1e-5)


def test_wide_exact_bound_guards(monkeypatch):
    from flagquantum.core.ir.circuit import Instruction

    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    monkeypatch.setenv("FQ_MPS_WIDE_EXACT", "1")
    gates = (Instruction("cx", (0, 1)),) * 8

    def bound(n=64, cap=256, ops=gates):
        return precise.wide_exact_bound(ops, torch.device("cpu"), n, cap)

    assert bound() == 256
    assert bound(n=65) is None
    assert bound(cap=255) is None
    assert bound(cap=512, ops=gates + gates[:1]) is None
    assert bound(ops=gates + (Instruction("cx", (1, 0)),)) is None
    monkeypatch.setenv("FQ_MPS_WIDE_EXACT", "0")
    assert bound() is None


@pytest.mark.parametrize(
    "cuts",
    [
        (0, 1, 2, 3, 4, 5, 6),
        (6, 5, 4, 3, 2, 1, 0),
        (1, 2, 4, 0, 1, 3, 4, 3, 5, 6, 2),
    ],
)
@torch.no_grad()
def test_cx_endpoint_levels_preserve_each_site(cuts, monkeypatch):
    from flagquantum.core.ir.circuit import Instruction

    rng = torch.Generator().manual_seed(49)
    sites = [
        torch.randn(1, 1, 2, 1, dtype=torch.complex128, generator=rng) for _ in range(8)
    ]
    gates = tuple(Instruction("cx", (q, q + 1)) for q in cuts)
    expected = precise.MPSState([s.clone() for s in sites])
    for gate in gates:
        precise._expand_layer(expected, (gate,))
    actual = precise.MPSState(sites)
    calls = []
    original = precise.expand_controlled_site

    def count(site, **kwargs):
        calls.append(site.shape[0])
        return original(site, **kwargs)

    monkeypatch.setattr(precise, "expand_controlled_site", count)
    precise._expand_layer(actual, gates)
    assert actual.controlled_expansion_count == len(cuts)
    assert sum(calls) == 2 * len(cuts)
    if len(cuts) == 7:
        assert len(calls) == 3
    for a, b in zip(actual.tensors, expected.tensors, strict=True):
        assert torch.equal(a, b)


@torch.no_grad()
def test_cx_endpoint_levels_stop_at_local_rotations(monkeypatch):
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    c = fq.Circuit(8, dtype=torch.complex64)
    for q in range(8):
        c.rx(q, 0.27 * (q + 1))
    for q in range(7):
        c.cx(q, q + 1)
    c.ry(4, -0.91)
    for q in reversed(range(7)):
        c.cx(q, q + 1)
    state = run_mps(c, max_bond=4)
    assert state.controlled_expansion_count == 14
    torch.testing.assert_close(state.to_statevector(), c.state(), atol=2e-6, rtol=1e-5)


@torch.no_grad()
def test_width_two_auto_requires_every_cut_once(monkeypatch):
    from flagquantum.simulation.mps import entrypoints

    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    monkeypatch.setenv("FQ_MPS_PRECISE_FORWARD", "auto")
    monkeypatch.setenv("FQ_MPS_WIDTH_TWO_PREFIX", "1")
    monkeypatch.setattr(entrypoints, "_auto_enabled", lambda _device: True)
    decisions = []
    original = precise.precise_forward

    def observe(*args, **kwargs):
        out = original(*args, **kwargs)
        decisions.append(out is not None)
        return out

    monkeypatch.setattr(precise, "precise_forward", observe)
    c = fq.Circuit(64, dtype=torch.complex64)
    c.ry(0, 0.81)
    for q in range(62):
        c.cx(q, q + 1)
    run_mps(c, max_bond=2)
    c.cx(62, 63)
    state = run_mps(c, max_bond=2)
    assert state.controlled_expansion_count == 63
    assert not state.truncation_records
    c.cx(21, 22)
    run_mps(c, max_bond=4)
    assert decisions == [False, True, False]
    monkeypatch.setenv("FQ_MPS_WIDTH_TWO_PREFIX", "0")
    run_mps(c, max_bond=4)
    assert len(decisions) == 3
