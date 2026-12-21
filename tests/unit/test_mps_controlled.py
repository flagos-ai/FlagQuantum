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


def test_expansion_catalog():
    from flagquantum.simulation.mps.controlled import _expansion_match

    for device, dtype, eligible in [
        ("cuda", "complex64", True),
        ("cuda", "complex128", False),
        ("cpu", "complex64", False),
    ]:
        result = _expansion_match(device_type=device, dtype=dtype)
        assert [x.implementation.implementation_id for x in result.candidates] == (
            ["FQKI-TRITON-MPS-016-A"] if eligible else []
        )


def test_expansion_fallback(monkeypatch):
    from flagquantum.simulation.mps import controlled

    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "1")
    monkeypatch.setattr(
        controlled,
        "_load_cataloged_tensor_kernel",
        lambda *a: pytest.fail("unexpected provider load"),
    )
    site = torch.randn(1, 3, 2, 4, dtype=torch.complex64)
    torch.testing.assert_close(
        expand_controlled_site(site, control=False, left=True, gate="cx"),
        torch.cat((site, site.flip(2)), 3),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize(
    "control,gate", [(True, "cx"), (False, "cx"), (False, "cz"), (False, "rzz")]
)
@torch.no_grad()
def test_cuda_expansion(monkeypatch, left, control, gate):
    pytest.importorskip("triton")
    from flagquantum.simulation.mps import controlled

    actual_load = controlled._load_cataloged_tensor_kernel
    calls = []

    def load(implementation):
        calls.append(implementation.implementation_id)
        return actual_load(implementation)

    monkeypatch.setattr(controlled, "_load_cataloged_tensor_kernel", load)
    for lsize, rsize in [(1, 1), (7, 19), (32, 64)]:
        site = torch.randn(1, lsize, 2, rsize, dtype=torch.complex64, device="cuda")
        if lsize == 7:
            site = site.transpose(1, 2).contiguous().transpose(1, 2)
            assert not site.is_contiguous()
        phases = (
            torch.randn(4, 4, dtype=site.dtype, device=site.device).diagonal()
            if gate == "rzz"
            else None
        )
        kwargs = dict(control=control, left=left, gate=gate, diagonal=phases)
        monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "0")
        expected = expand_controlled_site(site, **kwargs)
        monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "1")
        torch.testing.assert_close(expand_controlled_site(site, **kwargs), expected)
    assert calls == ["FQKI-TRITON-MPS-016-A"] * 3


@pytest.mark.parametrize("reverse", [False, True])
@torch.no_grad()
def test_nonlocal_diagonal(monkeypatch, reverse):
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    c = fq.Circuit(5, dtype=torch.complex128)
    for i in range(5):
        c.ry(i, 0.51 * i + 0.17).rz(i, 0.32 * i)
    wires = (4, 0) if reverse else (0, 4)
    values = torch.tensor([0.23, -0.27, 0.53, 1.1], dtype=torch.float64)
    c.any(*wires, matrix=torch.diag((1j * values).exp()), name="prebuilt")
    c.cx(3, 1).rzz(2, 1, 0.37).cz(0, 4)
    result = run_mps(c, max_bond=16)
    assert result.controlled_expansion_count == 4
    torch.testing.assert_close(
        result.to_statevector(), c.state(), atol=1e-10, rtol=1e-10
    )
    assert not controlled_fits(c.to_ir(), 8, local=True)
    assert not controlled_fits(c.to_ir(), 16)


def test_diagonal_guard_is_exact():
    matrix = torch.eye(4, dtype=torch.complex64)
    g = fq.Circuit(2).any(0, 1, matrix=matrix, name="prebuilt").to_ir().instructions[0]
    assert controlled_fits([g], 2, local=True)
    altered = matrix.clone()
    altered[0, 3] = 1e-23j
    assert not controlled_fits([replace(g, matrix=altered)], 2, local=True)
    assert not controlled_fits([g], 2)


@pytest.mark.parametrize("bucket", [True, False])
@pytest.mark.parametrize("reverse", [False, True])
def test_structural_rank_split(monkeypatch, bucket, reverse):
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    monkeypatch.setenv("FQ_MPS_STRUCTURAL_RANK", "1")
    monkeypatch.delenv("FQ_MPS_CONTROLLED_EXPANSION", raising=False)
    c = fq.Circuit(8, dtype=torch.complex128)
    for q in range(8):
        c.ry(q, 0.2 + q * 0.1)
    for q in range(0, 8, 2):
        c.cx(q, q + 1)
    for q in (1, 3, 5):
        a, b = (q + 1, q) if reverse else (q, q + 1)
        c.cz(a, b)
    with torch.no_grad():
        monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", str(int(bucket)))
        result = run_mps(c, max_bond=3)
        assert result.structural_rank_count == 3
        assert result.config.max_bond == 3 and not result._structural_rank
        records = [
            r for r in result.truncation_records if r.source == "controlled_rank"
        ]
        assert len(records) == 3
        assert all(
            r.kept_rank == 2
            and r.original_rank == 4
            and r.max_bond == 3
            and 0 <= r.discarded_weight < 1e-24
            for r in records
        )
        torch.testing.assert_close(
            result.to_statevector(), c.state(), atol=1e-11, rtol=1e-11
        )


@pytest.mark.parametrize(
    "mode", ["off", "grad", "cutoff", "custom", "distant", "unbalanced", "swap"]
)
def test_structural_rank_guards(monkeypatch, mode):
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "0" if mode == "unbalanced" else "1")
    monkeypatch.setenv("FQ_MPS_STRUCTURAL_RANK", "0" if mode == "off" else "1")
    c = fq.Circuit(4, dtype=torch.complex128).h(0).h(2).cx(0, 1).cx(2, 3).cx(1, 2)
    if mode == "custom":
        c.any(1, 2, matrix=torch.eye(4, dtype=torch.complex128), name="prebuilt")
    if mode == "distant":
        c.cx(0, 3)
    if mode == "swap":
        c.swap(1, 2)
    with torch.set_grad_enabled(mode == "grad"):
        result = run_mps(c, max_bond=4, cutoff=1e-10 if mode == "cutoff" else 0)
    assert result.structural_rank_count == 0


@torch.no_grad()
def test_left_sweep_reduces_wide_bond_after_expansion(monkeypatch):
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    c = (
        fq.Circuit(4, dtype=torch.complex128)
        .h(0)
        .cx(0, 1)
        .cx(1, 0)
        .cx(0, 1)
        .cz(1, 2)
        .cx(3, 2)
    )
    out = run_mps(c, max_bond=8)
    assert out.controlled_expansion_count == 5
    assert out.tensors[0].shape[-1] == out.tensors[1].shape[1] == 2
    assert out.orthogonality_center == 3
    torch.testing.assert_close(out.to_statevector(), c.state(), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("reverse", [False, True])
@torch.no_grad()
def test_batched_endpoints_preserve_wire_order(monkeypatch, device, reverse):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from flagquantum.simulation.mps import local

    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    c = fq.Circuit(10, device=device, dtype=torch.complex64)
    for q in range(10):
        c.ry(q, 0.13 * (q + 1))
    for q in range(9):
        pair = (q + 1, q) if reverse else (q, q + 1)
        (c.cz if q % 3 == 2 else c.cx)(*pair)
    c.h(4).cx(0, 1).cx(2, 3).cx(4, 5).cx(6, 7).rzz(8, 9, 0.2).cx(3, 6)
    calls = []

    def track(*args, **kwargs):
        calls.append(args[0].shape)
        return expand_controlled_site(*args, **kwargs)

    monkeypatch.setattr(local, "expand_controlled_site", track)
    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "0")
    original = run_mps(c, max_bond=16, device=device)
    count = len(calls)
    calls.clear()
    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "1")
    result = run_mps(c, max_bond=16, device=device)
    assert 0 < len(calls) < count
    assert (
        result.controlled_expansion_count == original.controlled_expansion_count == 15
    )
    assert result.eager_two_site_regions == original.eager_two_site_regions
    torch.testing.assert_close(
        result.to_statevector(), original.to_statevector(), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(result.to_statevector(), c.state(), rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_batch_splits_large_layer_and_stops_before_single(monkeypatch):
    from flagquantum.simulation.mps import local

    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "1")
    c = fq.Circuit(70).h(0)
    for q in range(69):
        c.cx(q, q + 1)
    c.x(4)
    calls = []

    def track(*args, **kwargs):
        calls.append(args[0].shape)
        return expand_controlled_site(*args, **kwargs)

    monkeypatch.setattr(local, "expand_controlled_site", track)
    state = run_mps(c, max_bond=2)
    assert state.controlled_expansion_count == 69
    assert len(calls) == 7
    assert max(max(s) for s in calls) <= 64


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("reverse", [True, False])
@torch.no_grad()
def test_diagonal_path_batches_both_bonds(monkeypatch, device, reverse):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from flagquantum.simulation.mps import local

    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    c = fq.Circuit(9, dtype=torch.complex64, device=device)
    for i in range(9):
        c.ry(i, 0.73 + 0.1 * i)
    c.cx(2, 3)
    for layer in range(2):
        for i in range(8):
            a, b = (8 - i, 7 - i) if reverse else (i, i + 1)
            if i % 2:
                c.rzz(a, b, 0.13 * (i + 1))
            else:
                v = torch.tensor([0.32, 0.14 * i, -0.7, 0.29 + layer], device=device)
                c.any(a, b, matrix=torch.diag((1j * v).exp()), name="prebuilt")
        c.rx(3, 0.4)
    c.cz(0, 8)
    # QR can choose different bases in rank-deficient null spaces.
    # Compare each tensor in the original gauge, then the physical state.
    snapshots = []
    canonicalize = local.MPSState.orthogonalize_left

    def snapshot(state):
        snapshots.append([t.clone() for t in state.tensors])
        return canonicalize(state)

    monkeypatch.setattr(local.MPSState, "orthogonalize_left", snapshot)
    calls = []

    def track(site, **kwargs):
        if kwargs.get("project_opposite"):
            calls.append(site.shape[0])
        return expand_controlled_site(site, **kwargs)

    monkeypatch.setattr(local, "expand_controlled_site", track)
    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "0")
    baseline = run_mps(c, device=device, max_bond=16)
    assert not calls
    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "1")
    actual = run_mps(c, device=device, max_bond=16)
    assert sum(calls) == 14 and max(calls) > 1
    assert (
        baseline.controlled_expansion_count == actual.controlled_expansion_count == 18
    )
    assert len(snapshots) == 2
    for a, b in zip(*snapshots, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        actual.to_statevector(), baseline.to_statevector(), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(actual.to_statevector(), c.state(), rtol=1e-5, atol=1e-6)
    calls.clear()
    assert run_mps(c, max_bond=4, device=device).controlled_expansion_count == 0
    assert not calls


@pytest.mark.parametrize("left", [True, False])
@torch.no_grad()
def test_interior_asymmetric_bonds(monkeypatch, left):
    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "1")
    x = torch.randn(5, 3, 2, 7, dtype=torch.complex128)
    d = torch.randn(5, 4, 4, dtype=x.dtype).diagonal(dim1=-2, dim2=-1)
    actual = expand_controlled_site(
        x, control=False, left=left, gate="prebuilt", diagonal=d, project_opposite=True
    )
    for i, site in enumerate(x.split(1)):
        first = expand_controlled_site(
            site, control=False, left=left, gate="prebuilt", diagonal=d[i]
        )
        expected = expand_controlled_site(first, control=True, left=not left, gate="cz")
        torch.testing.assert_close(actual[i], expected[0])
    with pytest.raises(ValueError, match="four phases"):
        expand_controlled_site(
            x,
            control=False,
            left=left,
            gate="prebuilt",
            diagonal=d[0],
            project_opposite=True,
        )


@torch.no_grad()
def test_diagonal_path_batch_bound_and_remote_barrier(monkeypatch):
    from flagquantum.simulation.mps import local

    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "1")
    circuit = fq.Circuit(70)
    for i in range(69):
        circuit.rzz(i, i + 1, 0.07 * i)
    circuit.rzz(69, 0, 0.21)
    sizes = []

    def track(site, **kwargs):
        if kwargs.get("project_opposite"):
            sizes.append(site.shape[0])
        return expand_controlled_site(site, **kwargs)

    monkeypatch.setattr(local, "expand_controlled_site", track)
    actual = run_mps(circuit, max_bond=4)
    assert sizes == [32, 32, 4]
    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "0")
    baseline = run_mps(circuit, max_bond=4)
    assert (
        actual.controlled_expansion_count == baseline.controlled_expansion_count == 70
    )
    for a, b in zip(actual.tensors, baseline.tensors, strict=True):
        torch.testing.assert_close(a, b)
