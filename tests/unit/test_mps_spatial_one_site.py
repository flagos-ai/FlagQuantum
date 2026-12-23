"""Spatial one-site contraction preserves the compiled gate order."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps

pytestmark = pytest.mark.unit


def layer(circuit, wires, angle):
    for q in wires:
        a = torch.tensor(angle * (1 + q), dtype=torch.float64)
        u = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()]).reshape(2, 2)
        circuit.any(q, matrix=u.to(torch.complex128).T, name="explicit")


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("bucket", [True, False])
@torch.no_grad()
def test_repeat_mixed_shapes_and_fusion(monkeypatch, dtype, bucket):
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", str(int(bucket)))
    c = fq.Circuit(9, dtype=dtype)
    layer(c, range(8), 0.1)
    layer(c, range(7), 0.2)
    c.rx(6, 0.37).rz(6, 0.48)
    c.cx(0, 1).cx(3, 4).cx(7, 8)
    layer(c, reversed(range(9)), 0.3)
    c.cx(0, 8)
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "0")
    base = run_mps(c, max_bond=32)
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "1")
    actual = run_mps(c, max_bond=32)
    assert base.spatial_one_site_bucket_count == 0
    assert (actual.spatial_one_site_bucket_count >= 3) == bucket
    assert actual.spatial_one_site_bucketed_gate_count == (23 if bucket else 0)
    torch.testing.assert_close(
        actual.to_statevector(), base.to_statevector(), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(actual.to_statevector(), c.state(), rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_forward_only_and_tail(monkeypatch):
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "1")
    c = fq.Circuit(257, dtype=torch.complex64)
    layer(c, range(257), 0.09)
    with torch.enable_grad():
        assert not run_mps(c, max_bond=2).spatial_one_site_bucket_count
    result = run_mps(c, max_bond=2)
    assert result.spatial_one_site_bucket_count == 2
    assert result.spatial_one_site_bucketed_gate_count == 256
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "0")
    reference = run_mps(c, max_bond=2)
    for actual, expected in zip(result.tensors, reference.tensors, strict=True):
        torch.testing.assert_close(actual, expected)


@torch.no_grad()
def test_short_and_batched_programs_stay_scalar(monkeypatch):
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "1")
    c = fq.Circuit(6)
    layer(c, range(3), 0.3)
    assert not run_mps(c).spatial_one_site_bucket_count
    layer(c, range(3, 6), 0.4)
    assert not run_mps(c.to_ir(), bsz=2).spatial_one_site_bucket_count


@pytest.mark.gpu
@pytest.mark.triton
@torch.no_grad()
def test_cuda_bucket_reaches_one_site_kernel(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from flagquantum.simulation.mps import local
    from flagquantum.simulation.mps.models import CompiledMPSProgram
    from flagquantum.simulation.mps.state import MPSState

    c = fq.Circuit(18, device="cuda")
    layer(c, range(1, 17), 0.17)
    tensors = [
        torch.randn(1, left, 2, right, device="cuda", dtype=torch.complex64)
        for left, right in [(1, 16)] + [(16, 16)] * 16 + [(16, 1)]
    ]
    state = MPSState(tensors)
    instructions = tuple(c.to_ir())
    program = CompiledMPSProgram.compile(
        instructions, signature=(), fuse_single_qubit=True
    )
    monkeypatch.setenv("FQ_TRITON_MPS_ONE_SITE", "1")
    assert local._apply_spatial_one_sites(instructions, program, 0, state) == 16
    assert state.triton_one_site_regions == 1
    for i, gate in enumerate(instructions, 1):
        expected = torch.einsum("pq,blqr->blpr", gate.matrix.to(tensors[i]), tensors[i])
        torch.testing.assert_close(state.tensors[i], expected, rtol=1e-5, atol=1e-6)
