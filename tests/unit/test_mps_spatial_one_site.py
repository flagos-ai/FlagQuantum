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


def test_forward_only_and_tail(monkeypatch):
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "1")
    c = fq.Circuit(257)
    layer(c, range(257), 0.09)
    with torch.enable_grad():
        assert not run_mps(c, max_bond=2).spatial_one_site_bucket_count
    with torch.no_grad():
        result = run_mps(c, max_bond=2)
        assert result.spatial_one_site_bucket_count == 2
        assert result.spatial_one_site_bucketed_gate_count == 256
        monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "0")
        ref = run_mps(c, max_bond=2)
        for a, b in zip(result.tensors, ref.tensors, strict=True):
            torch.testing.assert_close(a, b)


@torch.no_grad()
def test_short_and_batched_programs_stay_scalar(monkeypatch):
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "1")
    c = fq.Circuit(6)
    layer(c, range(3), 0.3)
    assert not run_mps(c).spatial_one_site_bucket_count
    layer(c, range(3, 6), 0.4)
    assert not run_mps(c.to_ir(), bsz=2).spatial_one_site_bucket_count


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


@torch.no_grad()
def test_batch_zero_disjoint_sites_and_opt_out(monkeypatch):
    from flagquantum.simulation.mps import state

    monkeypatch.setattr(state, "_auto_enabled", lambda device: True)
    monkeypatch.setenv("FQ_MPS_BATCH_ZERO", "1")
    result = state.MPSState.zero(256, dtype=torch.complex64)
    result.tensors[0].zero_()
    result.tensors[-1].fill_(2)
    expected = torch.tensor([1, 0], dtype=torch.complex64)
    for site in result.tensors[1:-1]:
        torch.testing.assert_close(site.flatten(), expected)
    assert result.tensors[1].storage_offset() == 2
    monkeypatch.setenv("FQ_MPS_BATCH_ZERO", "0")
    assert (
        state.MPSState.zero(256, dtype=torch.complex64).tensors[1].storage_offset() == 0
    )


@pytest.mark.parametrize("mixed", [False, True])
@torch.no_grad()
def test_local_pack_reads_live_gates_and_shares_only_uniform_controls(
    monkeypatch, mixed
):
    from flagquantum.simulation.mps import local

    monkeypatch.setattr(local, "_auto_enabled", lambda device: True)
    monkeypatch.setattr(local, "_apply_x_with_basis_controls", lambda *args: False)
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "1")
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "0")
    c = fq.Circuit(256, dtype=torch.complex64)
    matrices = [torch.eye(2, dtype=torch.complex64) for _ in range(8)]
    for q, matrix in enumerate(matrices):
        c.any(q, matrix=matrix, name="prebuilt")
    c.cx(0, 1).cx(2, 3)
    if mixed:
        c.cz(4, 5)
    else:
        c.cx(4, 5)
    c.cx(6, 7)
    ir = c.to_ir()
    original = local.gate_matrix
    calls = []

    def count(gate, **kwargs):
        calls.append(gate.name)
        return original(gate, **kwargs)

    monkeypatch.setattr(local, "gate_matrix", count)
    for i in range(2):
        if i:
            ir.instructions[4].matrix.copy_(torch.eye(2).flip(0))
        monkeypatch.setenv("FQ_MPS_LOCAL_PACK", "0")
        expected = run_mps(ir, dtype=torch.complex64, max_bond=2)
        monkeypatch.setenv("FQ_MPS_LOCAL_PACK", "1")
        calls.clear()
        actual = run_mps(ir, dtype=torch.complex64, max_bond=2)
        assert calls == (["cx", "cx", "cz", "cx"] if mixed else ["cx"])
        for a, b in zip(actual.tensors, expected.tensors, strict=True):
            torch.testing.assert_close(a, b)


@torch.no_grad()
def test_a800_local_pack_truncation_and_gate_updates(monkeypatch):
    if not torch.cuda.is_available() or not torch.cuda.get_device_name().startswith(
        "NVIDIA A800"
    ):
        pytest.skip("A800 required")
    monkeypatch.setenv("FQ_MPS_AUTO", "1")
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "1")
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    c = fq.Circuit(256, device="cuda:0", dtype=torch.complex64)
    for step in range(8):
        for q in range(256):
            angle = torch.tensor(0.17 * (q + 1) + step, dtype=torch.float64)
            a, b = angle.cos(), angle.sin()
            matrix = torch.stack([a, -b, b, a]).to(device="cuda", dtype=torch.complex64)
            c.any(q, matrix=matrix.reshape(2, 2).T, name="prebuilt")
        for q in range(step % 2, 255, 2):
            if step == 2 and q == 6:
                c.cz(q, q + 1)
            else:
                c.cx(q, q + 1)
    ir = c.to_ir()
    saved = None
    for update in (False, True):
        if update:
            ir.instructions[0].matrix.copy_(torch.eye(2, device="cuda"))
        states = []
        for mode in ("0", "1"):
            monkeypatch.setenv("FQ_MPS_BATCH_ZERO", mode)
            monkeypatch.setenv("FQ_MPS_LOCAL_PACK", mode)
            states.append(
                run_mps(ir, device="cuda:0", dtype=torch.complex64, max_bond=4)
            )
        base, packed = states
        assert packed.spatial_one_site_bucketed_gate_count > 0
        assert packed.spatial_two_site_bucketed_gate_count > 0
        assert packed.truncation_records
        assert packed.truncation_records == base.truncation_records
        assert all(
            torch.equal(a, b) for a, b in zip(base.tensors, packed.tensors, strict=True)
        )
        if saved is not None:
            assert any(
                not torch.equal(a, b)
                for a, b in zip(saved, packed.tensors, strict=True)
            )
        saved = packed.tensors


@pytest.mark.parametrize("n", [9, 10, 32])
@torch.no_grad()
def test_small_batch_zero_boundary(monkeypatch, n):
    from flagquantum.simulation.mps import state

    monkeypatch.setattr(state, "_auto_enabled", lambda device: True)
    monkeypatch.setenv("FQ_MPS_BATCH_ZERO", "1")
    result = state.MPSState.zero(n, dtype=torch.complex64)
    assert result.tensors[1].storage_offset() == (2 if n >= 10 else 0)
    result.tensors[0].zero_()
    assert result.tensors[1].flatten().tolist() == [1, 0]
    with torch.enable_grad():
        assert (
            state.MPSState.zero(n, dtype=torch.complex64).tensors[1].storage_offset()
            == 0
        )


@pytest.mark.parametrize("n", [9, 10, 12])
@pytest.mark.parametrize("swap", [True, False])
@torch.no_grad()
def test_pack_across_inactive_controls(monkeypatch, n, swap):
    from flagquantum.simulation.mps import local

    monkeypatch.setattr(local, "_auto_enabled", lambda device: True)
    monkeypatch.setenv("FQ_MPS_STRUCTURAL_RANK", "1")
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "0")
    monkeypatch.setenv("FQ_MPS_SPATIAL_ONE_SITE", "1")
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "1")
    c = fq.Circuit(n, dtype=torch.complex64)
    phase = torch.eye(4, dtype=torch.complex64)
    phase[3, 3] = 1j
    exchange = torch.eye(4, dtype=torch.complex64)[[0, 2, 1, 3]]
    for i in range(8):
        matrix = torch.eye(2, dtype=torch.complex64)
        if i % 2 == 0:
            matrix = matrix.flip(0)
        c.any(i, matrix=matrix, name="prebuilt")
        c.any(i, n - 1, matrix=phase, name="prebuilt")
        if swap and i == 3:
            c.any(0, 5, matrix=exchange, name="prebuilt")
    for change in (False, True):
        if change:
            phase[2, 2] = -1
        monkeypatch.setenv("FQ_MPS_LOCAL_PACK", "0")
        expected = run_mps(c, max_bond=32)
        monkeypatch.setenv("FQ_MPS_LOCAL_PACK", "1")
        actual = run_mps(c, max_bond=32)
        torch.testing.assert_close(actual.to_statevector(), expected.to_statevector())
        assert actual.eager_two_site_regions == expected.eager_two_site_regions
        assert actual.orthogonality_center == expected.orthogonality_center
        assert actual._canonical_center_valid == expected._canonical_center_valid
        buckets = (2 if swap else 1) if n >= 10 and not change else 0
        assert actual.spatial_one_site_bucket_count == buckets
        assert actual.spatial_one_site_bucketed_gate_count == (8 if buckets else 0)
