"""Coverage for independent forward rotations on wide MPS circuits."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import local, run_mps
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


@pytest.fixture
def widths(monkeypatch):
    calls = []
    rotate = MPSState._rotate_sites

    def record(self, name, tensor, angle):
        calls.append(tensor.shape[0])
        return rotate(self, name, tensor, angle)

    monkeypatch.setattr(MPSState, "_rotate_sites", record)
    monkeypatch.setattr(local, "_auto_enabled", lambda device: True)
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "1")
    monkeypatch.setenv("FQ_MPS_ROTATION_BUCKETS", "1")
    return calls


@torch.no_grad()
def test_rotation_chunk_tail_and_barriers(widths, monkeypatch):
    circuit = fq.Circuit(256, dtype=torch.complex64)
    for q in range(129):
        circuit.ry(q, 0.02 * q)
    circuit.rx(0, 0.37)
    circuit.cx(0, 1)
    for q in range(12):
        getattr(circuit, ("rx", "ry", "rz")[q % 3])(q, 0.11 * q)
    actual = run_mps(circuit, fuse_single_qubit=False)
    assert widths[:3] == [128, 1, 1]
    assert 4 in widths
    widths.clear()
    monkeypatch.setenv("FQ_MPS_ROTATION_BUCKETS", "0")
    expected = run_mps(circuit, fuse_single_qubit=False)
    assert set(widths) == {1}
    for x, y in zip(actual.tensors, expected.tensors, strict=True):
        torch.testing.assert_close(x, y)


@pytest.mark.parametrize("mode", ["narrow", "double", "grad", "batch", "disabled"])
def test_rotation_fallbacks(widths, mode, monkeypatch):
    if mode == "disabled":
        monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "0")
    batch = 2 if mode == "batch" else 1
    circuit = fq.Circuit(
        255 if mode == "narrow" else 256,
        dtype=torch.complex128 if mode == "double" else torch.complex64,
        bsz=batch,
    )
    for q in range(8):
        circuit.rx(q, 0.2)
    with torch.set_grad_enabled(mode == "grad"):
        run_mps(circuit)
    assert widths == [batch] * 8


@torch.no_grad()
def test_live_tensor_barrier(widths):
    theta = torch.tensor(0.25)
    circuit = fq.Circuit(256, dtype=torch.complex64)
    for q in range(9):
        circuit.ry(q, theta if q == 4 else 0.4)
    first = run_mps(circuit)
    theta.fill_(1.1)
    second = run_mps(circuit)
    assert widths == [4, 1, 4] * 2
    assert not torch.equal(first.tensors[4], second.tensors[4])


@pytest.mark.gpu
@pytest.mark.triton
@torch.no_grad()
def test_rotation_cuda_parity(monkeypatch):
    monkeypatch.setenv("FQ_MPS_AUTO", "1")
    if not torch.cuda.is_available() or not local._auto_enabled(torch.device("cuda:0")):
        pytest.skip("requires A800")
    circuit = fq.Circuit(256, device="cuda:0", dtype=torch.complex64)
    for layer in range(6):
        for q in range(256):
            getattr(circuit, ("rx", "ry", "rz")[(layer + q) % 3])(
                q, 0.19 * (q % 13 + 1)
            )
        for q in range(layer % 2, 255, 2):
            circuit.cx(q, q + 1)
    monkeypatch.setenv("FQ_MPS_ROTATION_BUCKETS", "0")
    expected = run_mps(circuit, max_bond=4)
    monkeypatch.setenv("FQ_MPS_ROTATION_BUCKETS", "1")
    actual = run_mps(circuit, max_bond=4)
    for x, y in zip(actual.tensors, expected.tensors, strict=True):
        assert torch.equal(x, y)
    assert actual.truncation_records
    assert [r.summary() for r in actual.truncation_records] == [
        r.summary() for r in expected.truncation_records
    ]


@torch.no_grad()
def test_active_register_against_dense_double(widths):
    wide = fq.Circuit(256, dtype=torch.complex64)
    dense = fq.Circuit(9, dtype=torch.complex128)
    for circuit in (wide, dense):
        for layer in range(4):
            for q in range(9):
                name = ("rx", "ry", "rz")[(q + layer) % 3]
                getattr(circuit, name)(q, (layer - q) * 0.21)
            for q in range(layer % 2, 8, 2):
                circuit.cx(q, q + 1)
    state = run_mps(wide)
    assert max(widths) >= 3
    active = MPSState(state.tensors[:9]).to_statevector()
    torch.testing.assert_close(
        active.to(torch.complex128), dense.state(), atol=2e-6, rtol=2e-5
    )
