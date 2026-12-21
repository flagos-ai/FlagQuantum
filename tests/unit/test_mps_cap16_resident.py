"""Double-precision, cap-16 captured splits and benchmark isolation."""

import os

import pytest
import torch

from benchmarks.mps_forward_parity import (
    Case,
    dense,
    flatten,
    gates_for,
    requires_unit_fidelity,
)
from benchmarks.mps_mutable_forward import CAP16_PAIRS, capture, variants
from benchmarks.mps_mutable_regression import _compare
from flagquantum.simulation.mps import native_prefix as native

pytestmark = pytest.mark.unit


def test_cap16_protocol(tmp_path):
    assert [(c.wires, c.depth, c.cap) for _, c in CAP16_PAIRS] == [
        (n, d, 16) for n in (24, 32) for d in (8, 9)
    ]
    for source, c in CAP16_PAIRS:
        assert requires_unit_fidelity(c) == (c.depth == 8)
        gates, other = variants(source, prefix=c)
        assert len(gates) == len(other) == c.wires * c.depth * 3 // 2 - c.depth // 2
        assert all(
            w == z and torch.equal(m.conj(), a)
            for (w, m), (z, a) in zip(gates, other, strict=True)
        )
    for flags in [dict(), dict(wide=True, gesvdr=True), dict(controls=True, gesvdr=True)]:
        with pytest.raises(ValueError, match="four fixed"):
            capture(tmp_path / "mixed", cap16=True, **flags)
    with pytest.raises(ValueError, match="suite mismatch"):
        _compare({}, {"cap16": True})


def test_native_cap16_route():
    library = os.getenv("FQ_TEST_NATIVE_PREFIX")
    if not library:
        pytest.skip("Set FQ_TEST_NATIVE_PREFIX to a trusted native build")
    gates = gates_for(Case("brickwork", 8, 5, 16, 832))
    gates = [(w, m.cdouble()) for w, m in gates]
    gates.append(((0, 7), torch.eye(4, dtype=torch.complex128)))
    output = native._run_native(
        native._load(library), 8, gates, 16, len(gates), 48, route_cut="left"
    )
    assert any(x.shape[-1] == 16 for x in output.tensors)
    torch.testing.assert_close(
        flatten([x[0] for x in output.tensors]), dense(8, gates), atol=1e-11, rtol=1e-11
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Jacobi")
@pytest.mark.parametrize("shape", [(16, 32), (32, 16), (32, 32)])
@pytest.mark.parametrize("probe", [False, True])
@torch.no_grad()
def test_cap16_factorization(shape, probe):
    from flagquantum.simulation.mps.svd_dispatch import _jacobi_launcher

    solve = _jacobi_launcher("complex128", roundoff=probe)
    g = torch.Generator().manual_seed(183)
    x = torch.randn((5, *shape), generator=g, dtype=torch.complex128)
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    expected = (u[:, :, :16] * s[:, None, :16]) @ vh[:, :16]
    report = "routing" if probe else "screened"
    gpu = x.cuda()
    assert solve(gpu[:1], 16) is None
    assert solve(gpu[:1], 16, device_report=True) is None
    left, right, info = solve(gpu, 16, device_report=report, independent_bonds=True)
    assert (info[:, 0] == 1).all()
    torch.testing.assert_close((left @ right).cpu(), expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        info[:, 2].cpu(), s[:, 16:].square().sum(1), atol=1e-10, rtol=1e-10
    )
    for i, pair in enumerate(gpu.split(1)):
        a, b, status = solve(pair, 16, device_report=report)
        assert torch.equal(a[0], left[i]) and torch.equal(b[0], right[i])
        assert torch.equal(status[0], info[i])
