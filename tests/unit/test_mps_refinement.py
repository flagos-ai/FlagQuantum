"""Guarded fused basis updates for full-width sharded MPS splits."""

from __future__ import annotations

import pytest
import torch

from flagquantum.simulation.kernels.catalog import (
    KernelRequest,
    match_kernel_implementations,
)
from flagquantum.simulation.mps import wide_projection as wp

pytestmark = pytest.mark.unit


def test_refinement_catalog():
    for device, dtype, eligible in [
        ("cuda", "complex128", True),
        ("cuda", "complex64", False),
        ("cpu", "complex128", False),
    ]:
        result = match_kernel_implementations(
            KernelRequest(
                semantic_id="mps.factorization.refinement_step.local",
                device=device,
                dtype=dtype,
                layout="mps_pair_bucket",
                direction="forward",
                addressing=("local",),
                providers=("triton",),
            )
        )
        assert [x.implementation.implementation_id for x in result.candidates] == (
            ["FQKI-TRITON-MPS-017-A"] if eligible else []
        )


@torch.no_grad()
def test_cpu_fallback(monkeypatch):
    monkeypatch.setenv("FQ_TRITON_MPS_SHARDED", "1")
    monkeypatch.setattr(
        wp, "_correction_launcher", lambda: pytest.fail("unexpected provider")
    )
    matrix = torch.diag(torch.arange(1, 129).cfloat())[None]
    assert wp._project(matrix, refine=True) is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("batch", [1, 2, 5])
@torch.no_grad()
def test_cuda_correction(batch):
    launch = wp._correction_launcher()
    g = torch.Generator().manual_seed(57)
    h = torch.randn(batch, 128, 128, dtype=torch.complex128, generator=g).cuda() * 1e-4
    s = torch.eye(128, dtype=h.dtype, device=h.device) + h * 0.1
    h.diagonal(dim1=-2, dim2=-1).copy_(torch.arange(128, device=h.device))
    h[:, 63, 63] = h[:, 64, 64] = 64
    s[:, 63, 63] = s[:, 64, 64] = 1
    energy = torch.arange(1, batch + 1, device=h.device, dtype=torch.float64)
    index = torch.arange(128, device=h.device)
    for tol in (1e-7, 1e-11):
        diag = h.diagonal(dim1=-2, dim2=-1).real / s.diagonal(dim1=-2, dim2=-1).real
        gap = diag[:, None, :] - diag[:, :, None]
        error = h - s * diag[:, None, :]
        keep = (
            ((index[:, None] >= 63) | (index[None, :] >= 63))
            & (gap.abs() > tol * energy[:, None, None])
            & (error.abs() < 0.2 * gap.abs())
        )
        expected = torch.where(
            keep, error / gap, (torch.eye(128, device=h.device) - s) * 0.5
        )
        torch.testing.assert_close(
            launch(h, s, energy, tol), expected, rtol=1e-10, atol=1e-14
        )
    for bad in (h.mH, h[:, :, :64], h.conj(), h.clone().requires_grad_()):
        with pytest.raises(ValueError):
            launch(bad, s, energy, 1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_graph_policy_and_retry(monkeypatch):
    cache = wp._ProjectionCache()
    monkeypatch.setattr(wp, "_cache", cache)
    raw = wp._correction_launcher()
    calls = []

    def record(*args):
        calls.append(True)
        return raw(*args)

    monkeypatch.setattr(wp, "_correction_launcher", lambda: record)
    solve = wp._bounded_eigh
    attempts = []

    def eigen(g, **kwargs):
        attempts.append(g.dtype)
        w, v = solve(g, **kwargs)
        if corrupt and g.dtype == torch.complex64:
            v[..., [0, 127]] = v[..., [127, 0]]
        return w, v

    monkeypatch.setattr(wp, "_bounded_eigh", eigen)
    saved = []
    for enabled, corrupt, scale in [
        (False, False, 1),
        (True, False, 2),
        (True, True, 3),
        (True, False, 4),
    ]:
        monkeypatch.setenv("FQ_TRITON_MPS_SHARDED", str(int(enabled)))
        attempts.clear()
        x = torch.diag(torch.arange(1, 129, device="cuda").cfloat() * scale).repeat(
            5, 1, 1, 1
        )
        result = wp._project(x, refine=True, replay=True)
        assert result is not None and bool(calls) == enabled
        assert attempts == [torch.complex64] + ([torch.complex128] if corrupt else [])
        saved.append((result, x))
    assert len(cache.entries) == 3
    for (left, right, _), x in saved:
        torch.testing.assert_close(
            left @ right, x * (torch.arange(128, device="cuda") >= 64)
        )
