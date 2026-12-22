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
