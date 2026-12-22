"""Check physical site order and input-dependent proofs for packed layers."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import local, run_mps
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.product_layers import try_product_layers
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def make_program(
    device="cpu", reverse=False, fused=False, *, hadamard=False, dtype=torch.complex64
):
    eye = torch.eye(4, dtype=dtype, device=device)
    swap = eye[[0, 2, 1, 3]]
    controlled = eye[[0, 3, 2, 1]] if reverse else eye[[0, 1, 3, 2]]
    c = fq.Circuit(10, dtype=dtype, device=device)
    h = torch.tensor([[0.6, 0.8j], [0.8j, 0.6]], dtype=dtype, device=device)
    x = torch.tensor([[0.8, -0.6], [0.6, 0.8]], dtype=dtype, device=device)
    if hadamard:
        h = torch.tensor([[1, 1], [1, -1]], dtype=dtype, device=device) / 2**0.5
        x = torch.eye(2, dtype=dtype, device=device).flip(0)
    c.any(0, matrix=h, name="prebuilt")
    if fused:
        c.any(0, matrix=x, name="prebuilt")
    c.any(0, 9, matrix=swap, name="prebuilt")
    c.any(*((9, 0) if reverse else (0, 9)), matrix=controlled, name="prebuilt")
    for q in range(9):
        c.any(q, matrix=x if q % 2 else h, name="prebuilt")
    c.any(2, 8, matrix=swap, name="prebuilt")
    for q in range(10):
        c.any(q, matrix=h if q % 3 else x, name="prebuilt")
    c.any(1, 6, matrix=swap, name="prebuilt")
    return c, controlled


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@torch.no_grad()
def test_product_layers_permute_and_recheck(monkeypatch, device, reverse, fused, dtype):
    monkeypatch.setattr(local, "_auto_enabled", lambda device: True)
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "1")
    c, control = make_program(device, reverse, fused, dtype=dtype)
    if dtype == torch.complex128:
        monkeypatch.delenv("FQ_MPS_DOUBLE_PRODUCT_LAYERS", raising=False)
        monkeypatch.setenv("FQ_MPS_PRODUCT_LAYERS", "1")
        assert run_mps(c, max_bond=32).local_swap_count > 0
        monkeypatch.setenv("FQ_MPS_DOUBLE_PRODUCT_LAYERS", "1")
    tol = 2e-12 if dtype == torch.complex128 else 2e-5
    for changed in (False, True):
        if changed:
            control.mul_(1j)
        monkeypatch.setenv("FQ_MPS_PRODUCT_LAYERS", "0")
        expected = run_mps(c, max_bond=32)
        monkeypatch.setenv("FQ_MPS_PRODUCT_LAYERS", "1")
        result = run_mps(c, max_bond=32)
        torch.testing.assert_close(
            result.to_statevector(), expected.to_statevector(), atol=tol, rtol=tol
        )
        assert result.dtype == dtype
        if not changed:
            assert result.eager_two_site_regions == 4
            assert result.max_bond == 1
            assert result.local_swap_count == 0
            assert result.orthogonality_center is None
            assert not result._canonical_center_valid
            torch.testing.assert_close(result.to_statevector(), c.state())
        else:
            assert result.local_swap_count > 0


@pytest.mark.parametrize(
    "problem",
    [
        "initial",
        "roundoff",
        "nonfinite",
        "binding",
        "grad",
        "shape",
        "depth",
        "cutoff",
        "batch",
        "channel",
        "late_pair",
        "nonfinite_site",
        "nonfinite_gate",
        "dtype",
        "native",
    ],
)
@torch.no_grad()
def test_rejection_does_not_write(problem):
    c, control = make_program(fused=True)
    state = MPSState.zero(
        10,
        bsz=2 if problem == "batch" else 1,
        config=MPSConfig(cutoff=1e-6 if problem == "cutoff" else 0),
    )
    gates = list(c.to_ir())
    if problem == "initial":
        state.tensors[9][0, 0, 1, 0] = 1e-20
    if problem == "roundoff":
        control[2, 0] = 1e-20j
    if problem == "nonfinite":
        control[2, 3] = float("nan")
    if problem == "binding":
        gates[0] = replace(gates[0], params={"unused": 1.0})
    if problem == "grad":
        gates[0].matrix.requires_grad_()
    if problem == "shape":
        gates[0] = replace(gates[0], matrix=torch.ones(1, 2, 2, dtype=torch.complex64))
    if problem == "channel":
        gates[0] = replace(gates[0], metadata={"is_channel": True})
    if problem == "nonfinite_site":
        state.tensors[0][0, 0, 0, 0] = float("inf")
    if problem == "nonfinite_gate":
        gates[0].matrix[0, 0] = float("inf")
    if problem == "late_pair":
        gates[-1] = replace(gates[-1], matrix=control)
    if problem == "dtype":
        gates[0] = replace(gates[0], matrix=gates[0].matrix.to(torch.complex128))
    if problem == "native":
        gates[2] = replace(gates[2], name="swap", matrix=None)
    before = [x.clone() for x in state.tensors]
    assert not try_product_layers(tuple(gates), state, fuse=problem != "depth")
    assert state.eager_two_site_regions == 0
    assert state.orthogonality_center == 0
    for x, y in zip(before, state.tensors, strict=True):
        torch.testing.assert_close(x, y)


@torch.no_grad()
def test_product_layers_require_opt_in_and_matching_depth(monkeypatch):
    c, _ = make_program(fused=True)
    monkeypatch.setattr(local, "_auto_enabled", lambda device: True)
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "1")
    monkeypatch.delenv("FQ_MPS_PRODUCT_LAYERS", raising=False)
    assert run_mps(c, max_bond=32).local_swap_count > 0
    monkeypatch.setenv("FQ_MPS_PRODUCT_LAYERS", "1")
    assert run_mps(c, max_bond=32, fuse_single_qubit=False).local_swap_count > 0
    assert run_mps(c, max_bond=32).local_swap_count == 0
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "0")
    assert run_mps(c, max_bond=32).local_swap_count > 0


@torch.no_grad()
def test_product_layers_nonzero_input_and_live_matrices():
    c, _ = make_program()
    gates = tuple(c.to_ir())
    for changed in (False, True):
        if changed:
            gates[0].matrix.copy_(torch.eye(2, dtype=torch.complex64))
        state = MPSState.zero(10)
        state.apply_one(torch.eye(2, dtype=torch.complex64).flip(0), 3)
        expected = MPSState.zero(10)
        expected.apply_one(torch.eye(2, dtype=torch.complex64).flip(0), 3)
        for gate in gates:
            expected.apply_instruction(gate)
        assert try_product_layers(gates, state, fuse=True)
        torch.testing.assert_close(
            state.to_statevector(), expected.to_statevector(), atol=2e-5, rtol=2e-5
        )


@torch.no_grad()
def test_rank_deficient_swaps_against_dense():
    # A rank-deficient QR in the ordinary CPU route can be nonfinite.
    # Use a dense oracle for this product of Hadamards and permutations.
    c, control = make_program(hadamard=True)
    state = MPSState.zero(10, dtype=torch.complex64)
    assert try_product_layers(tuple(c.to_ir()), state, fuse=True)
    torch.testing.assert_close(state.to_statevector(), c.state())
    control.mul_(1j)
    fresh = MPSState.zero(10, dtype=torch.complex64)
    assert not try_product_layers(tuple(c.to_ir()), fresh, fuse=True)
    assert fresh.eager_two_site_regions == 0
