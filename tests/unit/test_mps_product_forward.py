"""Batched product-state forward execution and atomic fallback."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.local import _product_forward
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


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
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("batch", [1, 3])
@torch.no_grad()
def test_product_forward_batches_gates_and_swaps(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    dtype: torch.dtype,
    batch: int,
) -> None:
    monkeypatch.setenv("FQ_MPS_PRODUCT_FORWARD", "1")
    monkeypatch.setenv("FQ_MPS_PRODUCT_PERMUTATIONS", "0")
    circuit = fq.Circuit(7, bsz=batch, dtype=dtype, device=device)
    angles = torch.linspace(-0.4, 0.7, batch, dtype=torch.float32, device=device)
    swap = torch.eye(4, dtype=dtype, device=device)[[0, 2, 1, 3]]
    for layer in range(3):
        for wire in range(7):
            circuit.ry(wire, angles * (0.13 + 0.02 * wire) + 0.07 * layer)
            circuit.rz(wire, angles * 0.11 - 0.03 * layer + 0.01 * wire)
        if layer % 2:
            circuit.any(0, 6, matrix=swap, name="prebuilt").swap(2, 5)
        else:
            circuit.swap(1, 4).any(3, 0, matrix=swap.T, name="prebuilt")
    circuit.x(6).h(2).swap(6, 0)

    state = run_mps(circuit, max_bond=8)

    assert state.max_bond == 1
    assert not state.truncation_records
    assert state.eager_two_site_regions == 7
    assert not state.local_swap_count
    assert state.orthogonality_center is None and not state._canonical_center_valid
    torch.testing.assert_close(state.to_statevector(), circuit.state())


@torch.no_grad()
def test_product_forward_refuses_non_swap_atomically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_MPS_PRODUCT_FORWARD", "1")
    circuit = fq.Circuit(5).x(0).swap(0, 4).cx(1, 3)
    state = MPSState.zero(5)
    before = [tensor.clone() for tensor in state.tensors]
    instructions = tuple(circuit.to_ir())

    assert not _product_forward(instructions, state)
    assert state.eager_two_site_regions == 0
    for actual, expected in zip(state.tensors, before, strict=True):
        torch.testing.assert_close(actual, expected)
