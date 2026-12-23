"""Product-state permutations must preserve physical wire order and phases."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.local import _product_swaps
from flagquantum.simulation.mps.models import MPSConfig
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
@pytest.mark.parametrize("bucket", ["0", "1"])
@pytest.mark.parametrize("batch", [1, 3])
@torch.no_grad()
def test_permutations(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    dtype: torch.dtype,
    bucket: str,
    batch: int,
) -> None:
    monkeypatch.setenv("FQ_MPS_PRODUCT_PERMUTATIONS", "1")
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", bucket)
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    c = fq.Circuit(6, bsz=batch, dtype=dtype, device=device)
    swap = torch.eye(4, dtype=dtype, device=device)[[0, 2, 1, 3]]
    for i in range(6):
        c.ry(i, 0.35 * i + 0.22).rz(i, 0.53 * i)
    c.swap(1, 0).any(2, 3, matrix=swap, name="prebuilt").swap(4, 5)
    c.x(0).swap(5, 0).h(4).swap(1, 4).any(2, 1, matrix=swap.T, name="prebuilt")
    state = run_mps(c, max_bond=1)
    assert state.max_bond == 1 and not state.truncation_records
    assert state.eager_two_site_regions == 6 and not state.local_swap_count
    assert state.orthogonality_center is None and not state._canonical_center_valid
    torch.testing.assert_close(state.to_statevector(), c.state())
    if batch == 1:
        state.apply_two(state._fixed_gate_matrix("cx"), 0)
        assert state.max_bond == 1


@torch.no_grad()
def test_mutable_operator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_PRODUCT_PERMUTATIONS", "1")
    swap = torch.eye(4, dtype=torch.complex64)[[0, 2, 1, 3]]
    c = fq.Circuit(3).x(0).any(0, 1, matrix=swap, name="prebuilt").swap(1, 2)
    assert run_mps(c, max_bond=4).max_bond == 1
    swap.copy_(torch.eye(4))
    actual = run_mps(c, max_bond=4)
    assert actual.max_bond > 1
    torch.testing.assert_close(actual.to_statevector(), c.state())


@torch.no_grad()
def test_exact_operator_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_PRODUCT_PERMUTATIONS", "1")
    state = MPSState.zero(3)
    gate = fq.Circuit(3).swap(0, 1).to_ir().instructions[0]
    swap = torch.eye(4, dtype=state.dtype)[[0, 2, 1, 3]]
    near = swap.clone()
    near[1, 1] = torch.tensor(1e-20j, dtype=state.dtype, device=state.device)
    assert _product_swaps((gate,), state)
    for other in (
        replace(gate, matrix=near),
        replace(gate, name="prebuilt", matrix=near),
        replace(gate, name="cx"),
        replace(gate, metadata={"is_channel": True}),
        replace(gate, params={"theta": 1.0}),
        replace(gate, matrix=1j * swap),
        replace(gate, matrix=swap.real),
        replace(gate, matrix=swap.unsqueeze(0)),
    ):
        assert not _product_swaps((gate, other), state)
    assert not _product_swaps(
        (replace(gate, matrix=swap),) * 1024 + (replace(gate, matrix=near),), state
    )
    assert not _product_swaps((gate,), MPSState.zero(3, config=MPSConfig(cutoff=1e-6)))
    with torch.enable_grad():
        assert not _product_swaps((gate,), state)
    state.apply_two(state._fixed_gate_matrix("cx"), 0)
    assert not _product_swaps((gate,), state)
    monkeypatch.setenv("FQ_MPS_PRODUCT_PERMUTATIONS", "0")
    assert not _product_swaps((gate,), MPSState.zero(3))


@torch.no_grad()
def test_entangling_program(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_PRODUCT_PERMUTATIONS", "1")
    c = fq.Circuit(4).h(0).cx(0, 1).swap(1, 3).rz(3, 0.23)
    state = run_mps(c, max_bond=4)
    assert state.max_bond > 1
    torch.testing.assert_close(state.to_statevector(), c.state())
