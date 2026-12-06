"""Exercise the opt-in kernels through the normal statevector operations."""

from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.kernels.provenance import triton_compiler_provenance
from flagquantum.simulation.statevector.operations import (
    _apply_fixed_permutation,
    _apply_matrix,
    _apply_matrix_layout,
)

pytestmark = [pytest.mark.gpu, pytest.mark.triton]


@pytest.fixture(autouse=True)
def flagtree_variants(monkeypatch):
    if not torch.cuda.is_available() or triton_compiler_provenance()[2:] != (
        "flagtree",
        "resolved",
    ):
        pytest.skip("requires a CUDA-interface GPU and the FlagTree compiler")
    monkeypatch.setenv("FQ_STATEVECTOR_FLAGTREE_VARIANTS", "1")


@pytest.mark.parametrize("wires", [(0,), (8,), (1, 8), (8, 1)])
def test_batched_matrix(wires):
    from flagquantum.simulation.kernels.triton.statevector import batched_matrix

    generator = torch.Generator().manual_seed(19)
    state = torch.randn(3, 1024, dtype=torch.complex64, generator=generator).cuda()
    width = 1 << len(wires)
    matrix = torch.randn(3, width, width, dtype=torch.complex64, generator=generator)
    matrix = matrix.cuda()
    launcher = f"apply_batched_matrix_{len(wires)}q"
    before = state.clone()
    expected = _apply_matrix_layout(state.cpu(), matrix.cpu(), wires, 10)
    with patch.object(
        batched_matrix, launcher, wraps=getattr(batched_matrix, launcher)
    ) as call:
        result = _apply_matrix(state, matrix, wires, 10)
    call.assert_called_once()
    torch.testing.assert_close(result.cpu(), expected)
    torch.testing.assert_close(state, before, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("gate", "wires"),
    [
        ("cx", (0, 8)),
        ("cx", (8, 0)),
        ("swap", (8, 9)),
        ("swap", (0, 8)),
        ("swap", (1, 5)),
    ],
)
def test_fixed_permutation(monkeypatch, gate, wires):
    from flagquantum.simulation.kernels.triton.statevector import permutation

    generator = torch.Generator().manual_seed(47)
    state = torch.randn(2, 1024, dtype=torch.complex64, generator=generator).cuda()
    before = state.clone()
    expected = _apply_fixed_permutation(state.cpu(), gate, wires, 10)
    launcher = {"cx": "apply_packed_cx_inplace", "swap": "apply_tiled_swap_inplace"}[
        gate
    ]
    with patch.object(
        permutation, launcher, wraps=getattr(permutation, launcher)
    ) as call:
        result = _apply_fixed_permutation(state, gate, wires, 10)
        call.assert_called_once()
        monkeypatch.delenv("FQ_STATEVECTOR_FLAGTREE_VARIANTS")
        default = _apply_fixed_permutation(state, gate, wires, 10)
        call.assert_called_once()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(default.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(state, before, rtol=0, atol=0)


def test_public_statevector_uses_batched_rotation():
    from flagquantum.simulation.kernels.triton.statevector import batched_matrix

    angles = torch.tensor([0.2, -0.7, 1.1])
    circuit = fq.Circuit(3, bsz=3).rx(1, theta=angles)
    expected = fq.run(
        circuit, options=fq.ExecutionOptions(backend="pytorch", device="cpu")
    ).state
    with patch.object(
        batched_matrix,
        "apply_batched_matrix_1q",
        wraps=batched_matrix.apply_batched_matrix_1q,
    ) as call:
        result = fq.run(
            circuit, options=fq.ExecutionOptions(backend="pytorch", device="cuda")
        ).state
        call.assert_called_once()
    torch.testing.assert_close(result.cpu(), expected)
