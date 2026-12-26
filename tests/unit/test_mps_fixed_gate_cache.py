"""Cache per-state fixed gate matrices without sharing mutable tensors."""

from __future__ import annotations

import pytest
import torch

from flagquantum.simulation.mps import state as state_module
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def test_fixed_gate_matrix_is_cached_per_state_device_and_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    original = state_module.gate_entry

    def counting_gate_entry(name: str) -> object:
        calls.append(name)
        return original(name)

    monkeypatch.setattr(state_module, "gate_entry", counting_gate_entry)
    state = MPSState.zero(2, dtype=torch.complex64)
    first = state._fixed_gate_matrix("swap")
    second = state._fixed_gate_matrix("swap")

    assert second is first
    assert calls == ["swap"]
    assert first.dtype == torch.complex64

    converted = MPSState.zero(2, dtype=torch.complex128)._fixed_gate_matrix("swap")
    assert converted.dtype == torch.complex128
    assert calls == ["swap", "swap"]

    mixed = state._fixed_gate_matrix("i")
    assert mixed.dtype == torch.complex64
    assert calls == ["swap", "swap", "i"]


def test_cached_fixed_gate_matrix_survives_use() -> None:
    state = MPSState.zero(2, dtype=torch.complex64)
    matrix = state._fixed_gate_matrix("swap")
    snapshot = matrix.clone()

    state.apply_two(matrix, 0)

    assert state._fixed_gate_matrix("swap") is matrix
    assert torch.equal(matrix, snapshot)
