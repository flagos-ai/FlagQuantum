"""Ordered adjacent gates must preserve every original truncation."""

from __future__ import annotations

import pytest
import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.mps import local, swap_reports
from flagquantum.simulation.mps.models import CompiledMPSProgram, MPSConfig
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def _gates(device: str, count: int) -> tuple[Instruction, ...]:
    generator = torch.Generator().manual_seed(512)
    matrices = torch.randn(count, 4, 4, generator=generator, dtype=torch.complex64)
    gates = torch.linalg.qr(matrices).Q.to(device)
    return tuple(
        Instruction("prebuilt", (2 + i % 2, 3 + i % 2), matrix=gate)
        for i, gate in enumerate(gates)
    )


def _program(gates: tuple[Instruction, ...]) -> CompiledMPSProgram:
    return CompiledMPSProgram.compile(gates, signature=(), fuse_single_qubit=True)


def _state(device: str) -> MPSState:
    generator = torch.Generator().manual_seed(7)
    dims = (1, 2, 4, 8, 8, 4, 2, 1)
    return MPSState(
        [
            torch.randn(1, a, 2, b, generator=generator, dtype=torch.complex64).to(
                device
            )
            / 3
            for a, b in zip(dims[:-1], dims[1:], strict=True)
        ],
        config=MPSConfig(max_bond=8),
    )


def _equal(actual: MPSState, expected: MPSState) -> None:
    for a, b in zip(actual.tensors, expected.tensors, strict=True):
        assert torch.equal(a, b)
    assert actual.truncation_records == expected.truncation_records
    assert actual.truncation_errors == expected.truncation_errors
    assert actual.local_swap_count == actual.grouped_swap_count == 0
    assert actual.eager_two_site_regions == expected.eager_two_site_regions
    assert actual.orthogonality_center == expected.orthogonality_center
    assert actual.svd_gradient_method == expected.svd_gradient_method


@torch.no_grad()
def test_late_rejection_replays_original_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    gates = _gates("cpu", 5)
    expected, actual = _state("cpu"), _state("cpu")
    for gate in gates:
        expected.apply_instruction(gate)
    calls = 0

    def solve(
        pair: torch.Tensor, rank: int, *, device_report: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal calls
        assert device_report == "routing"
        calls += 1
        rows, cols = pair.shape[-2:]
        return (
            pair.new_zeros((1, rows, rank)),
            pair.new_zeros((1, rank, cols)),
            torch.tensor([[float(calls != len(gates)), 1.0, 0.2]]),
        )

    monkeypatch.setattr(swap_reports, "_jacobi_launcher", lambda: solve)
    assert local._adjacent_run(gates, _program(gates), 0, actual) == len(gates)
    assert calls == len(gates)
    assert actual.grouped_adjacent_count == 0
    _equal(actual, expected)


@pytest.mark.parametrize("length", [2, 3, 64, 67])
def test_group_boundaries(length: int, monkeypatch: pytest.MonkeyPatch) -> None:
    gates = _gates("cpu", length)
    reverse = Instruction("prebuilt", (3, 2), matrix=gates[0].matrix)
    sequence = (*gates, reverse, *gates)
    state = _state("cpu")
    assert not local._group_adjacent_enabled(state)
    seen = []

    def accept(
        mps: MPSState, route: tuple[int, ...], matrices: list[torch.Tensor]
    ) -> bool:
        assert mps is state and len(route) == len(matrices)
        seen.append(route)
        return True

    monkeypatch.setattr(local, "try_adjacent_run", accept)
    stop = local._adjacent_run(sequence, _program(sequence), 0, state)
    assert stop == (0 if length < 3 else min(length, 64))
    assert seen == ([tuple(g.wires[0] for g in gates[:stop])] if stop else [])


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_overlapping_cuda_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_GROUP_ADJACENT_REPORTS", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    gates = _gates("cuda", 12)
    expected, actual = _state("cuda"), _state("cuda")
    assert local._group_adjacent_enabled(actual)
    for gate in gates:
        expected.apply_instruction(gate)
    assert local._adjacent_run(gates, _program(gates), 0, actual) == len(gates)
    assert actual.grouped_adjacent_count == len(gates)
    _equal(actual, expected)


@pytest.mark.parametrize("cap", [1, 2, 3, 4, 5, 6, 7, 8, 9])
@torch.no_grad()
def test_automatic_group_report_caps(monkeypatch: pytest.MonkeyPatch, cap: int) -> None:
    state = _state("cpu")
    state.config = MPSConfig(max_bond=cap)
    monkeypatch.setenv("FQ_MPS_AUTO", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    monkeypatch.delenv("FQ_MPS_GROUP_ADJACENT_REPORTS", raising=False)
    assert not local._group_adjacent_enabled(state)
    monkeypatch.setattr(
        type(state),
        "device",
        property(lambda self: torch.device("cuda:0")),
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA A800")
    assert local._group_adjacent_enabled(state) is (2 <= cap <= 8)
    monkeypatch.setenv("FQ_MPS_GROUP_ADJACENT_REPORTS", "0")
    assert not local._group_adjacent_enabled(state)
