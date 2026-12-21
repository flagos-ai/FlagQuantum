"""Transactional validation of short-bond SWAP reports."""

from __future__ import annotations

import pytest
import torch

from flagquantum.simulation.mps import swap_reports
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def _state(device: str) -> MPSState:
    rng = torch.Generator().manual_seed(17)
    dims = (1, 2, 4, 8, 8, 4, 2, 1)
    tensors = [
        torch.randn(1, a, 2, b, generator=rng, dtype=torch.complex64).to(device) / 3
        for a, b in zip(dims[:-1], dims[1:], strict=True)
    ]
    return MPSState(tensors, config=MPSConfig(max_bond=8))


@pytest.mark.parametrize("invalid", [None, 0, 1, 2])
@torch.no_grad()
def test_transaction(monkeypatch: pytest.MonkeyPatch, invalid: int | None) -> None:
    state = _state("cpu")
    state._cycle_rank = True
    before = list(state.tensors)
    route = (1, 2, 4)
    calls = 0

    def solve(
        pair: torch.Tensor, rank: int, *, device_report: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal calls
        assert device_report == "routing"
        calls += 1
        u, s, vh = torch.linalg.svd(pair, full_matrices=False)
        scale = s[:, :rank].sqrt()
        info = torch.tensor([[1.0, 0.5, float(calls)]], dtype=torch.float64)
        if invalid is not None and calls == len(route):
            info[0, invalid] = 0 if invalid == 0 else float("nan")
        return u[:, :, :rank] * scale[:, None], vh[:, :rank] * scale[:, :, None], info

    monkeypatch.setattr(swap_reports, "_jacobi_launcher", lambda: solve)
    assert swap_reports.try_swap_run(state, route) is (invalid is None)
    assert calls == len(route)
    if invalid is not None:
        assert all(a is b for a, b in zip(before, state.tensors, strict=True))
        assert not state.truncation_errors and not state.truncation_records
        assert state.orthogonality_center is None
        assert state.local_swap_count == state.cycle_rank_count == 0
        assert state.grouped_swap_count == state.eager_two_site_regions == 0
        calls = 0
        state._apply_swap_run(route)
        assert state.local_swap_count == 3 and state.grouped_swap_count == 0
        return
    assert state.grouped_swap_count == state.local_swap_count == 3
    assert state.cycle_rank_count == 1
    assert state.truncation_errors == [2.0]
    assert [r.source for r in state.truncation_records] == ["cycle_rank"]
    assert state.orthogonality_center == 5


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("wires", [(0, 6), (5, 1)])
@torch.no_grad()
def test_swap_reports_on_cuda(
    monkeypatch: pytest.MonkeyPatch, wires: tuple[int, int]
) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    gate = torch.eye(4, device="cuda", dtype=torch.complex64)[[0, 1, 3, 2]]
    expected, actual = _state("cuda"), _state("cuda")
    monkeypatch.setenv("FQ_MPS_GROUP_SWAP_REPORTS", "0")
    expected.apply_two_remote(gate, wires)
    monkeypatch.setenv("FQ_MPS_GROUP_SWAP_REPORTS", "1")
    actual.apply_two_remote(gate, wires)
    assert actual.grouped_swap_count == actual.local_swap_count > 0
    assert actual.local_swap_count == expected.local_swap_count
    assert actual.truncation_records == expected.truncation_records
    assert actual.truncation_errors == expected.truncation_errors
    assert actual.orthogonality_center == expected.orthogonality_center
    assert actual.svd_gradient_method == expected.svd_gradient_method
    for a, b in zip(actual.tensors, expected.tensors, strict=True):
        assert torch.equal(a, b)


@torch.no_grad()
def test_roundoff_full_width_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    state = MPSState(
        [x.cdouble() for x in _state("cpu").tensors], config=MPSConfig(max_bond=8)
    )
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "roundoff")

    def solve(pair, rank, *, device_report):
        assert rank == min(pair.shape[-2:])
        return (
            pair.new_zeros((1, pair.shape[1], rank)),
            pair.new_zeros((1, rank, pair.shape[2])),
            torch.tensor([[1.0, 0.0, 1e-30]], dtype=torch.float64),
        )

    monkeypatch.setattr(swap_reports, "_double_jacobi_launcher", lambda: solve)
    assert swap_reports.try_swap_run(state, (1,))
    assert state.truncation_errors == [1e-30]
    (record,) = state.truncation_records
    assert record.kept_rank == record.original_rank
