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


@pytest.mark.parametrize(
    "a,b", [(True, True), (True, False), (False, True), (False, False)]
)
def test_product_rank_bounds(a: bool, b: bool) -> None:
    from flagquantum.simulation.mps.controlled import product_swap_rank

    labels = {i for i, product in enumerate((a, b)) if product}
    rng = torch.Generator().manual_seed(57)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, dtype=torch.complex128, generator=rng)

    left = sample(3, 1, 2) * sample(1, 2, 1) if a else sample(3, 2, 2)
    right = sample(2, 1, 4) * sample(1, 2, 1) if b else sample(2, 2, 4)
    swapped = torch.einsum("lpk,kqr->lqpr", left, right).reshape(6, 8)
    rank = product_swap_rank(labels, 0, 3, 2, 4, 6)
    assert int(torch.linalg.matrix_rank(swapped)) <= rank
    assert rank == (2 if a and b else 4 if a else 3 if b else 6)
    assert labels == {i for i, product in enumerate((b, a)) if product}


@torch.no_grad()
def test_rejected_run_restores_product_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    state = MPSState.zero(
        4,
        device=torch.device("cpu"),
        dtype=torch.complex128,
        config=MPSConfig(max_bond=3),
    )
    state._untouched = {0}

    def reject(x, rank, *, device_report):
        assert rank == 1
        return None

    monkeypatch.setattr(swap_reports, "_double_jacobi_launcher", lambda: reject)
    assert not swap_reports.try_swap_run(state, (0,))
    assert state._untouched == {0} and state.product_rank_count == 0


@pytest.mark.parametrize("enabled", [False, True])
@torch.no_grad()
def test_product_rank_scope(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    import flagquantum as fq
    from benchmarks.mps_roundoff import PAIRS, product_count
    from benchmarks.mps_frozen_inputs import trial_gates
    from flagquantum.simulation.mps import run_mps

    source, case = PAIRS[0]
    gates = trial_gates(source)
    circuit = fq.Circuit(case.wires, dtype=torch.complex128)
    for w, m in gates:
        circuit.any(*w, matrix=m.cdouble(), name="prebuilt")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    monkeypatch.setenv("FQ_MPS_PRODUCT_SWAP_RANK", str(int(enabled)))
    state = run_mps(circuit, max_bond=case.cap, cutoff=0.0)
    assert state._untouched is None
    expected = product_count(case.wires, case.cap, gates)
    assert expected > 0
    assert state.product_rank_count == (expected if enabled else 0)
    assert state.product_rank_count == sum(
        r.source == "product_rank" for r in state.truncation_records
    )


@torch.no_grad()
def test_structural_bound_preserves_tiny_component(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flagquantum as fq
    from benchmarks.mps_forward_parity import flatten
    from flagquantum.simulation.mps import run_mps

    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    monkeypatch.setenv("FQ_MPS_PRODUCT_SWAP_RANK", "1")
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "auto")
    circuit = fq.Circuit(5, dtype=torch.complex128)
    gate = torch.eye(4, dtype=torch.complex128)
    gate[3, 0], gate[0, 3] = 1e-20, -1e-20
    circuit.any(0, 3, matrix=gate, name="prebuilt")
    state = run_mps(circuit, max_bond=3, cutoff=0.0)
    assert state.product_rank_count == 2
    vector = flatten([site[0] for site in state.tensors])
    assert vector[18].item() == pytest.approx(1e-20, rel=1e-12, abs=0.0)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("adjacent", [True, False])
@torch.no_grad()
def test_pair_graph_fresh_inputs_and_atomic_rejection(monkeypatch, adjacent):
    monkeypatch.setattr(swap_reports._cache, "entries", {})
    route = (1, 2, 3)
    matrix = torch.eye(4, device="cuda", dtype=torch.complex64)

    def run(state, replay):
        monkeypatch.setenv("FQ_MPS_PAIR_GRAPH", str(int(replay)))
        if adjacent:
            return swap_reports.try_adjacent_run(state, route, [matrix] * 3)
        return swap_reports.try_swap_run(state, route)

    first = _state("cuda")
    assert run(first, True)
    saved = [s.clone() for s in first.tensors]
    matrix.copy_(matrix[[0, 1, 3, 2]])
    fresh = _state("cuda")
    eager = _state("cuda")
    for state in (fresh, eager):
        state.tensors[2].mul_(0.5j)
    assert run(eager, False)
    assert run(fresh, True)
    assert fresh.truncation_records == eager.truncation_records
    for a, b in zip(fresh.tensors, eager.tensors, strict=True):
        assert torch.equal(a, b)
    invalid = _state("cuda")
    invalid.tensors[2].fill_(float("nan"))
    before = list(invalid.tensors)
    assert not run(invalid, True)
    assert not invalid.truncation_records
    assert all(a is b for a, b in zip(invalid.tensors, before, strict=True))
    for a, b in zip(saved, first.tensors, strict=True):
        assert torch.equal(a, b)
    assert len(swap_reports._cache.entries) == 1
