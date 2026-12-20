"""Correctness and rejection checks for grouped inward canonicalization."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.mps import canonicalization as sweep
from flagquantum.simulation.mps import canonical_chain as chain
from flagquantum.simulation.mps.canonicalization import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
    factor_left_canonical_site,
    factor_right_canonical_site,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("length", [2, 8])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@torch.no_grad()
def test_chain_matches_positive_diagonal_qr(
    right: bool, length: int, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = torch.Generator().manual_seed(302)
    sites = [
        (torch.randn(1, 64, 2, 64, dtype=torch.complex64, generator=generator) / 12).to(
            device
        )
        for _ in range(length)
    ]
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    if device == "cuda":
        result = chain.try_canonical_chain(sites, right=right)
    else:
        assert chain.try_canonical_chain(sites, right=right) is None
        result = chain._factor_chain(sites, right=right)
    assert result is not None
    canonical, transfer = result
    expected = None
    for x, q in zip(sites, canonical, strict=True):
        x = x.to(torch.complex128)
        if right:
            if expected is not None:
                x = absorb_right_canonical_transfer(x, expected)
            expected, ref = factor_right_canonical_site(x)
        else:
            if expected is not None:
                x = absorb_left_canonical_transfer(expected, x)
            ref, expected = factor_left_canonical_site(x)
        torch.testing.assert_close(q.to(ref.dtype), ref, atol=2e-6, rtol=2e-5)
    assert expected is not None
    torch.testing.assert_close(
        transfer.to(expected.dtype), expected, atol=2e-6, rtol=2e-5
    )


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_bad_final_site_rejects_entire_run(right: bool, bad: float) -> None:
    first = torch.randn(1, 8, 2, 8, dtype=torch.complex64)
    before = first.clone()
    assert (
        chain._factor_chain([first, torch.full_like(first, bad)], right=right) is None
    )
    assert torch.equal(before, first)


def test_bad_triangular_solve_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    solve = torch.linalg.solve_triangular
    monkeypatch.setattr(
        torch.linalg,
        "solve_triangular",
        lambda *args, **kwargs: -solve(*args, **kwargs),
    )
    site = torch.randn(1, 8, 2, 8, dtype=torch.complex64)
    assert chain._factor_chain([site, site], right=False) is None


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("reject", [False, True])
def test_runs_respect_incoming_edges_and_center(
    right: bool, reject: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = {i: torch.randn(1, 64, 2, 64, dtype=torch.complex64) for i in range(1, 12)}
    state = SimpleNamespace(local_tensors=local)
    order = range(12, 1, -1) if right else range(11)
    seen = []

    def attempt(sites: list[torch.Tensor], *, right: bool):
        seen.append((len(sites), right))
        return None if reject else (tuple(sites), torch.eye(64).unsqueeze(0))

    monkeypatch.setattr(sweep, "try_canonical_chain", attempt)
    steps = sweep._steps(state, order, True)
    assert next(steps) == (order[0], None, 0)
    assert not seen
    remaining = list(steps)
    assert seen == [(8, right), (2, right)]
    assert [w for w, _, _ in remaining] == (
        list(order[1:]) if reject else [order[8], order[-1]]
    )
    assert all((ready is None) == reject for _, ready, _ in remaining)


def test_single_infinite_entry_rejects_otherwise_full_rank_chain() -> None:
    first = torch.randn(1, 8, 2, 8, dtype=torch.complex64)
    first[0, 0, 0, 0] = float("inf")
    second = torch.randn_like(first)
    assert chain._factor_chain([first, second], right=False) is None
