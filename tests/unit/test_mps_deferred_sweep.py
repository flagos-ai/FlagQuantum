"""Collective acceptance, recovery and graph lifetime of deferred sweeps."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.mps import canonicalization as sweep
from flagquantum.runtime.executors.mps.exchange import ForwardExchange
from flagquantum.simulation.mps import canonical_chain as chain

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("reject", ["none", "local", "peer", "mixed", "expanded"])
@torch.no_grad()
def test_collective_decision(
    right: bool, reject: str, pipeline: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("CHAIN_GRAPHS", "FAST_SWEEP", "DEFERRED_SWEEP"):
        monkeypatch.setenv("FQ_MPS_" + key, "1")
    monkeypatch.setattr(sweep, "chain_enabled", lambda site: True)
    monkeypatch.setenv("FQ_MPS_POLAR_SWEEP", str(int(pipeline)))
    monkeypatch.setenv("FQ_MPS_POLAR_PIPELINE", str(int(pipeline)))
    rank, center = (1, 0) if right else (0, 2)
    order = [2, 1] if right else [0, 1]
    original = {i: torch.randn(1, 64, 2, 64, dtype=torch.complex64) for i in order}
    state = SimpleNamespace(
        rank=rank,
        world_size=2,
        n_qubits=3,
        bsz=1,
        local_tensors=original.copy(),
        owner=lambda w: 1 - rank if w == center else rank,
    )
    seen = []

    def solve(
        sites: list[torch.Tensor],
        *,
        right: bool,
        checks: list[torch.Tensor] | None,
        polar: bool,
    ):
        assert all(sites[i] is original[w] for i, w in enumerate(order))
        assert polar is pipeline
        seen.append(checks is not None)
        if checks is not None:
            checks.append(torch.tensor(reject != "local"))
        marker = (
            0.0 if checks is not None and reject in ("local", "peer", "mixed") else 1.0
        )
        return tuple(torch.full_like(site, marker) for site in sites), torch.eye(
            64, dtype=torch.complex64
        ).unsqueeze(0)

    monkeypatch.setattr(sweep, "try_canonical_chain", solve)
    monkeypatch.setattr(sweep, "_send_tensor_p2p", lambda *a, **kw: None)
    calls = []

    def gather(row: torch.Tensor) -> torch.Tensor:
        calls.append(row)
        table = row.repeat(2, 1)
        if len(calls) == 1 and reject == "peer":
            table[1 - rank, 3:4].view(torch.float64).fill_(-1)
        if reject == "mixed":
            table[1 - rank, 0].neg_()
        return table

    phases: list[str] = []

    def run() -> sweep.MPSCanonicalizationMetrics:
        return sweep.canonicalize_rank_owned_mps(
            state,
            center=center,
            inward=True,
            plan=ForwardExchange(),
            gather_metrics=gather,
            phase_observer=phases.append,
            expanded_controls=pipeline or reject == "expanded",
        )

    if reject == "mixed":
        with pytest.raises(RuntimeError, match="Inconsistent deferred"):
            run()
        return
    result = run()
    attempts = 1 if reject in ("none", "expanded") else 2
    expected = (
        [False] if reject == "expanded" and not pipeline else [True, False][:attempts]
    )
    assert seen == expected and len(calls) == attempts
    assert phases == ["sweep"]
    assert result.messages_by_rank == (2 * attempts,) * 2
    assert result.bytes_by_rank == ((64 * 64 * 8 + 40) * attempts,) * 2
    assert all(torch.all(x == 1) for x in state.local_tensors.values())


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_replay_keeps_private_decisions(
    right: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    for flag in ("FAST_SWEEP", "CHAIN_GRAPHS", "SHARD_STREAMS"):
        monkeypatch.setenv("FQ_MPS_" + flag, "1")
    monkeypatch.setattr(chain, "_cache", chain._ChainCache())
    xs = [
        torch.randn(1, 64, 2, 64, device="cuda", dtype=torch.complex64) / 12
        for _ in range(3)
    ]
    checks: list[torch.Tensor] = []
    a = chain.try_canonical_chain(xs, right=right, checks=checks)
    assert a is not None
    before = a[1].clone()
    failed = chain.try_canonical_chain([xs[0] * 0, *xs[1:]], right=right, checks=checks)
    b = chain.try_canonical_chain([x * 2 for x in xs], right=right, checks=checks)
    assert failed is not None and b is not None
    assert torch.stack(checks).tolist() == [True, False, True]
    assert not failed[1].count_nonzero()
    torch.testing.assert_close(a[1], before)
    assert chain.try_canonical_chain([xs[0] * 0, *xs[1:]], right=right) is None


@pytest.mark.parametrize("expanded", [True, False])
@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("polar", [True, False])
def test_polar_sweep_requires_exact_fast_path(
    monkeypatch: pytest.MonkeyPatch, expanded: bool, fast: bool, polar: bool
) -> None:
    for key, enabled in (
        ("CHAIN_GRAPHS", True),
        ("FAST_SWEEP", fast),
        ("POLAR_SWEEP", polar),
        ("DEFERRED_SWEEP", True),
    ):
        monkeypatch.setenv("FQ_MPS_" + key, str(int(enabled)))
    monkeypatch.setattr(sweep, "chain_enabled", lambda site: True)
    state = SimpleNamespace(world_size=2, local_tensors={0: torch.empty(1)})
    calls = []

    def once(state, **kwargs):
        calls.append((kwargs["polar"], kwargs["checks"] is not None))
        return SimpleNamespace(residual=0.0)

    monkeypatch.setattr(sweep, "_canonicalize_once", once)
    sweep.canonicalize_rank_owned_mps(
        state, inward=True, plan=ForwardExchange(), expanded_controls=expanded
    )
    assert calls == [(expanded and fast and polar, fast and not expanded)]


@pytest.mark.parametrize("right", [True, False])
@pytest.mark.parametrize("rejected", [True, False])
@torch.no_grad()
def test_early_transfer_order_and_retry(
    right: bool, rejected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    for flag in (
        "FAST_SWEEP",
        "CHAIN_GRAPHS",
        "NARROW_SWEEP",
        "EARLY_TRANSFER",
        "DEFERRED_SWEEP",
        "POLAR_SWEEP",
        "POLAR_PIPELINE",
    ):
        monkeypatch.setenv("FQ_MPS_" + flag, "1")
    monkeypatch.setattr(sweep, "chain_enabled", lambda t: True)
    rank, center = (1, 0) if right else (0, 2)
    original = {
        q: torch.randn(1, 32, 2, 32, dtype=torch.complex64)
        for q in range(3)
        if q != center
    }
    state = SimpleNamespace(
        rank=rank,
        world_size=2,
        n_qubits=3,
        bsz=1,
        local_tensors=original.copy(),
        owner=lambda w: 1 - rank if w == center else rank,
    )
    events: list[str] = []
    transfer = torch.eye(32, dtype=torch.complex64).unsqueeze(0)
    canonical = tuple(torch.ones_like(t) for t in original.values())

    def finish():
        events.append("finish")
        return canonical, torch.tensor(not rejected)

    def begin(sites, **kwargs):
        assert kwargs["right"] == right
        events.append("prefix")
        return SimpleNamespace(transfer=transfer, finish=finish)

    def retry(sites, **kwargs):
        assert kwargs["checks"] is None
        assert all(state.local_tensors[q] is t for q, t in original.items())
        events.append("retry")
        return canonical, transfer

    monkeypatch.setattr(sweep, "try_early_transfer", begin)
    monkeypatch.setattr(sweep, "try_canonical_chain", retry)
    monkeypatch.setattr(
        sweep, "_send_tensor_p2p", lambda *a, **kw: events.append("send")
    )
    sweep.canonicalize_rank_owned_mps(
        state,
        center=center,
        inward=True,
        plan=ForwardExchange(),
        gather_metrics=lambda row: row.repeat(2, 1),
        expanded_controls=True,
    )
    assert events == ["prefix", "send", "finish"] + (
        ["retry", "send"] if rejected else []
    )
    assert all(torch.all(t == 1) for t in state.local_tensors.values())


@pytest.mark.parametrize("right", [True, False])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_early_transfer_replay(right: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.mps import early_transfer as early

    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setattr(early, "_cache", early._Cache())
    sites = [
        torch.randn(1, 32, 2, 32, dtype=torch.complex64, device="cuda") / 8
        for _ in range(5)
    ]
    expected = chain._prefix_chain(sites, right=right, polar=True)
    assert expected.valid
    first = early.try_early_transfer(sites, right=right)
    assert first is not None
    result, valid = first.finish()
    for value in (0.0, float("nan")):
        bad = early.try_early_transfer(
            [torch.full_like(sites[0], value), *sites[1:]], right=right
        )
        assert bad is not None
        assert not bad.transfer.any()
        assert not bad.finish()[1]
    assert valid and early.early_replays() == 3
    torch.testing.assert_close(torch.cat(result), expected.sites)
    torch.testing.assert_close(first.transfer, expected.transfer)


@pytest.mark.parametrize(
    "fast,expanded,polar,expected",
    [
        (False, False, False, False),
        (True, False, False, True),
        (True, True, False, False),
        (True, True, True, True),
    ],
)
@torch.no_grad()
def test_single_rank_chain_policy(
    fast: bool,
    expanded: bool,
    polar: bool,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sweep, "chain_enabled", lambda site: True)
    monkeypatch.setattr(sweep, "fast_sweep_enabled", lambda: fast)
    monkeypatch.setenv("FQ_MPS_POLAR_SWEEP", str(int(polar)))
    calls = []
    steps = sweep._steps

    def observe(state, wires, enabled, checks, use_polar):
        calls.append((enabled, checks, use_polar))
        return steps(state, wires, enabled, checks, use_polar)

    monkeypatch.setattr(sweep, "_steps", observe)
    site = torch.tensor([1, 0], dtype=torch.complex64).reshape(1, 1, 2, 1)
    state = SimpleNamespace(
        world_size=1,
        rank=0,
        bsz=1,
        n_qubits=3,
        owner=lambda wire: 0,
        local_tensors={i: site.clone() for i in range(3)},
    )
    result = sweep.canonicalize_rank_owned_mps(
        state, center=1, inward=True, local_only=True, expanded_controls=expanded
    )
    assert calls == [(expected, None, polar)] * 2
    assert result.state_norms == (1.0,)
    assert result.residual == 0.0
