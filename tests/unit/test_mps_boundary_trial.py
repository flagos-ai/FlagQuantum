"""Boundary forecasts must survive a direction-sensitive check and collective vote."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.mps import canonicalization as sweep
from flagquantum.runtime.executors.mps.exchange import ForwardExchange
from flagquantum.simulation.mps import canonical_chain as chain
from flagquantum.simulation.mps.boundary_trial import predict_transfer, verify_transfer

pytestmark = pytest.mark.unit


def identity_site():
    x = torch.zeros(1, 32, 2, 32, dtype=torch.complex64)
    x[0, :, 0] = torch.eye(32)
    return x


@pytest.mark.parametrize("right", [False, True])
def test_window(right):
    x = identity_site()
    result = predict_transfer([x] * 12, right=right)
    torch.testing.assert_close(result, x[:, :, 0] / (1 if right else 32**0.5))
    for bad in (0.0, float("nan")):
        assert not predict_transfer([x * bad], right=right).count_nonzero()


@pytest.mark.parametrize("right", [False, True])
def test_direction_guard(right):
    x = torch.tensor([[[1, 0.25j], [0, 1e-10]]], dtype=torch.complex64)
    if right:
        x = x.mT
    ok, scale = verify_transfer(x * 1.0002, x, right=right)
    assert ok and scale.item() == pytest.approx(1.0002)
    weak = x.clone()
    weak[0, 1, 1] *= 2
    assert torch.linalg.vector_norm(weak - x) < 1e-7
    for bad in (weak, x * 0, x * float("nan"), x.flip(-1), x * 1.01, -x):
        ok, scale = verify_transfer(x, bad, right=right)
        assert not ok and scale.item() == 1


@pytest.mark.parametrize("mixed", [False, True])
def test_send_order_and_collective(monkeypatch, mixed):
    for name in (
        "FAST_SWEEP",
        "POLAR_SWEEP",
        "POLAR_PIPELINE",
        "DEFERRED_SWEEP",
        "BOUNDARY_TRIAL",
        "NARROW_SWEEP",
        "LONG_SWEEP",
        "LONG_POLAR",
        "CHAIN_GRAPHS",
    ):
        monkeypatch.setenv("FQ_MPS_" + name, "1")
    state = SimpleNamespace(
        rank=1,
        world_size=3,
        n_qubits=15,
        bsz=1,
        local_tensors={i: identity_site() for i in range(1, 14)},
        owner=lambda w: 0 if w == 0 else 2 if w == 14 else 1,
    )
    shape = (1, 32, 32, 1)
    plan = ForwardExchange(left_sweep={0: shape, 13: shape})
    assert sweep._send_trial(state, 1, 12, 14, plan) is None
    assert sweep._send_trial(state, 1, 13, 14, ForwardExchange()) is None
    events = []

    def recv(*args, **kwargs):
        events.append("recv")
        return (identity_site()[:, :, 0] * (1.0001 / 32**0.5)).unsqueeze(-1)

    def solve(sites, *, right, polar, checks):
        ok, qs, r = chain._prefix_chain(sites, right=right, polar=polar)
        assert ok
        checks.append(ok)
        return qs.split(1), r

    def gather(row):
        table = row.repeat(3, 1)
        table[0, 4] = 0
        table[2, 4:].view(torch.float64).fill_(1)
        if mixed:
            table[0, 1].neg_()
        return table

    monkeypatch.setattr(sweep, "chain_enabled", lambda x: True)
    monkeypatch.setattr(sweep, "try_canonical_chain", solve)
    monkeypatch.setattr(sweep, "_recv_tensor_p2p", recv)
    monkeypatch.setattr(
        sweep, "_send_tensor_p2p", lambda *a, **kw: events.append("send")
    )

    def run():
        return sweep.canonicalize_rank_owned_mps(
            state,
            center=14,
            inward=True,
            plan=plan,
            gather_metrics=gather,
            expanded_controls=True,
        )

    if mixed:
        with pytest.raises(RuntimeError, match="Inconsistent MPS boundary"):
            run()
    else:
        result = run()
        assert result.state_norms[0] == pytest.approx(1.0001**2)
        assert result.bytes_by_rank[1] == 2 * 8192 + 40
        assert result.messages_by_rank[1] == 3
    assert events == ["send", "recv"]
