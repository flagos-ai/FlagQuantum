"""Exercise bridge dispatch and lifetime without importing GPU extensions."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from benchmarks.mps_flagcx_bridge import FlagCXBridge
from flagquantum.runtime.executors.mps import transport

pytestmark = pytest.mark.unit


@torch.no_grad()
def test_dispatch_flagcx_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    fx = Mock()
    stream = SimpleNamespace(cuda_stream=33)
    fx.adaptor_stream_copy.return_value = 42
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(transport.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(transport.dist, "Work", Mock())
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    transport.reset_mps_p2p_stats()
    local = Mock()
    route = transport._LocalExchange(frozenset({0}), local.submit, local.finish)
    bridge = FlagCXBridge(fx, 19, 2, 0, torch.device("cpu"))
    data = torch.ones(16, dtype=torch.complex64)
    with pytest.raises(ValueError):
        bridge.attach(route._replace(peers=frozenset({2})))
    for invalid in (data.conj(), data.real, data[::2], data[:0], data.repeat(513)):
        with pytest.raises(ValueError):
            bridge.submit(invalid, 2, False)
    with transport.stream_ordered_mps_p2p(local_exchange=bridge.attach(route)):
        for peer, op in (
            (0, transport.dist.isend),
            (2, transport.dist.isend),
            (2, transport.dist.irecv),
        ):
            item = SimpleNamespace(peer=peer, op=op, tensor=data)
            assert transport._enqueue_planned([item], "bridge")
        assert len(bridge.pending) == 2
    assert not bridge.pending
    assert bridge.counters == [1, 128, 1, 128]
    local.submit.assert_called_once_with(data, 0, False)
    local.finish.assert_called_once()
    assert transport.mps_p2p_stats()["local_exchange_count"] == 1
    assert transport.mps_p2p_stats()["remote_exchange_count"] == 2
    bridge.close()
    bridge.close()
    assert fx.method_calls == [
        call.adaptor_stream_copy(stream),
        call.flagcxSend(data.data_ptr(), 128, 1, 1, 19, 42),
        call.flagcxRecv(data.data_ptr(), 128, 1, 1, 19, 42),
        call.sync_stream(42),
        call.adaptor_stream_free(42),
        call.flagcxCommDestroy(19),
    ]
    with pytest.raises(ValueError):
        bridge.submit(data, 2, True)


@pytest.mark.parametrize("rank", range(4))
def test_bridge_consensus(monkeypatch: pytest.MonkeyPatch, rank: int) -> None:
    from benchmarks import mps_flagcx_bridge as module

    monkeypatch.setattr(module.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(module.dist, "get_rank", lambda: rank)
    fx = Mock()
    uid = bytes(range(256))
    fx.flagcxGetUniqueId.return_value.internal = uid
    gather = Mock(side_effect=[["", uid.hex(), "", ""], [True] * 4])
    monkeypatch.setattr(module, "all_gather_json", gather)
    monkeypatch.setattr(FlagCXBridge, "probe", lambda self: True)
    link = module.open_bridge(fx, 2, torch.device("cpu"))
    assert gather.call_args_list == [call(uid.hex() if rank == 1 else ""), call(True)]
    if rank in (1, 2):
        assert link is not None and link.peer == 3 - rank
        fx.flagcxCommInitRank.assert_called_once_with(
            2, fx.unique_id_from_bytes.return_value, rank - 1
        )
        link.close()
        fx.flagcxCommDestroy.assert_called_once()
    else:
        assert link is None
        fx.flagcxCommInitRank.assert_not_called()


def test_reject_failed_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks import mps_flagcx_bridge as module

    fx = Mock()
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(module.dist, "get_rank", lambda: 2)
    monkeypatch.setattr(
        module,
        "all_gather_json",
        Mock(side_effect=[["", "ff" * 256, "", ""], [True, False, True, True]]),
    )
    monkeypatch.setattr(FlagCXBridge, "probe", lambda self: True)
    with pytest.raises(RuntimeError, match="probe failed"):
        module.open_bridge(fx, 2, torch.device("cpu"))
    fx.flagcxCommDestroy.assert_called_once()


def test_remote_only_preserves_receive_stream_and_excludes_local_peers() -> None:
    route = transport._LocalExchange(frozenset({0}), Mock(), Mock(), Mock())
    bridge = FlagCXBridge(Mock(), 19, 2, 0, torch.device("cpu"))
    remote = bridge.remote_only(route)
    assert remote.peers == remote.remote_peers == frozenset({2})
    assert remote.receive_stream is route.receive_stream
    assert remote.submit == bridge.submit
    assert remote.finish == bridge.finish


@pytest.mark.parametrize("endpoint", [False, True])
def test_bridge_write_routes(endpoint):
    from benchmarks.mps_bridge_modes import bridge_order, select_exchange

    route = transport._LocalExchange(frozenset({0}), Mock(), Mock())
    bridge = FlagCXBridge(Mock(), 19, 2, 0, torch.device("cpu")) if endpoint else None
    expected = (
        "overlap",
        "hybrid",
        "flagcx",
        "remote_only",
        "write",
        "write_flagcx",
        "deferred_flagcx",
        "deferred",
    )
    assert bridge_order(True) == expected + expected[::-1]
    assert bridge_order(False) == expected[:4] + expected[:4][::-1]
    for mode in bridge_order(True):
        if bridge:
            bridge.counters = [1, 8, 1, 8]
        exchange = select_exchange(mode, route, bridge)
        if bridge:
            assert bridge.counters == [0, 0, 0, 0]
        remote = endpoint and mode in (
            "flagcx",
            "remote_only",
            "write_flagcx",
            "deferred_flagcx",
        )
        local = mode not in ("overlap", "remote_only")
        peers = ({0} if local else set()) | ({2} if remote else set())
        if not peers:
            assert exchange is None
        else:
            assert exchange.peers == peers
            assert exchange.remote_peers == ({2} if remote else set())
