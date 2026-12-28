"""Contracts for CUDA IPC accounting in the full-forward benchmark."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from benchmarks import mps_cuda_ipc_full_forward as benchmark
from flagquantum.runtime.executors.mps.cuda_ipc_p2p import (
    CUDA_IPC_TENSOR_PRIMITIVE,
    CudaIpcMPSTensorTransport,
)
from flagquantum.runtime.executors.mps.deferred_nccl_p2p import (
    DEFERRED_NCCL_TENSOR_PRIMITIVE,
)
from flagquantum.runtime.executors.mps.p2p_transport import (
    TORCH_DISTRIBUTED_P2P,
    TORCH_DISTRIBUTED_P2P_PRIMITIVE,
)

pytestmark = pytest.mark.unit


class _DummyLink:
    def send(
        self,
        tensor: torch.Tensor,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        del tensor, timeout_seconds

    def receive(
        self,
        *,
        device: torch.device | str,
        timeout_seconds: float | None = None,
    ) -> torch.Tensor:
        del device, timeout_seconds
        return torch.zeros((1,), dtype=torch.complex64)


def _accounting(
    *,
    rank: int = 0,
    boundary_messages: int = 0,
    rebalance_messages: int = 0,
    canonicalization_messages: tuple[int, ...] = (3,),
    boundary_bytes: int = 0,
    rebalance_bytes: int = 0,
    canonicalization_bytes: tuple[int, ...] = (40,),
    primitive: str = TORCH_DISTRIBUTED_P2P_PRIMITIVE,
) -> dict[str, Any]:
    local_messages = (
        canonicalization_messages[rank] if rank < len(canonicalization_messages) else 0
    )
    local_bytes = (
        canonicalization_bytes[rank] if rank < len(canonicalization_bytes) else 0
    )
    return {
        "rank": rank,
        "boundary_messages": boundary_messages,
        "boundary_bytes": boundary_bytes,
        "rebalance_messages": rebalance_messages,
        "rebalance_bytes": rebalance_bytes,
        "canonicalization_messages_by_rank": canonicalization_messages,
        "canonicalization_bytes_by_rank": canonicalization_bytes,
        "communication_messages": boundary_messages
        + rebalance_messages
        + local_messages,
        "communication_bytes": boundary_bytes + rebalance_bytes + local_bytes,
        "communication_primitive": primitive,
    }


def _transport_stats(**overrides: int) -> dict[str, int]:
    stats = {
        "cuda_ipc_messages_sent": 0,
        "cuda_ipc_messages_received": 0,
        "cuda_ipc_bytes_sent": 0,
        "cuda_ipc_bytes_received": 0,
        "fallback_messages_sent": 0,
        "fallback_messages_received": 0,
        "fallback_bytes_sent": 0,
        "fallback_bytes_received": 0,
        "drain_count": 1,
    }
    stats.update(overrides)
    return stats


def _link_stats(
    peer: int,
    *,
    sent: int = 0,
    received: int = 0,
    bytes_sent: int = 0,
    bytes_received: int = 0,
    maximum_message_bytes: int = 0,
) -> dict[int, dict[str, int]]:
    return {
        peer: {
            "logical_messages_sent": sent,
            "logical_messages_received": received,
            "payload_bytes_sent": bytes_sent,
            "payload_bytes_received": bytes_received,
            "chunks_sent": sent,
            "chunks_received": received,
            "maximum_message_bytes": maximum_message_bytes,
        }
    }


def _assert_accounting(
    *,
    mode: str = "cuda_ipc",
    rank: int = 0,
    accounting: dict[str, Any] | None = None,
    peer_ranks: tuple[int, ...] = (1,),
    stats: dict[str, int] | None = None,
    cumulative: dict[str, int] | None = None,
    links: dict[int, dict[str, int]] | None = None,
    single_host: bool = True,
    expected_ipc_peers: tuple[int, ...] = (1,),
    cross_host_neighbors: tuple[int, ...] = (),
    fallback_primitive: str = TORCH_DISTRIBUTED_P2P_PRIMITIVE,
) -> None:
    benchmark._assert_transport_accounting(
        mode=mode,
        rank=rank,
        result_accounting=accounting or _accounting(rank=rank),
        transport_peer_ranks=peer_ranks,
        transport_stats=stats,
        transport_cumulative=cumulative,
        link_stats=links if links is not None else {},
        single_host=single_host,
        expected_ipc_peers=expected_ipc_peers,
        cross_host_neighbors=cross_host_neighbors,
        fallback_primitive=fallback_primitive,
    )


def test_single_host_cuda_ipc_accounting_accepts_exact_partition() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_messages_received=1,
        cuda_ipc_bytes_sent=256,
        cuda_ipc_bytes_received=256,
    )
    _assert_accounting(
        accounting=_accounting(
            boundary_messages=2,
            boundary_bytes=512,
            primitive=CUDA_IPC_TENSOR_PRIMITIVE,
        ),
        stats=stats,
        cumulative=stats,
        links=_link_stats(
            1,
            sent=1,
            received=1,
            bytes_sent=256,
            bytes_received=256,
        ),
    )


def test_default_planned_nccl_route_accepts_only_torch_distributed() -> None:
    _assert_accounting(
        mode="default",
        accounting=_accounting(
            boundary_messages=2,
            boundary_bytes=512,
            primitive=TORCH_DISTRIBUTED_P2P_PRIMITIVE,
        ),
        peer_ranks=(),
    )


def test_default_planned_nccl_rejects_cuda_ipc_transport_metadata() -> None:
    with pytest.raises(RuntimeError, match="unexpectedly carried a CUDA IPC"):
        _assert_accounting(
            mode="default",
            accounting=_accounting(
                primitive=TORCH_DISTRIBUTED_P2P_PRIMITIVE,
            ),
            peer_ranks=(1,),
        )


def test_timed_default_route_ignores_candidate_ipc_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(benchmark.dist, "barrier", lambda: None)
    monkeypatch.setattr(benchmark.dist, "all_reduce", lambda value, op: None)
    monkeypatch.setattr(benchmark.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        benchmark.torch.cuda,
        "reset_peak_memory_stats",
        lambda device: None,
    )
    monkeypatch.setattr(
        benchmark.torch.cuda,
        "max_memory_allocated",
        lambda device: 0,
    )
    monkeypatch.setattr(benchmark, "_link_stats", lambda session: {})
    monkeypatch.setattr(benchmark, "_exchange_stats", lambda session: {})
    monkeypatch.setattr(
        benchmark,
        "_run_forward",
        lambda *args, **kwargs: SimpleNamespace(rank_tensor_bytes=()),
    )
    monkeypatch.setattr(
        benchmark,
        "_result_accounting",
        lambda result: _accounting(
            primitive=TORCH_DISTRIBUTED_P2P_PRIMITIVE,
        ),
    )
    moments = iter((1.0, 1.5))
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(moments))
    candidate = CudaIpcMPSTensorTransport({1: _DummyLink()})

    record = benchmark._timed_forward(
        object(),
        mode="default",
        case=benchmark.CASE_BY_ALIAS["ghz-64"],
        rank=0,
        device=torch.device("cpu"),
        session=SimpleNamespace(),
        candidate_transport=candidate,
        single_host=True,
        expected_ipc_peers=(1,),
        cross_host_neighbors=(),
    )

    assert record["rank_seconds"] == pytest.approx(0.5)
    assert record["transport_stats"] is None


def test_boundary_rank_accepts_ipc_and_cross_host_fallback() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=256,
        fallback_messages_sent=1,
        fallback_bytes_sent=256,
    )
    _assert_accounting(
        rank=7,
        accounting=_accounting(
            rank=7,
            boundary_messages=2,
            boundary_bytes=512,
            canonicalization_messages=(3,) * 8,
            canonicalization_bytes=(40,) * 8,
            primitive=(
                f"{CUDA_IPC_TENSOR_PRIMITIVE}+" f"{TORCH_DISTRIBUTED_P2P_PRIMITIVE}"
            ),
        ),
        peer_ranks=tuple(range(7)),
        stats=stats,
        cumulative=stats,
        links=_link_stats(6, sent=1, bytes_sent=256),
        single_host=False,
        expected_ipc_peers=tuple(range(7)),
        cross_host_neighbors=(8,),
    )


def test_boundary_rank_accepts_deferred_nccl_fallback_primitive() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=256,
        fallback_messages_sent=1,
        fallback_bytes_sent=256,
    )
    _assert_accounting(
        rank=7,
        accounting=_accounting(
            rank=7,
            boundary_messages=2,
            boundary_bytes=512,
            canonicalization_messages=(3,) * 8,
            canonicalization_bytes=(40,) * 8,
            primitive=(f"{CUDA_IPC_TENSOR_PRIMITIVE}+{DEFERRED_NCCL_TENSOR_PRIMITIVE}"),
        ),
        peer_ranks=tuple(range(7)),
        stats=stats,
        cumulative=stats,
        links=_link_stats(6, sent=1, bytes_sent=256),
        single_host=False,
        expected_ipc_peers=tuple(range(7)),
        cross_host_neighbors=(8,),
        fallback_primitive=DEFERRED_NCCL_TENSOR_PRIMITIVE,
    )


def test_deferred_fallback_primitive_requires_explicit_opt_in() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=256,
        fallback_messages_sent=1,
        fallback_bytes_sent=256,
    )
    with pytest.raises(RuntimeError, match="reported primitive"):
        _assert_accounting(
            rank=7,
            accounting=_accounting(
                rank=7,
                boundary_messages=2,
                boundary_bytes=512,
                canonicalization_messages=(3,) * 8,
                canonicalization_bytes=(40,) * 8,
                primitive=(
                    f"{CUDA_IPC_TENSOR_PRIMITIVE}+{DEFERRED_NCCL_TENSOR_PRIMITIVE}"
                ),
            ),
            peer_ranks=tuple(range(7)),
            stats=stats,
            cumulative=stats,
            links=_link_stats(6, sent=1, bytes_sent=256),
            single_host=False,
            expected_ipc_peers=tuple(range(7)),
            cross_host_neighbors=(8,),
        )


def test_interior_rank_rejects_unexpected_fallback() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=200,
        fallback_messages_sent=1,
        fallback_bytes_sent=200,
    )
    with pytest.raises(RuntimeError, match="interior rank used fallback"):
        _assert_accounting(
            rank=3,
            accounting=_accounting(
                rank=3,
                boundary_messages=2,
                boundary_bytes=400,
                canonicalization_messages=(3,) * 8,
                canonicalization_bytes=(40,) * 8,
                primitive=(
                    f"{CUDA_IPC_TENSOR_PRIMITIVE}+" f"{TORCH_DISTRIBUTED_P2P_PRIMITIVE}"
                ),
            ),
            peer_ranks=(0, 1, 2, 4, 5, 6, 7),
            stats=stats,
            cumulative=stats,
            links=_link_stats(2, sent=1, bytes_sent=200),
            single_host=False,
            expected_ipc_peers=(0, 1, 2, 4, 5, 6, 7),
        )


def test_boundary_rank_must_retain_cross_host_fallback() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=128,
    )
    with pytest.raises(RuntimeError, match="did not retain cross-host NCCL"):
        _assert_accounting(
            rank=7,
            accounting=_accounting(
                rank=7,
                boundary_messages=1,
                boundary_bytes=128,
                canonicalization_messages=(3,) * 8,
                canonicalization_bytes=(40,) * 8,
                primitive=CUDA_IPC_TENSOR_PRIMITIVE,
            ),
            peer_ranks=tuple(range(7)),
            stats=stats,
            cumulative=stats,
            links=_link_stats(6, sent=1, bytes_sent=128),
            single_host=False,
            expected_ipc_peers=tuple(range(7)),
            cross_host_neighbors=(8,),
        )


def test_ipc_peer_set_must_match_same_host_ranks() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=128,
    )
    with pytest.raises(RuntimeError, match="peers differ from same-host ranks"):
        _assert_accounting(
            accounting=_accounting(
                boundary_messages=1,
                boundary_bytes=128,
                primitive=CUDA_IPC_TENSOR_PRIMITIVE,
            ),
            peer_ranks=(1,),
            stats=stats,
            cumulative=stats,
            links=_link_stats(1, sent=1, bytes_sent=128),
            single_host=False,
            expected_ipc_peers=(1, 2),
        )


def test_forward_must_drain_transport_exactly_once() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=128,
        drain_count=0,
    )
    with pytest.raises(RuntimeError, match="did not drain its transport exactly once"):
        _assert_accounting(
            accounting=_accounting(
                boundary_messages=1,
                boundary_bytes=128,
                primitive=CUDA_IPC_TENSOR_PRIMITIVE,
            ),
            stats=stats,
            cumulative=stats,
            links=_link_stats(1, sent=1, bytes_sent=128),
        )


@pytest.mark.parametrize(
    ("link", "expected_message"),
    [
        (
            _link_stats(1, sent=1, bytes_received=256, bytes_sent=256),
            "link evidence diverges",
        ),
        (
            _link_stats(1, sent=1, received=1, bytes_sent=255, bytes_received=256),
            "link evidence diverges",
        ),
    ],
)
def test_link_evidence_must_match_transport_statistics(
    link: dict[int, dict[str, int]],
    expected_message: str,
) -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_messages_received=1,
        cuda_ipc_bytes_sent=256,
        cuda_ipc_bytes_received=256,
    )
    with pytest.raises(RuntimeError, match=expected_message):
        _assert_accounting(
            accounting=_accounting(
                boundary_messages=2,
                boundary_bytes=512,
                primitive=CUDA_IPC_TENSOR_PRIMITIVE,
            ),
            stats=stats,
            cumulative=stats,
            links=link,
        )


@pytest.mark.parametrize(
    ("expected_messages", "expected_bytes", "message"),
    [
        (3, 384, "messages do not partition"),
        (2, 512, "bytes do not partition"),
    ],
)
def test_ipc_and_fallback_must_partition_forward_accounting(
    expected_messages: int,
    expected_bytes: int,
    message: str,
) -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=128,
        fallback_messages_sent=1,
        fallback_bytes_sent=128,
    )
    with pytest.raises(RuntimeError, match=message):
        _assert_accounting(
            accounting=_accounting(
                boundary_messages=expected_messages,
                boundary_bytes=expected_bytes,
                primitive=(
                    f"{CUDA_IPC_TENSOR_PRIMITIVE}+" f"{TORCH_DISTRIBUTED_P2P_PRIMITIVE}"
                ),
            ),
            stats=stats,
            cumulative=stats,
            links=_link_stats(1, sent=1, bytes_sent=128),
            single_host=False,
            cross_host_neighbors=(2,),
        )


def test_single_host_route_rejects_fallback_traffic() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=128,
        fallback_messages_sent=1,
        fallback_bytes_sent=128,
    )
    with pytest.raises(RuntimeError, match="single-host forward left fallback"):
        _assert_accounting(
            accounting=_accounting(
                boundary_messages=2,
                boundary_bytes=256,
                primitive=(
                    f"{CUDA_IPC_TENSOR_PRIMITIVE}+" f"{TORCH_DISTRIBUTED_P2P_PRIMITIVE}"
                ),
            ),
            stats=stats,
            cumulative=stats,
            links=_link_stats(1, sent=1, bytes_sent=128),
        )


def test_reported_primitive_must_match_cumulative_transport_usage() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=128,
        fallback_messages_sent=1,
        fallback_bytes_sent=128,
    )
    with pytest.raises(RuntimeError, match="reported primitive"):
        _assert_accounting(
            accounting=_accounting(
                boundary_messages=2,
                boundary_bytes=256,
                primitive=CUDA_IPC_TENSOR_PRIMITIVE,
            ),
            stats=stats,
            cumulative=stats,
            links=_link_stats(1, sent=1, bytes_sent=128),
            single_host=False,
            cross_host_neighbors=(2,),
        )


def test_candidate_without_same_host_peers_uses_fallback_only() -> None:
    _assert_accounting(
        accounting=_accounting(
            boundary_messages=1,
            boundary_bytes=128,
            primitive=TORCH_DISTRIBUTED_P2P_PRIMITIVE,
        ),
        peer_ranks=(),
        stats=None,
        cumulative=None,
        links={},
        single_host=False,
        expected_ipc_peers=(),
        cross_host_neighbors=(1,),
    )


def test_candidate_with_same_host_peers_requires_transport_statistics() -> None:
    with pytest.raises(RuntimeError, match="expected CUDA IPC accounting"):
        _assert_accounting(
            accounting=_accounting(
                boundary_messages=1,
                boundary_bytes=128,
                primitive=CUDA_IPC_TENSOR_PRIMITIVE,
            ),
            stats=None,
            cumulative=None,
            links=_link_stats(1, sent=1, bytes_sent=128),
        )


def test_transport_statistics_fields_are_checked_exactly() -> None:
    stats = _transport_stats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_bytes_sent=128,
    )
    incomplete = dict(stats)
    incomplete.pop("fallback_bytes_received")
    with pytest.raises(RuntimeError, match="statistics fields changed"):
        _assert_accounting(
            accounting=_accounting(
                boundary_messages=1,
                boundary_bytes=128,
                primitive=CUDA_IPC_TENSOR_PRIMITIVE,
            ),
            stats=incomplete,
            cumulative=stats,
            links=_link_stats(1, sent=1, bytes_sent=128),
        )


@pytest.mark.parametrize(
    ("cumulative", "expected"),
    [
        (_transport_stats(drain_count=0), "no_point_to_point_transfer"),
        (_transport_stats(cuda_ipc_messages_sent=1), CUDA_IPC_TENSOR_PRIMITIVE),
        (
            _transport_stats(fallback_messages_sent=1),
            TORCH_DISTRIBUTED_P2P_PRIMITIVE,
        ),
        (
            _transport_stats(
                cuda_ipc_messages_sent=1,
                fallback_messages_sent=1,
            ),
            (f"{CUDA_IPC_TENSOR_PRIMITIVE}+" f"{TORCH_DISTRIBUTED_P2P_PRIMITIVE}"),
        ),
    ],
)
def test_candidate_primitive_is_derived_from_actual_usage(
    cumulative: dict[str, int],
    expected: str,
) -> None:
    assert benchmark._expected_candidate_primitive(cumulative) == expected


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rank": 1}, "reports rank 1, expected 0"),
        ({"canonicalization_messages": ()}, "omitted the local canonicalization"),
        (
            {"canonicalization_messages": (2,)},
            "fewer transport messages than its own collective overhead",
        ),
        (
            {"canonicalization_bytes": (39,)},
            "fewer transport messages than its own collective overhead",
        ),
    ],
)
def test_forward_accounting_rejects_missing_or_negative_transport_totals(
    overrides: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(RuntimeError, match=message):
        benchmark._expected_transport_accounting(_accounting(**overrides), 0)


@pytest.mark.parametrize(
    "field",
    [
        "cuda_ipc_messages_sent",
        "cuda_ipc_bytes_sent",
        "fallback_messages_received",
    ],
)
def test_transport_counter_regression_is_rejected(field: str) -> None:
    before = _transport_stats(**{field: 2})
    after = dict(before)
    after[field] = 1
    with pytest.raises(RuntimeError, match="moved backwards"):
        benchmark._transport_stats_difference(before, after)


def test_transport_counter_schema_change_is_rejected() -> None:
    before = _transport_stats()
    after = dict(before)
    after.pop("drain_count")
    with pytest.raises(RuntimeError, match="changed its statistics fields"):
        benchmark._transport_stats_difference(before, after)


@pytest.mark.parametrize(
    ("kind", "field"),
    [
        ("messages", "logical_messages_sent"),
        ("bytes", "payload_bytes_sent"),
    ],
)
def test_link_message_and_byte_regressions_are_rejected(
    kind: str,
    field: str,
) -> None:
    del kind
    before = _link_stats(1, sent=2, bytes_sent=4)
    after = {1: dict(before[1])}
    after[1][field] -= 1
    with pytest.raises(RuntimeError, match="moved backwards"):
        benchmark._link_stats_difference(before, after)


def test_exchange_counter_regression_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="moved backwards"):
        benchmark._exchange_stats_difference(
            {0: {"payloads_sent": 2, "host_wait_seconds": 0.1}},
            {0: {"payloads_sent": 1, "host_wait_seconds": 0.2}},
        )


def test_accuracy_validation_rejects_non_finite_site_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = SimpleNamespace(
        tensors=(torch.tensor([float("nan")], dtype=torch.complex64),)
    )
    candidate = SimpleNamespace(tensors=(torch.tensor([0.0], dtype=torch.complex64),))
    states = iter((reference, candidate))
    monkeypatch.setattr(
        benchmark,
        "_run_forward",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        benchmark,
        "gather_mps_for_validation",
        lambda result: next(states),
    )
    monkeypatch.setattr(benchmark.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(benchmark.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(benchmark.dist, "barrier", lambda: None)

    with pytest.raises(RuntimeError, match="non-finite error"):
        benchmark._validate_accuracy(
            object(),
            case=benchmark.CASE_BY_ALIAS["ghz-64"],
            rank=0,
            device=torch.device("cpu"),
            candidate_transport=TORCH_DISTRIBUTED_P2P,
        )


def test_summary_never_claims_independent_accuracy_or_scalability() -> None:
    arguments = SimpleNamespace(
        cases=[],
        warmups=2,
        repeats=10,
        slot_count=2,
        slot_bytes=1024,
        max_tensor_bytes=4096,
        timeout_seconds=10.0,
        setup_timeout_seconds=10.0,
    )
    summary = benchmark._summary(
        arguments,
        [{"host_token": "node-a", "nccl_p2p_warmup_seconds": 0.25}],
    )

    assert summary["scalability_claim_allowed"] is False
    assert "not an independent circuit-accuracy certificate" in summary["claim_scope"]
    assert "not a cuQuantum comparison" in summary["claim_scope"]
    assert summary["configuration"]["automatic_transport_drain"] is True


@pytest.mark.parametrize("world", [1, 8, 16, 4097])
def test_current_forward_reports_packed_metrics(world: int) -> None:
    summary = _accounting(
        canonicalization_messages=(1 if world <= 4096 else 2,) * world,
        canonicalization_bytes=(40,) * world,
    )
    current = benchmark._result_accounting(SimpleNamespace(summary=lambda: summary))
    assert benchmark._expected_transport_accounting(current, 0) == (0, 0)
    current["boundary_messages"] = 4
    current["boundary_bytes"] = 256
    assert benchmark._expected_transport_accounting(current, 0) == (4, 256)
    current["canonicalization_messages_by_rank"] = (0,) * world
    with pytest.raises(RuntimeError, match="fewer transport messages"):
        benchmark._expected_transport_accounting(current, 0)


def test_legacy_and_unknown_collective_layouts() -> None:
    record = _accounting(canonicalization_messages=(4,), canonicalization_bytes=(72,))
    assert benchmark._expected_transport_accounting(record, 0) == (1, 32)
    record["canonicalization_collective_layout"] = "unsupported"
    with pytest.raises(RuntimeError, match="unknown canonicalization"):
        benchmark._expected_transport_accounting(record, 0)
