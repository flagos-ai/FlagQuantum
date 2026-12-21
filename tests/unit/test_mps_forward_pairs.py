"""Safety checks for eager rank-local lookahead and transport failure paths."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir import Instruction
from flagquantum.runtime.executors.mps import forward, transport
from flagquantum.runtime.executors.mps.forward_pairs import (
    independent_pair_work,
)
from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


def _rank(device: str = "cpu") -> RankOwnedMPSState:
    zero = torch.tensor([1, 0], device=device, dtype=torch.complex64).reshape(
        1, 1, 2, 1
    )
    return RankOwnedMPSState(
        n_qubits=6,
        bsz=1,
        rank=1,
        world_size=2,
        config=MPSConfig(max_bond=4),
        local_tensors={i: zero.clone() for i in range(2, 6)},
        ownership=((0, 1), (2, 3, 4, 5)),
    )


@torch.no_grad()
def test_lookahead_respects_dependencies_and_ownership() -> None:
    rank = _rank()
    gates = (Instruction("cx", (1, 2)), Instruction("cx", (4, 3)))
    cache: dict[int, Any] = {}
    work = independent_pair_work(gates, 0, rank, cache, True)
    assert work is not None and not cache
    work()
    assert set(cache) == {1}
    assert independent_pair_work(gates, 0, rank, cache, True) is None
    for blocked in ((2, 3), (0, 1)):
        seq = (gates[0], Instruction("cx", blocked), gates[1])
        assert independent_pair_work(seq, 0, rank, {}, True) is None
    assert (
        independent_pair_work((Instruction("cx", (0, 1)), gates[1]), 0, rank, {}, True)
        is None
    )


def test_failed_lookahead_drains_remote_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    monkeypatch.setattr(transport.dist, "P2POp", lambda _, tensor, *args: tensor)

    def transfer(ops, device, *, diagnostic):
        events.append("payload")
        ops[0].fill_(1)

    def overlap(ops, device, *, diagnostic, overlap_work):
        events.append("descriptor")
        ops[0].copy_(torch.tensor([-1, 2, 3]))
        overlap_work()

    def fail():
        events.append("work")
        raise ValueError("local failure")

    monkeypatch.setattr(transport, "_run_batched_p2p", transfer)
    monkeypatch.setattr(transport, "_run_batched_p2p_with_overlap", overlap)
    with pytest.raises(ValueError, match="local failure"):
        transport._recv_tensor_p2p(
            src=0, reference=torch.zeros(2, 3), overlap_work=fail
        )
    assert events == ["descriptor", "work", "payload"]


@pytest.mark.parametrize(
    "options",
    [
        dict(rebalance_threshold=1.5),
        dict(compile_site_kernels=True),
        dict(truncation_gradient_policy="exact"),
    ],
)
@torch.no_grad()
def test_pair_overlap_rejects_nonfixed_or_training_modes(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    with pytest.raises(ValueError, match="Pair overlap"):
        forward.execute_torch_distributed_mps_forward(
            fq.Circuit(4),
            overlap_boundary_work=True,
            **{"rebalance_threshold": float("inf"), **options},
        )


@pytest.mark.parametrize("failure", ["none", "local", "timeout"])
def test_stream_ordered_exchange_joins_before_draining(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    events: list[str] = []

    class Request:
        def block_current_stream(self) -> None:
            events.append("join")

        def wait(self, *, timeout: Any) -> bool:
            assert timeout.total_seconds() > 0
            events.append("drain")
            return failure != "timeout"

    def prepare() -> None:
        events.append("local")
        if failure == "local":
            raise ValueError("local work failed")

    monkeypatch.setattr(transport.dist, "Work", Request)
    monkeypatch.setattr(transport.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(transport.dist, "batch_isend_irecv", lambda ops: [Request()])
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    transport.reset_mps_p2p_stats()
    ops: list[Any] = [object()]

    def run() -> None:
        with transport.stream_ordered_mps_p2p():
            assert transport._enqueue_planned(ops, "test", prepare)
            assert events == ["local", "join"]

    if failure == "none":
        run()
    elif failure == "local":
        with pytest.raises(ValueError, match="local work"):
            run()
    else:
        with pytest.raises(RuntimeError, match="stream P2P failed"):
            run()
    assert events == ["local", "join", "drain"]
    assert not transport._enqueue_planned(ops, "outside")
    assert transport.mps_p2p_stats()["stream_ordered_count"] == 1


def test_stream_ordered_batch_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    counts = [0, 0]

    class Work:
        def block_current_stream(self) -> None:
            counts[0] += 1

        def wait(self, *, timeout: Any) -> bool:
            counts[1] += 1
            return True

    monkeypatch.setattr(transport.dist, "Work", Work)
    monkeypatch.setattr(transport.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(transport.dist, "batch_isend_irecv", lambda ops: [Work()])
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    ops: list[Any] = [object()]
    with transport.stream_ordered_mps_p2p():
        for _ in range(65):
            assert transport._enqueue_planned(ops, "test")
        assert counts == [65, 64]
    assert counts == [65, 65]
    monkeypatch.setattr(transport.dist, "get_backend", lambda: "gloo")
    with (
        pytest.raises(RuntimeError, match="requires NCCL"),
        transport.stream_ordered_mps_p2p(),
    ):
        pytest.fail("CPU transport must not enter NCCL ordering")


@torch.no_grad()
def test_overlap_reuses_layer_and_respects_remote_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.mps import forward_pairs as pairs

    state = RankOwnedMPSState(
        n_qubits=12,
        bsz=1,
        rank=1,
        world_size=3,
        config=MPSConfig(max_bond=4),
        local_tensors={
            i: torch.tensor([1, 0], dtype=torch.complex64).reshape(1, 1, 2, 1)
            for i in range(2, 8)
        },
        ownership=((0, 1), tuple(range(2, 8)), tuple(range(8, 12))),
    )
    gates = tuple(
        Instruction("cx", w) for w in ((1, 2), (3, 4), (8, 9), (9, 10), (5, 6))
    )
    scans = []
    collect = pairs.collect_compiled_mps_layer

    def scan(*args: Any) -> tuple[tuple[int, Instruction, tuple[int, ...]], ...]:
        result = collect(*args)
        scans.append([i for i, _, _ in result])
        return result

    monkeypatch.setattr(pairs, "collect_compiled_mps_layer", scan)
    cache: dict[int, Any] = {}
    work = pairs.independent_pair_work(gates, 0, state, cache, True, buckets=True)
    assert work is not None
    work()
    assert scans == [[0, 1, 2]]
    assert set(cache) == {1}


def test_restored_boundary_keeps_original_error_budget_order():
    a, b, c, d = (
        dict(bond=q, discarded_weight=i * 0.01) for i, q in enumerate((2, 1, 2, 4))
    )
    left = [{}, b, {}]
    right = [a, d, c]
    forward._restore_boundary_records(left, right, 3)
    assert left == [a, b, c] and right == [d]
    with pytest.raises(forward.MPSForwardLifetimeError, match="Inconsistent"):
        forward._restore_boundary_records([{}], right, 3)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@torch.no_grad()
def test_disjoint_edge_layer(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime.executors.mps import forward_pairs as pairs
    from flagquantum.simulation.mps import edge_graph, rank_local

    for name in ("SHARD_STREAMS", "EDGE_GRAPHS", "EDGE_LAYERS"):
        monkeypatch.setenv("FQ_MPS_" + name, "1")
    monkeypatch.setattr(edge_graph._cache, "layers", {})
    state = _rank(device)
    gates = (Instruction("cx", (2, 3)), Instruction("cx", (4, 5)))
    cx = torch.eye(4, dtype=torch.complex64, device=device)[[0, 1, 3, 2]]
    saved = []
    for _ in range(2):
        for i, (rows, r) in enumerate(((1, 2), (2, 2), (2, 4), (4, 1)), 2):
            state.local_tensors[i] = torch.randn(
                (1, rows, 2, r), device=device, dtype=torch.complex64
            )
        cache: dict[int, Any] = {}
        pairs.prepare_local_buckets(gates, 0, state, cache)
        if device == "cpu":
            assert not cache
            continue
        assert set(cache) == {0, 1}
        for pos, (x, y, info) in cache.items():
            a, b = (state.local_tensors[q] for q in gates[pos].wires)
            expected = rank_local._contract_shard_pair(a, b, cx).reshape(
                2 * a.shape[1], -1
            )
            assert info["rank"] == 2 and info["discarded_weight"] == 0
            saved.append((x, y, expected))
    if device == "cuda":
        assert len(edge_graph._cache.layers) == 1
        state.local_tensors[4].fill_(float("nan"))
        rejected: dict[int, Any] = {}
        pairs.prepare_local_buckets(gates, 0, state, rejected)
        assert not rejected
        for x, y, expected in saved:
            torch.testing.assert_close(
                x.reshape(-1, 2) @ y.reshape(2, -1), expected, rtol=3e-5, atol=2e-4
            )

    def unexpected(*args: Any) -> None:
        pytest.fail("non-native or dependent gates cannot share a graph")

    monkeypatch.setattr(pairs, "replay_edge_layer", unexpected)
    monkeypatch.setattr(pairs, "eligible_edge", lambda *args: True)
    for last in (
        Instruction("cx", (4, 5), matrix=cx),
        Instruction("cx", (5, 4)),
        Instruction("cx", (3, 4)),
    ):
        pairs.prepare_local_buckets((gates[0], last), 0, state, {})


@pytest.mark.parametrize("failure", ["none", "missing", "local", "timeout"])
def test_direct_stream_requests_preserve_lifetime(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:

    events = []

    class Work:
        def block_current_stream(self):
            events.append("join")

        def wait(self, *, timeout):
            assert timeout.total_seconds() > 0
            events.append("wait")
            return failure != "timeout"

    tensor = torch.zeros(2)

    def submit(t, *, src):
        assert t is tensor and src == 7
        events.append("direct")
        return None if failure == "missing" else Work()

    def send(t, *, dst):
        assert t is tensor and dst == 8
        events.append("send")
        return Work()

    op: Any = object()
    monkeypatch.setattr(transport.dist, "isend", send)
    monkeypatch.setattr(transport.dist, "irecv", submit)

    def local():
        events.append("local")
        if failure == "local":
            raise ValueError("local failure")

    def batch(ops):
        events.append("batch")
        return [Work() for _ in ops]

    monkeypatch.setattr(transport.dist, "Work", Work)
    monkeypatch.setattr(transport.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(transport.dist, "batch_isend_irecv", batch)
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    transport.reset_mps_p2p_stats()

    def run():
        with transport.stream_ordered_mps_p2p(direct=True):
            transport._enqueue_direct(
                tensor, 7, "test", receive=True, overlap_work=local
            )
            assert events == ["direct", "local", "join"]

    if failure == "none":
        run()
    elif failure == "local":
        with pytest.raises(ValueError, match="local failure"):
            run()
    else:
        with pytest.raises(
            RuntimeError,
            match="Missing MPS" if failure == "missing" else "stream P2P failed",
        ):
            run()
    assert events == (
        ["direct"] if failure == "missing" else ["direct", "local", "join", "wait"]
    )
    assert transport.mps_p2p_stats()["direct_message_count"] == int(
        failure != "missing"
    )
    assert not transport._DIRECT_P2P.get()
    if failure == "none":
        with transport.stream_ordered_mps_p2p(direct=True):
            with transport.stream_ordered_mps_p2p():
                assert transport._enqueue_planned([op], "nested")
            assert transport._DIRECT_P2P.get()
            assert transport._enqueue_planned([op, op], "multiple")
        assert events.count("batch") == 2
        with pytest.raises(RuntimeError, match="outside stream"):
            transport._enqueue_direct(tensor, 8, "outside", receive=False)
        events.clear()
        with transport.stream_ordered_mps_p2p(direct=True):
            for _ in range(65):
                transport._enqueue_direct(tensor, 8, "send", receive=False)
            assert events.count("send") == events.count("join") == 65
            assert events.count("wait") == 64
        assert events.count("wait") == 65
        assert transport.mps_p2p_stats()["direct_message_count"] == 66


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("failure", ["none", "timeout", "compute"])
def test_deferred_gate_send_lifetime(
    monkeypatch: pytest.MonkeyPatch, direct: bool, failure: str
) -> None:
    import weakref

    events = []

    class Work:
        def __init__(self, name: str):
            self.name = name

        def block_current_stream(self) -> None:
            events.append(("join", self.name))

        def wait(self, *, timeout: Any) -> bool:
            assert timeout.total_seconds() > 0
            assert ref() is not None
            events.append(("wait", self.name))
            return failure != "timeout"

    monkeypatch.setattr(transport.dist, "Work", Work)
    monkeypatch.setattr(transport.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(transport.dist, "isend", lambda *a, **kw: Work("gate"))
    names = iter((["gate"] if not direct else []) + ["receive", "sweep"])
    monkeypatch.setattr(
        transport.dist, "batch_isend_irecv", lambda ops: [Work(next(names))]
    )
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    transport.reset_mps_p2p_stats()
    source = torch.ones(3)
    ref = weakref.ref(source)

    def run() -> None:
        nonlocal source
        with transport.stream_ordered_mps_p2p(direct=direct, defer_sends=True):
            if direct:
                transport._enqueue_direct(
                    source, 1, "gate", receive=False, gate_send=True
                )
            else:
                assert transport._enqueue_planned([op], "gate", gate_source=source)
            del source
            assert ref() is not None and not events
            assert transport._enqueue_planned(
                [op], "recv", lambda: events.append(("compute", "local"))
            )
            assert transport._enqueue_planned([op], "sweep")
            assert events == [
                ("compute", "local"),
                ("join", "receive"),
                ("join", "sweep"),
            ]
            if failure == "compute":
                raise ValueError("compute")

    op: Any = object()
    if failure == "none":
        run()
        assert ref() is None
    elif failure == "timeout":
        with pytest.raises(RuntimeError, match="stream P2P failed: gate"):
            run()
    else:
        with pytest.raises(ValueError, match="compute"):
            run()
    assert events[3:5] == [("join", "gate"), ("wait", "gate")]
    assert transport.mps_p2p_stats()["deferred_send_count"] == 1
    assert not transport._DEFER_SENDS.get()


@torch.no_grad()
def test_local_exchange_routing_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    events: list[str] = []

    class Request:
        def block_current_stream(self) -> None:
            events.append("joined")

        def wait(self, *, timeout: Any) -> bool:
            events.append("drained")
            return True

    def submit(t: torch.Tensor, peer: int, recv: bool) -> None:
        assert peer == 6
        if recv:
            t.fill_(7)
        events.append("receive" if recv else "send")

    def nccl(ops: list[Any]) -> list[Request]:
        events.append(f"nccl-{ops[0].peer}")
        return [Request()]

    monkeypatch.setattr(transport.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(transport.dist, "Work", Request)
    monkeypatch.setattr(transport.dist, "batch_isend_irecv", nccl)
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    transport.reset_mps_p2p_stats()
    provider = transport._LocalExchange(
        frozenset({6}), submit, lambda: events.append("finish")
    )
    t = torch.zeros(4, dtype=torch.complex64)

    def transfer(peer: int, op: Any) -> bool:
        item = SimpleNamespace(peer=peer, op=op, tensor=t)
        return transport._enqueue_planned([item], "test")

    with transport.stream_ordered_mps_p2p(local_exchange=provider):
        assert transfer(6, transport.dist.isend)
        with transport.stream_ordered_mps_p2p():
            assert transfer(6, transport.dist.isend)
        assert transfer(6, transport.dist.irecv)
        assert torch.all(t == 7)
        assert transfer(8, transport.dist.irecv)
    assert events == [
        "send",
        "nccl-6",
        "joined",
        "drained",
        "receive",
        "nccl-8",
        "joined",
        "drained",
        "finish",
    ]
    stats = transport.mps_p2p_stats()
    assert stats["physical_message_count"] == stats["stream_ordered_count"] == 4
    assert stats["local_exchange_count"] == 2
    assert stats["local_exchange_bytes"] == 64
    assert not transfer(6, transport.dist.irecv)
    assert transport._LOCAL_EXCHANGE.get() is None


def test_local_exchange_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(transport.dist, "get_backend", lambda: "nccl")

    class Work:
        def block_current_stream(self) -> None:
            raise AssertionError

    monkeypatch.setattr(transport.dist, "Work", Work)
    monkeypatch.setattr(
        transport.dist, "batch_isend_irecv", lambda _: pytest.fail("unexpected retry")
    )

    def submit(t: torch.Tensor, peer: int, recv: bool) -> None:
        raise RuntimeError("mapping unavailable")

    finished = []
    exchange = transport._LocalExchange(
        frozenset({1}), submit, lambda: finished.append(True)
    )
    with (
        torch.enable_grad(),
        pytest.raises(RuntimeError, match="no-grad"),
        transport.stream_ordered_mps_p2p(local_exchange=exchange),
    ):
        pytest.fail("grad path admitted")
    with torch.no_grad():
        for kwargs in ({"direct": True}, {"defer_sends": True}):
            with (
                pytest.raises(RuntimeError, match="no-grad"),
                transport.stream_ordered_mps_p2p(local_exchange=exchange, **kwargs),
            ):
                pytest.fail("invalid policy")
        op = SimpleNamespace(peer=1, op=transport.dist.irecv, tensor=torch.empty(1))
        with (
            pytest.raises(RuntimeError, match="mapping unavailable"),
            transport.stream_ordered_mps_p2p(local_exchange=exchange),
        ):
            transport._enqueue_planned([op], "test")
        assert finished == [True] and transport._LOCAL_EXCHANGE.get() is None

        def timeout() -> None:
            raise TimeoutError("peer stalled")

        with (
            pytest.raises(TimeoutError, match="peer stalled"),
            transport.stream_ordered_mps_p2p(
                local_exchange=exchange._replace(finish=timeout)
            ),
        ):
            pass
        assert transport._LOCAL_EXCHANGE.get() is None


@pytest.mark.parametrize("failure", [None, "submit", "work"])
def test_local_receive_stream_joins_on_error(
    monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    events: list[str] = []
    tensor = torch.empty(1)
    main = SimpleNamespace(
        device=tensor.device, wait_stream=lambda s: events.append("joined")
    )
    side = SimpleNamespace(
        device=tensor.device, wait_stream=lambda s: events.append("ready")
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: main)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())

    def submit(t: torch.Tensor, peer: int, receive: bool) -> None:
        assert t is tensor and peer == 1 and receive
        events.append("submit")
        if failure == "submit":
            raise RuntimeError("submit")

    def work() -> None:
        events.append("work")
        if failure == "work":
            raise RuntimeError("work")

    provider = transport._LocalExchange(frozenset({1}), submit, lambda: None)
    for invalid in (None, main, SimpleNamespace(device=torch.device("cuda"))):
        with pytest.raises(RuntimeError, match="receive stream"):
            transport._overlap_local_receive(
                provider._replace(receive_stream=invalid), tensor, 1, work
            )
    with pytest.raises(RuntimeError, match=failure) if failure else nullcontext():
        transport._overlap_local_receive(
            provider._replace(receive_stream=side), tensor, 1, work
        )
    expected = ["ready", "submit"]
    if failure != "submit":
        expected.append("work")
    assert events == [*expected, "joined"]


def test_local_one_site_scan_preserves_remote_barriers() -> None:
    from itertools import product

    from flagquantum.runtime.executors.mps import forward_pairs as pairs

    state = _rank()
    # 0 and 1 are remote. A repeated remote wire also ends a global layer.
    choices = [Instruction("h", (i,)) for i in range(6)] + [Instruction("x", (5,))]
    for suffix in product(choices, repeat=4):
        gates = (Instruction("h", (2,)), *suffix)
        expected = tuple(
            item
            for item in pairs.collect_compiled_mps_layer(gates, 0)
            if item[2][0] in state.local_tensors
        )
        assert pairs._one_site_layer(gates, 0, state) == expected

    mixed = (
        Instruction("unitary", (2,), matrix=torch.eye(2)),
        Instruction("unitary", (0, 1), matrix=torch.eye(4)),
    )
    assert pairs._one_site_layer(mixed, 0, state) == pairs.collect_compiled_mps_layer(
        mixed, 0
    )


def test_local_scan_stops_after_covering_the_shard() -> None:
    from flagquantum.runtime.executors.mps import forward_pairs as pairs

    state = _rank()

    class Guarded(list[Instruction]):
        def __getitem__(self, index):
            if index > 4:
                raise AssertionError("Read a suffix after all local wires were covered")
            return super().__getitem__(index)

    gates = Guarded(Instruction("h", (i,)) for i in (0, 2, 5, 3, 4, 1))
    layer = pairs._one_site_layer(gates, 1, state)
    assert [pos for pos, _, _ in layer] == [1, 2, 3, 4]


@pytest.mark.parametrize("gate", ["cx", "cz"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_expansion_sites_match_scalar_endpoints(
    gate: str, reverse: bool, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.mps.forward_pairs import prepare_expansion_sites
    from flagquantum.simulation.mps.controlled import expand_controlled_site

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setenv("FQ_TRITON_MPS_CONTROLLED", "1")
    wires = [(i, i + 1) for i in range(0, 10, 2)]
    if reverse:
        wires = [pair[::-1] for pair in wires]
    # The overlapping gate blocks the last pair even with a remote endpoint.
    wires.insert(4, (6, 7))
    gates = [Instruction(gate, pair) for pair in wires]
    local = {
        i: torch.randn(1, 3, 2, 10, dtype=torch.complex64, device=device)[
            ..., ::2
        ].conj()
        for i in range(1, 10)
    }
    out = prepare_expansion_sites(gates, range(len(gates)), 0, local)
    assert set(out) == set(range(1, 8))
    for wire, value in out.items():
        expected = expand_controlled_site(
            local[wire],
            control=wire == wires[wire // 2][0],
            left=wire % 2 == 0,
            gate=gate,
        )
        torch.testing.assert_close(value, expected, rtol=0, atol=0)


def test_expansion_site_limits() -> None:
    from flagquantum.runtime.executors.mps.forward_pairs import prepare_expansion_sites

    gates = [Instruction("cx", (i, i + 1)) for i in range(0, 70, 2)]
    local = {i: torch.ones(1, 1, 2, 1, dtype=torch.complex64) for i in range(70)}
    local[3] = torch.zeros(1, 1, 2, 2, dtype=torch.complex64)
    indices = range(len(gates))
    assert set(prepare_expansion_sites(gates, indices, 1, local)) == set(
        range(2, 66)
    ) - {3}
    gates[1] = Instruction("cz", (2, 3))
    assert not prepare_expansion_sites(gates, indices, 0, local)
    gates[0] = Instruction("rzz", (0, 1), params={"theta": 0.2})
    assert not prepare_expansion_sites(gates, indices, 0, local)


@pytest.mark.parametrize("in_cycle", [True, False])
@torch.no_grad()
def test_early_pair_uses_its_own_rank_bound(in_cycle: bool) -> None:
    rank = _rank()
    rank.config = MPSConfig(max_bond=8)
    rank.cycle_rank = not in_cycle
    rank.local_tensors[4] = torch.ones((1, 4, 2, 4), dtype=torch.complex64)
    rank.local_tensors[5] = torch.ones((1, 4, 2, 4), dtype=torch.complex64)
    gates = (
        Instruction("cx", (1, 2)),
        Instruction("cx", (2, 3)),
        Instruction("cz", (4, 5)),
    )
    cache: dict[int, Any] = {}
    work = independent_pair_work(
        gates,
        0,
        rank,
        cache,
        True,
        wire_lookahead=True,
        cycle=range(2, 3) if in_cycle else range(1),
    )
    assert work is not None and not cache
    work()
    assert rank.lookahead_indices == [2] and rank.cycle_splits == int(in_cycle)
    assert cache[2][0].shape[-1] == (4 if in_cycle else 8)
    assert rank.cycle_rank is not in_cycle


@torch.no_grad()
def test_extended_lookahead_bound_and_blocked_single() -> None:
    rank = _rank()
    first = Instruction("cx", (1, 2))
    blocked = Instruction("cx", (2, 3))
    single = Instruction("x", (4,))
    pair = Instruction("cx", (4, 5))
    cache: dict[int, Any] = {}
    for gates in (
        (first, blocked, Instruction("cx", (3, 4)), pair),
        (first, *([blocked] * 32), pair),
    ):
        assert (
            independent_pair_work(gates, 0, rank, cache, True, wire_lookahead=True)
            is None
        )
    assert (
        independent_pair_work(
            (first, blocked, pair),
            0,
            rank,
            cache,
            True,
            wire_lookahead=True,
            refine_start=2,
        )
        is None
    )
    work = independent_pair_work(
        (first, blocked, single, pair), 0, rank, cache, True, wire_lookahead=True
    )
    assert work is not None
    work()
    assert rank.lookahead_indices == [2] and list(cache) == [2] and len(cache[2]) == 1
    torch.testing.assert_close(cache[2][0], rank.local_tensors[4].flip(2))
    assert (
        independent_pair_work((first, pair), 0, rank, cache, True, wire_lookahead=True)
        is None
    )
