"""Routing and fail-closed tests for the hybrid MPS point-to-point transport."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.runtime.executors.mps.cuda_ipc_exchange import CudaIpcTensorError
from flagquantum.runtime.executors.mps.cuda_ipc_p2p import (
    CUDA_IPC_TENSOR_PRIMITIVE,
    CudaIpcMPSTensorTransport,
    CudaIpcMPSTransportStats,
)
from flagquantum.runtime.executors.mps.deferred_nccl_p2p import (
    DeferredNcclMPSTensorTransport,
)
from flagquantum.runtime.executors.mps.distribution import apply_rank_boundary_gate
from flagquantum.runtime.executors.mps.p2p_transport import (
    TORCH_DISTRIBUTED_P2P_PRIMITIVE,
)
from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


@dataclass
class _FakeIpcLink:
    received: list[torch.Tensor] = field(default_factory=list)
    sent: list[torch.Tensor] = field(default_factory=list)
    timeouts: list[float | None] = field(default_factory=list)
    pipelined_boundary_capacity_bytes: int | None = None
    drains: int = 0
    drain_error: Exception | None = None

    def send(
        self,
        tensor: torch.Tensor,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self.sent.append(tensor)
        self.timeouts.append(timeout_seconds)

    def receive(
        self,
        *,
        device: torch.device | str,
        timeout_seconds: float | None = None,
    ) -> torch.Tensor:
        self.timeouts.append(timeout_seconds)
        return self.received.pop(0).to(device)

    def drain(self) -> None:
        self.drains += 1
        if self.drain_error is not None:
            raise self.drain_error


@dataclass
class _FakeFallback:
    communication_primitive: str = "test.fallback"
    received: list[torch.Tensor] = field(default_factory=list)
    sent: list[tuple[torch.Tensor, int]] = field(default_factory=list)
    requested_sources: list[int] = field(default_factory=list)
    drains: int = 0
    drain_error: Exception | None = None

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        self.sent.append((tensor, dst))

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        self.requested_sources.append(src)
        return self.received.pop(0).to(reference.device)

    def drain(self) -> None:
        self.drains += 1
        if self.drain_error is not None:
            raise self.drain_error


def test_route_selection_preserves_payload_and_reports_actual_primitives() -> None:
    ipc_link = _FakeIpcLink()
    fallback = _FakeFallback()
    transport = CudaIpcMPSTensorTransport(
        {1: ipc_link},
        fallback_transport=fallback,
        timeout_seconds=4.0,
    )
    first = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    second = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    ipc_link.received.append(first.clone())
    fallback.received.append(second.clone())

    assert transport.ipc_peer_ranks == (1,)
    assert transport.communication_primitive == "no_point_to_point_transfer"

    transport.send(first, dst=1)
    received_first = transport.receive(src=1, reference=first)

    assert ipc_link.sent == [first]
    assert torch.equal(received_first, first)
    assert transport.communication_primitive == CUDA_IPC_TENSOR_PRIMITIVE

    transport.send(second, dst=3)
    received_second = transport.receive(src=2, reference=second)

    assert fallback.sent == [(second, 3)]
    assert fallback.requested_sources == [2]
    assert torch.equal(received_second, second)
    assert transport.communication_primitive == (
        f"{CUDA_IPC_TENSOR_PRIMITIVE}+{fallback.communication_primitive}"
    )
    assert transport.stats() == CudaIpcMPSTransportStats(
        cuda_ipc_messages_sent=1,
        cuda_ipc_messages_received=1,
        cuda_ipc_bytes_sent=first.numel() * first.element_size(),
        cuda_ipc_bytes_received=first.numel() * first.element_size(),
        fallback_messages_sent=1,
        fallback_messages_received=1,
        fallback_bytes_sent=second.numel() * second.element_size(),
        fallback_bytes_received=second.numel() * second.element_size(),
    )
    assert ipc_link.timeouts == [4.0, 4.0]


def test_unrouted_transport_reports_only_the_primitive_it_actually_used() -> None:
    fallback = _FakeFallback(
        communication_primitive=TORCH_DISTRIBUTED_P2P_PRIMITIVE,
    )
    transport = CudaIpcMPSTensorTransport({}, fallback_transport=fallback)
    tensor = torch.ones((2,), dtype=torch.complex128)
    fallback.received.append(tensor.clone())

    transport.send(tensor, dst=7)
    transport.receive(src=7, reference=tensor)

    assert transport.communication_primitive == TORCH_DISTRIBUTED_P2P_PRIMITIVE
    assert transport.ipc_peer_ranks == ()
    assert transport.stats().cuda_ipc_messages_sent == 0
    assert transport.stats().fallback_messages_sent == 1


def test_pipelined_boundary_eligibility_requires_complete_capacity_symmetry() -> None:
    link_one = _FakeIpcLink(pipelined_boundary_capacity_bytes=128)
    link_two = _FakeIpcLink(pipelined_boundary_capacity_bytes=256)
    transport = CudaIpcMPSTensorTransport({1: link_one, 2: link_two})

    assert transport.can_pipeline_boundary_batch(
        tensor_bytes=128,
        world_size=3,
        rank=0,
    )
    assert not transport.can_pipeline_boundary_batch(
        tensor_bytes=129,
        world_size=3,
        rank=0,
    )
    assert not transport.can_pipeline_boundary_batch(
        tensor_bytes=128,
        world_size=4,
        rank=0,
    )
    assert not transport.can_pipeline_boundary_batch(
        tensor_bytes=128,
        world_size=3,
        rank=1,
    )

    link_one.pipelined_boundary_capacity_bytes = None
    assert not transport.can_pipeline_boundary_batch(
        tensor_bytes=128,
        world_size=3,
        rank=0,
    )


def test_pipelined_boundary_eligibility_agrees_on_every_rank() -> None:
    transports = {
        rank: CudaIpcMPSTensorTransport(
            {
                peer: _FakeIpcLink(pipelined_boundary_capacity_bytes=256)
                for peer in range(4)
                if peer != rank
            }
        )
        for rank in range(4)
    }

    assert all(
        transports[rank].can_pipeline_boundary_batch(
            tensor_bytes=256,
            world_size=4,
            rank=rank,
        )
        for rank in range(4)
    )
    assert not any(
        transports[rank].can_pipeline_boundary_batch(
            tensor_bytes=257,
            world_size=4,
            rank=rank,
        )
        for rank in range(4)
    )


def test_pipelined_boundary_eligibility_uses_local_ipc_group() -> None:
    transports = {
        rank: CudaIpcMPSTensorTransport(
            {
                peer: _FakeIpcLink(pipelined_boundary_capacity_bytes=256)
                for peer in range(8)
                if peer // 4 == rank // 4 and peer != rank
            },
            fallback_transport=_FakeFallback(),
        )
        for rank in range(8)
    }

    assert all(
        transports[rank].can_pipeline_boundary_batch(
            tensor_bytes=256,
            world_size=8,
            rank=rank,
            local_world_size=4,
        )
        for rank in range(8)
    )
    assert not transports[0].can_pipeline_boundary_batch(
        tensor_bytes=256,
        world_size=8,
        rank=0,
        local_world_size=3,
    )
    assert not transports[0].can_pipeline_boundary_batch(
        tensor_bytes=257,
        world_size=8,
        rank=0,
        local_world_size=4,
    )


def test_cross_host_batch_requires_an_explicit_pipelined_fallback() -> None:
    links = {
        peer: _FakeIpcLink(pipelined_boundary_capacity_bytes=256)
        for peer in (1, 2, 3)
    }
    default_fallback = CudaIpcMPSTensorTransport(
        links,
        fallback_transport=_FakeFallback(),
    )
    deferred_fallback = CudaIpcMPSTensorTransport(
        links,
        fallback_transport=DeferredNcclMPSTensorTransport(),
    )

    assert default_fallback.can_pipeline_boundary_batch(
        tensor_bytes=256,
        world_size=8,
        rank=0,
        local_world_size=4,
    )
    assert not default_fallback.can_pipeline_boundary_batch(
        tensor_bytes=256,
        world_size=8,
        rank=0,
        local_world_size=4,
        include_cross_host=True,
    )
    assert deferred_fallback.can_pipeline_boundary_batch(
        tensor_bytes=256,
        world_size=8,
        rank=0,
        local_world_size=4,
        include_cross_host=True,
    )


def test_contract_mismatch_fails_closed_without_counting_the_message() -> None:
    ipc_link = _FakeIpcLink(received=[torch.ones((2,), dtype=torch.float64)])
    transport = CudaIpcMPSTensorTransport({1: ipc_link})
    reference = torch.ones((2,), dtype=torch.float32)

    with pytest.raises(CudaIpcTensorError, match="dtype"):
        transport.receive(src=1, reference=reference)

    assert transport.stats().cuda_ipc_messages_received == 0
    assert transport.communication_primitive == "no_point_to_point_transfer"
    with pytest.raises(CudaIpcTensorError, match="contract failure"):
        transport.send(reference, dst=5)


def test_drain_is_counted_and_reusable_across_forward_scopes() -> None:
    first = _FakeIpcLink()
    second = _FakeIpcLink()
    transport = CudaIpcMPSTensorTransport({2: second, 1: first})

    transport.drain()
    transport.drain()

    assert first.drains == second.drains == 2
    assert transport.stats().drain_count == 2
    assert transport.communication_primitive == "no_point_to_point_transfer"


def test_drain_attempts_every_peer_and_fails_closed_on_failure() -> None:
    first = _FakeIpcLink(drain_error=RuntimeError("first drain failed"))
    second = _FakeIpcLink(drain_error=RuntimeError("second drain failed"))
    transport = CudaIpcMPSTensorTransport({1: first, 2: second})

    with pytest.raises(RuntimeError, match="first drain failed") as caught:
        transport.drain()

    assert first.drains == second.drains == 1
    assert transport.stats().drain_count == 1
    notes = getattr(caught.value, "__notes__", ())
    assert any("second drain failed" in note for note in notes)
    with pytest.raises(CudaIpcTensorError, match="contract failure"):
        transport.drain()


def test_drain_finishes_fallback_and_reports_combined_failures() -> None:
    ipc_link = _FakeIpcLink(drain_error=RuntimeError("ipc drain failed"))
    fallback = _FakeFallback(drain_error=RuntimeError("fallback drain failed"))
    transport = CudaIpcMPSTensorTransport(
        {1: ipc_link},
        fallback_transport=fallback,
    )

    with pytest.raises(RuntimeError, match="ipc drain failed") as caught:
        transport.drain()

    assert ipc_link.drains == 1
    assert fallback.drains == 1
    assert transport.stats().drain_count == 1
    assert any(
        "fallback drain failed" in note
        for note in getattr(caught.value, "__notes__", ())
    )
    with pytest.raises(CudaIpcTensorError, match="contract failure"):
        transport.send(torch.ones((1,)), dst=2)


@pytest.mark.parametrize(
    ("ipc_links", "timeout_seconds", "message"),
    [
        ({True: _FakeIpcLink()}, 1.0, "non-negative integers"),
        ({-1: _FakeIpcLink()}, 1.0, "non-negative integers"),
        ({1: object()}, 1.0, "must define send and receive"),
        ({}, 0.0, "positive and finite"),
        ({}, float("nan"), "positive and finite"),
    ],
)
def test_invalid_route_configuration_is_rejected(
    ipc_links: object,
    timeout_seconds: float,
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        CudaIpcMPSTensorTransport(
            ipc_links,  # type: ignore[arg-type]
            timeout_seconds=timeout_seconds,
        )


def test_rank_boundary_gate_uses_injected_hybrid_transport() -> None:
    left_site = torch.zeros((1, 1, 2, 1), dtype=torch.complex128)
    left_site[0, 0, 0, 0] = 1.0
    right_site = torch.zeros((1, 1, 2, 1), dtype=torch.complex128)
    right_site[0, 0, 0, 0] = 1.0
    state = RankOwnedMPSState(
        n_qubits=2,
        bsz=1,
        rank=0,
        world_size=2,
        config=MPSConfig(max_bond=4),
        local_tensors={0: left_site},
        ownership=((0,), (1,)),
    )
    ipc_link = _FakeIpcLink(received=[right_site])
    fallback = _FakeFallback()
    transport = CudaIpcMPSTensorTransport(
        {1: ipc_link},
        fallback_transport=fallback,
    )

    messages, byte_count, split = apply_rank_boundary_gate(
        state,
        Instruction("cx", (0, 1)),
        torch.eye(4, dtype=torch.complex128),
        transport=transport,
    )

    assert messages == 2
    assert byte_count > 0
    assert split is not None
    assert len(ipc_link.sent) == 1
    assert fallback.sent == []
    assert fallback.requested_sources == []
    assert transport.communication_primitive == CUDA_IPC_TENSOR_PRIMITIVE
    assert transport.stats().cuda_ipc_messages_received == 1
    assert transport.stats().cuda_ipc_messages_sent == 1
