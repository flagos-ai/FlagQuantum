"""Tensor chunking and lifecycle tests for the CUDA IPC transport."""

from __future__ import annotations

import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from unittest.mock import PropertyMock, patch

import pytest
import torch

from flagquantum.runtime.executors.mps.cuda_ipc_exchange import (
    CudaIpcDeadlineError,
    CudaIpcExchangeError,
    CudaIpcProtocolError,
    CudaIpcTensorError,
    CudaIpcTensorMetadata,
)
from flagquantum.runtime.executors.mps.cuda_ipc_tensor import (
    CudaIpcTensorExchangeStats,
    CudaIpcTensorTransport,
    _encode_frame,
    _TensorFrame,
)
from tests.unit.test_mps_cuda_ipc_exchange import (
    _Allocation,
    _drain_pair,
    _finish_pair,
    _MemoryRuntime,
    _open_pair,
    _SignalRuntime,
)

pytestmark = pytest.mark.unit


class _TorchMemoryRuntime(_MemoryRuntime):
    """In-memory CUDA IPC runtime backed by real CPU PyTorch tensors."""

    def tensor_metadata(self, tensor: Any) -> CudaIpcTensorMetadata:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("test runtime requires torch.Tensor")
        return CudaIpcTensorMetadata(
            device_index=0,
            contiguous=tensor.is_contiguous(),
            byte_length=tensor.numel() * tensor.element_size(),
        )

    def copy_to_peer(
        self,
        source: Any,
        destination: Any,
        byte_length: int,
        stream: Any,
    ) -> None:
        if not isinstance(source, torch.Tensor):
            raise TypeError("test runtime requires a tensor send source")
        allocation = destination.allocation
        if allocation.owner.participant == stream.owner.participant:
            raise RuntimeError("send destination is not peer-owned")
        raw = source.reshape(-1).view(torch.uint8)
        allocation.payload[:byte_length] = bytes(raw[:byte_length].tolist())

    def copy_from_allocation(
        self,
        source: Any,
        destination: Any,
        byte_length: int,
        stream: Any,
    ) -> None:
        if not isinstance(destination, torch.Tensor):
            raise TypeError("test runtime requires a tensor receive destination")
        if source.owner != stream.owner or destination.device.type != "cpu":
            raise RuntimeError("receive copy must remain on the receiver")
        raw = destination.reshape(-1).view(torch.uint8)
        incoming = torch.frombuffer(
            source.payload,
            dtype=torch.uint8,
            count=byte_length,
        )
        raw[:byte_length].copy_(incoming)


class _TorchSignalRuntime(_SignalRuntime):
    """Deferred stream-signal runtime whose queued copies operate on tensors."""

    def tensor_metadata(self, tensor: Any) -> CudaIpcTensorMetadata:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("test runtime requires torch.Tensor")
        return CudaIpcTensorMetadata(
            device_index=0,
            contiguous=tensor.is_contiguous(),
            byte_length=tensor.numel() * tensor.element_size(),
        )

    def copy_to_peer(
        self,
        source: Any,
        destination: Any,
        byte_length: int,
        stream: Any,
    ) -> None:
        if not isinstance(source, torch.Tensor):
            raise TypeError("test runtime requires a tensor send source")
        allocation = destination.allocation
        if allocation.owner.participant == stream.owner.participant:
            raise RuntimeError("send destination is not peer-owned")
        self._enqueue(
            stream,
            ("copy_send", source, allocation, byte_length),
        )

    def copy_from_allocation(
        self,
        source: Any,
        destination: Any,
        byte_length: int,
        stream: Any,
    ) -> None:
        if not isinstance(destination, torch.Tensor):
            raise TypeError("test runtime requires a tensor receive destination")
        if source.owner != stream.owner or destination.device.type != "cpu":
            raise RuntimeError("receive copy must remain on the receiver")
        self._enqueue(
            stream,
            ("copy_receive", source, destination, byte_length),
        )

    def _execute(self, operation: tuple[object, ...]) -> None:
        kind = operation[0]
        if kind == "copy_send":
            _, source, allocation, byte_length = operation
            assert isinstance(source, torch.Tensor)
            assert isinstance(allocation, _Allocation)
            raw = source.reshape(-1).view(torch.uint8)
            n = int(byte_length)
            allocation.payload[:n] = bytes(raw[:n].tolist())
            return
        if kind == "copy_receive":
            _, allocation, destination, byte_length = operation
            assert isinstance(allocation, _Allocation)
            assert isinstance(destination, torch.Tensor)
            raw = destination.reshape(-1).view(torch.uint8)
            n = int(byte_length)
            incoming = torch.frombuffer(
                allocation.payload,
                dtype=torch.uint8,
                count=n,
            )
            raw[:n].copy_(incoming)
            return
        super()._execute(operation)


@dataclass(frozen=True)
class _TensorLink:
    left: CudaIpcTensorTransport
    right: CudaIpcTensorTransport
    left_exchange: Any
    right_exchange: Any


@contextmanager
def _open_tensor_link(
    *,
    slot_count: int,
    slot_bytes: int,
    max_tensor_bytes: int,
    timeout_seconds: float = 5.0,
    finish_on_exit: bool = True,
    runtime: _MemoryRuntime | None = None,
) -> Iterator[_TensorLink]:
    if runtime is None:
        runtime = _TorchMemoryRuntime()
    left_exchange, right_exchange, _, _, _ = _open_pair(
        slot_count=slot_count,
        slot_bytes=slot_bytes,
        timeout_seconds=timeout_seconds,
        runtime=runtime,
    )
    link = _TensorLink(
        left=CudaIpcTensorTransport(
            left_exchange,
            max_tensor_bytes=max_tensor_bytes,
        ),
        right=CudaIpcTensorTransport(
            right_exchange,
            max_tensor_bytes=max_tensor_bytes,
        ),
        left_exchange=left_exchange,
        right_exchange=right_exchange,
    )
    try:
        yield link
        if finish_on_exit:
            _finish_pair(left_exchange, right_exchange)
    finally:
        left_exchange.close()
        right_exchange.close()


def _roundtrip(
    sender: CudaIpcTensorTransport,
    tensor: torch.Tensor,
    receiver: CudaIpcTensorTransport,
    *,
    timeout_seconds: float = 5.0,
) -> torch.Tensor:
    with ThreadPoolExecutor(max_workers=2) as executor:
        send = executor.submit(
            sender.send,
            tensor,
            timeout_seconds=timeout_seconds,
        )
        receive = executor.submit(
            receiver.receive,
            device="cpu",
            timeout_seconds=timeout_seconds,
        )
        send.result(timeout=timeout_seconds + 1.0)
        return receive.result(timeout=timeout_seconds + 1.0)


def _roundtrip_into(
    sender: CudaIpcTensorTransport,
    tensor: torch.Tensor,
    receiver: CudaIpcTensorTransport,
    destination: torch.Tensor,
    *,
    timeout_seconds: float = 5.0,
) -> None:
    with ThreadPoolExecutor(max_workers=2) as executor:
        send = executor.submit(
            sender.send,
            tensor,
            timeout_seconds=timeout_seconds,
        )
        receive = executor.submit(
            receiver.receive_into,
            destination,
            timeout_seconds=timeout_seconds,
        )
        send.result(timeout=timeout_seconds + 1.0)
        receive.result(timeout=timeout_seconds + 1.0)


def _make_tensor(dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    count = math.prod(shape)
    integers = torch.arange(count, dtype=torch.int64)
    if dtype == torch.bool:
        values = integers % 2 == 0
    elif dtype in (
        torch.int64,
        torch.int32,
        torch.int16,
        torch.int8,
        torch.uint8,
    ):
        values = (integers % 11).to(dtype)
    else:
        values = (integers.to(torch.float64) * 0.25 - 1.5).to(dtype)
    return values.reshape(shape)


@pytest.mark.parametrize(
    ("dtype", "shape", "slot_bytes"),
    [
        (torch.float32, (2, 3), 16),
        (torch.float64, (2, 2), 12),
        (torch.float16, (4, 3), 8),
        (torch.bfloat16, (3, 5), 16),
        (torch.complex64, (2, 3), 16),
        (torch.complex128, (2, 2), 24),
        (torch.int64, (2, 3), 16),
        (torch.int32, (4, 3), 16),
        (torch.int16, (5, 3), 8),
        (torch.int8, (7,), 8),
        (torch.uint8, (17,), 8),
        (torch.bool, (9,), 4),
        (torch.float32, (), 16),
    ],
)
def test_tensor_roundtrip_preserves_dtype_shape_and_bits(
    dtype: torch.dtype,
    shape: tuple[int, ...],
    slot_bytes: int,
) -> None:
    source = _make_tensor(dtype, shape)
    total_bytes = source.numel() * source.element_size()
    expected_chunks = (total_bytes + slot_bytes - 1) // slot_bytes
    with _open_tensor_link(
        slot_count=2,
        slot_bytes=slot_bytes,
        max_tensor_bytes=total_bytes,
    ) as link:
        received = _roundtrip(link.left, source, link.right)

        assert received.dtype == source.dtype
        assert received.shape == source.shape
        assert torch.equal(received, source)
        assert link.left.stats() == CudaIpcTensorExchangeStats(
            logical_messages_sent=1,
            logical_messages_received=0,
            payload_bytes_sent=total_bytes,
            payload_bytes_received=0,
            chunks_sent=expected_chunks,
            chunks_received=0,
            maximum_message_bytes=total_bytes,
        )
        assert link.right.stats() == CudaIpcTensorExchangeStats(
            logical_messages_sent=0,
            logical_messages_received=1,
            payload_bytes_sent=0,
            payload_bytes_received=total_bytes,
            chunks_sent=0,
            chunks_received=expected_chunks,
            maximum_message_bytes=total_bytes,
        )


def test_pipelined_boundary_capacity_covers_all_exchange_slots() -> None:
    with _open_tensor_link(
        slot_count=2,
        slot_bytes=16,
        max_tensor_bytes=64,
    ) as link:
        assert link.left.pipelined_boundary_capacity_bytes == 32
        assert link.right.pipelined_boundary_capacity_bytes == 32


@pytest.mark.parametrize(
    ("dtype", "shape", "slot_bytes"),
    [
        (torch.float32, (2, 3), 16),
        (torch.float64, (2, 2), 12),
        (torch.float16, (4, 3), 8),
        (torch.bfloat16, (3, 5), 16),
        (torch.complex64, (2, 3), 16),
        (torch.complex128, (2, 2), 24),
        (torch.int64, (2, 3), 16),
        (torch.int32, (4, 3), 16),
        (torch.int16, (5, 3), 8),
        (torch.int8, (7,), 8),
        (torch.uint8, (17,), 8),
        (torch.bool, (9,), 4),
        (torch.float32, (), 16),
    ],
)
def test_receive_into_preserves_allocation_and_bits(
    dtype: torch.dtype,
    shape: tuple[int, ...],
    slot_bytes: int,
) -> None:
    class _CurrentStream:
        def __init__(self) -> None:
            self.waited_for: list[object] = []

        def wait_stream(self, other: object) -> None:
            self.waited_for.append(other)

    source = _make_tensor(dtype, shape)
    destination = torch.empty(shape, dtype=dtype)
    data_ptr = destination.data_ptr()
    total_bytes = source.numel() * source.element_size()
    expected_chunks = (total_bytes + slot_bytes - 1) // slot_bytes
    current_stream = _CurrentStream()
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True),
        patch("torch.cuda.current_stream", return_value=current_stream),
        _open_tensor_link(
            slot_count=2,
            slot_bytes=slot_bytes,
            max_tensor_bytes=total_bytes,
        ) as link,
    ):
        _roundtrip_into(link.left, source, link.right, destination)

    assert destination.data_ptr() == data_ptr
    assert destination.dtype == source.dtype
    assert destination.shape == source.shape
    assert torch.equal(destination, source)
    assert link.right.stats() == CudaIpcTensorExchangeStats(
        logical_messages_sent=0,
        logical_messages_received=1,
        payload_bytes_sent=0,
        payload_bytes_received=total_bytes,
        chunks_sent=0,
        chunks_received=expected_chunks,
        maximum_message_bytes=total_bytes,
    )


def test_receive_into_carries_messages_in_both_directions_across_scopes() -> None:
    class _CurrentStream:
        def wait_stream(self, other: object) -> None:
            del other

    left_message = torch.arange(48, dtype=torch.float64).reshape(6, 8)
    right_message = torch.arange(35, dtype=torch.int16).reshape(5, 7)
    left_destination = torch.empty_like(right_message)
    right_destination = torch.empty_like(left_message)
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True),
        patch("torch.cuda.current_stream", return_value=_CurrentStream()),
        _open_tensor_link(
            slot_count=2,
            slot_bytes=64,
            max_tensor_bytes=1024,
        ) as link,
    ):
        _roundtrip_into(link.left, left_message, link.right, right_destination)
        _roundtrip_into(link.right, right_message, link.left, left_destination)
        link.left_exchange.drain()
        link.right_exchange.drain()

    assert torch.equal(right_destination, left_message)
    assert torch.equal(left_destination, right_message)
    assert link.left.stats().logical_messages_sent == 1
    assert link.left.stats().logical_messages_received == 1
    assert link.right.stats().logical_messages_sent == 1
    assert link.right.stats().logical_messages_received == 1


def test_receive_into_rejects_invalid_destinations_before_touching_exchange() -> None:
    with _open_tensor_link(
        slot_count=1,
        slot_bytes=16,
        max_tensor_bytes=16,
    ) as link:
        with pytest.raises(CudaIpcTensorError, match="CUDA destination"):
            link.right.receive_into(torch.empty(4, dtype=torch.uint8))

        with (
            patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=PropertyMock,
                return_value=True,
            ),
            patch.object(torch.Tensor, "record_stream", autospec=True),
        ):
            with pytest.raises(CudaIpcTensorError, match="contiguous"):
                link.right.receive_into(torch.empty((4, 4)).t())
            conjugate = torch.tensor(
                [1.0 + 2.0j, 3.0 - 4.0j],
                dtype=torch.complex64,
            ).conj()
            with pytest.raises(CudaIpcTensorError, match="conjugated"):
                link.right.receive_into(conjugate)
            with pytest.raises(CudaIpcTensorError, match="configured bound"):
                link.right.receive_into(torch.empty(32, dtype=torch.uint8))

        assert link.right.stats().logical_messages_received == 0
        assert link.right_exchange.poll() is None


@pytest.mark.parametrize(
    ("destination_dtype", "destination_shape", "message"),
    [
        (
            torch.int32,
            (2, 3),
            "dtype does not match",
        ),
        (
            torch.float32,
            (3, 2),
            "shape does not match",
        ),
    ],
)
def test_receive_into_rejects_metadata_mismatch_and_fails_closed(
    destination_dtype: torch.dtype,
    destination_shape: tuple[int, ...],
    message: str,
) -> None:
    class _CurrentStream:
        def wait_stream(self, other: object) -> None:
            del other

    source = _make_tensor(torch.float32, (2, 3))
    destination = torch.empty(destination_shape, dtype=destination_dtype)
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True),
        patch("torch.cuda.current_stream", return_value=_CurrentStream()),
        _open_tensor_link(
            slot_count=3,
            slot_bytes=16,
            max_tensor_bytes=64,
            finish_on_exit=False,
        ) as link,
    ):
        with ThreadPoolExecutor(max_workers=1) as executor:
            receive = executor.submit(
                link.right.receive_into,
                destination,
                timeout_seconds=2.0,
            )
            link.left.send(source)
            with pytest.raises(CudaIpcTensorError, match=message):
                receive.result(timeout=3.0)

        assert link.right.stats().logical_messages_received == 0
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            link.right.receive_into(destination, timeout_seconds=0.1)


def test_receive_into_inconsistent_later_chunk_fails_closed() -> None:
    class _CurrentStream:
        def wait_stream(self, other: object) -> None:
            del other

    source = torch.arange(12, dtype=torch.uint8)
    destination = torch.empty(12, dtype=torch.uint8)
    data_ptr = destination.data_ptr()
    first_metadata = _encode_frame(
        _TensorFrame(
            dtype=torch.uint8,
            shape=(12,),
            total_bytes=12,
            chunk_index=0,
            chunk_count=2,
            chunk_offset=0,
            chunk_bytes=8,
        )
    )
    bad_second_metadata = _encode_frame(
        _TensorFrame(
            dtype=torch.uint8,
            shape=(12,),
            total_bytes=12,
            chunk_index=0,
            chunk_count=2,
            chunk_offset=0,
            chunk_bytes=4,
        )
    )
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True),
        patch("torch.cuda.current_stream", return_value=_CurrentStream()),
        _open_tensor_link(
            slot_count=2,
            slot_bytes=8,
            max_tensor_bytes=32,
            finish_on_exit=False,
        ) as link,
    ):
        with ThreadPoolExecutor(max_workers=1) as executor:
            receive = executor.submit(
                link.right.receive_into,
                destination,
                timeout_seconds=2.0,
            )
            first = link.left_exchange.send(
                source[:8],
                metadata=first_metadata,
            )
            link.left_exchange.wait(first, timeout_seconds=2.0)
            link.left_exchange.send(
                source[8:],
                metadata=bad_second_metadata,
            )
            with pytest.raises(CudaIpcProtocolError, match="inconsistent"):
                receive.result(timeout=3.0)

        assert destination.data_ptr() == data_ptr
        assert link.right.stats().logical_messages_received == 0
        assert link.right.stats().chunks_received == 1
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            link.right.receive_into(destination, timeout_seconds=0.1)


def test_receive_into_final_stream_order_failure_fails_closed() -> None:
    class _CurrentStream:
        def wait_stream(self, other: object) -> None:
            del other

    source = torch.arange(16, dtype=torch.uint8)
    destination = torch.empty_like(source)
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True),
        patch("torch.cuda.current_stream", return_value=_CurrentStream()),
        _open_tensor_link(
            slot_count=2,
            slot_bytes=16,
            max_tensor_bytes=64,
            finish_on_exit=False,
        ) as link,
        patch.object(
            link.right,
            "_order_current_after_stream",
            side_effect=CudaIpcTensorError("current stream join failed"),
        ),
    ):
        with ThreadPoolExecutor(max_workers=2) as executor:
            send = executor.submit(
                link.left.send,
                source,
                timeout_seconds=2.0,
            )
            receive = executor.submit(
                link.right.receive_into,
                destination,
                timeout_seconds=2.0,
            )
            send.result(timeout=3.0)
            with pytest.raises(CudaIpcTensorError, match="current stream join"):
                receive.result(timeout=3.0)

        assert link.right.stats().logical_messages_received == 0
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            link.right.receive_into(destination, timeout_seconds=0.1)


def test_chunked_messages_wrap_across_slots() -> None:
    messages = [torch.arange(size, dtype=torch.uint8) for size in (5, 37, 13, 80, 16)]
    slot_bytes = 16
    expected_chunks = sum(
        (message.numel() + slot_bytes - 1) // slot_bytes for message in messages
    )
    total_bytes = sum(message.numel() for message in messages)
    with _open_tensor_link(
        slot_count=2,
        slot_bytes=slot_bytes,
        max_tensor_bytes=128,
    ) as link:
        received: list[torch.Tensor] = []

        def send_all() -> None:
            for message in messages:
                link.left.send(message, timeout_seconds=5.0)

        def receive_all() -> None:
            for _ in messages:
                received.append(link.right.receive(device="cpu", timeout_seconds=5.0))

        with ThreadPoolExecutor(max_workers=2) as executor:
            send = executor.submit(send_all)
            receive = executor.submit(receive_all)
            send.result(timeout=7.0)
            receive.result(timeout=7.0)

        assert len(received) == len(messages)
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(received, messages, strict=True)
        )
        assert link.left.stats().chunks_sent == expected_chunks
        assert link.right.stats().chunks_received == expected_chunks
        assert link.left.stats().payload_bytes_sent == total_bytes
        assert link.right.stats().payload_bytes_received == total_bytes
        assert link.left.stats().maximum_message_bytes == 80


def test_cuda_tensor_orders_send_and_receive_streams_once_per_message() -> None:
    message = torch.arange(40, dtype=torch.uint8)

    class _CurrentStream:
        def __init__(self) -> None:
            self.waited_for: list[object] = []

        def wait_stream(self, other: object) -> None:
            self.waited_for.append(other)

    current_stream = _CurrentStream()
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True) as record_stream,
        patch("torch.cuda.current_stream", return_value=current_stream),
        _open_tensor_link(
            slot_count=2,
            slot_bytes=16,
            max_tensor_bytes=64,
        ) as link,
    ):
        received = _roundtrip(link.left, message, link.right)

    assert torch.equal(received, message)
    assert link.left_exchange.send_stream.waited_for == [current_stream]
    assert link.right_exchange.receive_stream.waited_for == [current_stream]
    recorded_streams = [entry.args[0] for entry in record_stream.call_args_list]
    assert len(recorded_streams) == 2
    assert any(stream is link.left_exchange.send_stream for stream in recorded_streams)
    assert any(
        stream is link.right_exchange.receive_stream for stream in recorded_streams
    )
    assert current_stream.waited_for == [
        link.left_exchange.send_stream,
        link.right_exchange.receive_stream,
    ]


def test_tensor_roundtrip_defers_stream_synchronization_until_finish() -> None:
    message = torch.arange(40, dtype=torch.uint8)
    with _open_tensor_link(
        slot_count=2,
        slot_bytes=16,
        max_tensor_bytes=64,
        finish_on_exit=False,
    ) as link:
        received = _roundtrip(link.left, message, link.right)
        runtime = link.left_exchange._runtime

        assert torch.equal(received, message)
        assert runtime.synchronized_streams == 0

        _finish_pair(link.left_exchange, link.right_exchange)
        assert runtime.synchronized_streams == 4


def test_unacknowledged_send_still_protects_its_slot() -> None:
    first = torch.arange(8, dtype=torch.uint8)
    second = torch.arange(9, dtype=torch.uint8)
    with _open_tensor_link(
        slot_count=1,
        slot_bytes=16,
        max_tensor_bytes=32,
    ) as link:
        link.left.send(first)

        with pytest.raises(CudaIpcDeadlineError, match="receive slot"):
            link.left.send(second, timeout_seconds=0.02)

        assert link.left.stats().logical_messages_sent == 1
        received = link.right.receive(device="cpu")
        assert torch.equal(received, first)


def test_transport_carries_messages_in_both_directions() -> None:
    left_message = torch.arange(48, dtype=torch.float64).reshape(6, 8)
    right_message = torch.arange(35, dtype=torch.int16).reshape(5, 7)
    with _open_tensor_link(
        slot_count=2,
        slot_bytes=64,
        max_tensor_bytes=1024,
    ) as link:
        received_right = _roundtrip(link.left, left_message, link.right)
        received_left = _roundtrip(link.right, right_message, link.left)

        assert torch.equal(received_right, left_message)
        assert torch.equal(received_left, right_message)
        assert link.left.stats().logical_messages_sent == 1
        assert link.left.stats().logical_messages_received == 1
        assert link.right.stats().logical_messages_sent == 1
        assert link.right.stats().logical_messages_received == 1


def test_receive_timeout_is_retryable() -> None:
    message = torch.arange(32, dtype=torch.uint8)
    with _open_tensor_link(
        slot_count=1,
        slot_bytes=16,
        max_tensor_bytes=64,
    ) as link:
        with pytest.raises(CudaIpcDeadlineError):
            link.right.receive(device="cpu", timeout_seconds=0.02)

        received = _roundtrip(link.left, message, link.right)

        assert torch.equal(received, message)
        assert link.right.stats().logical_messages_received == 1


def test_first_chunk_send_timeout_is_retryable() -> None:
    blocker = torch.arange(8, dtype=torch.uint8)
    message = torch.arange(32, dtype=torch.uint8)
    with _open_tensor_link(
        slot_count=1,
        slot_bytes=16,
        max_tensor_bytes=64,
    ) as link:
        link.left_exchange.send(blocker)
        with pytest.raises(CudaIpcDeadlineError):
            link.left.send(message, timeout_seconds=0.02)

        assert link.left.stats().logical_messages_sent == 0
        assert link.left.stats().chunks_sent == 0

        blocker_destination = torch.empty_like(blocker)
        blocker_receive = link.right_exchange.receive(blocker_destination)
        link.right_exchange.wait(blocker_receive, timeout_seconds=2.0)
        assert torch.equal(blocker_destination, blocker)

        received = _roundtrip(link.left, message, link.right)
        assert torch.equal(received, message)


def test_partial_send_failure_fails_closed() -> None:
    message = torch.arange(16, dtype=torch.uint8)
    with _open_tensor_link(
        slot_count=1,
        slot_bytes=8,
        max_tensor_bytes=32,
        finish_on_exit=False,
    ) as link:
        with pytest.raises(CudaIpcDeadlineError):
            link.left.send(message, timeout_seconds=0.02)

        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            link.left.send(
                torch.tensor([1], dtype=torch.uint8),
                timeout_seconds=0.02,
            )
        assert link.left.stats().logical_messages_sent == 0


def test_partial_send_failure_still_orders_the_caller_stream() -> None:
    class _CurrentStream:
        def __init__(self) -> None:
            self.waited_for: list[object] = []

        def wait_stream(self, other: object) -> None:
            self.waited_for.append(other)

    message = torch.arange(16, dtype=torch.uint8)
    current_stream = _CurrentStream()
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True),
        patch("torch.cuda.current_stream", return_value=current_stream),
        _open_tensor_link(
            slot_count=1,
            slot_bytes=8,
            max_tensor_bytes=32,
            finish_on_exit=False,
        ) as link,
    ):
        with pytest.raises(CudaIpcDeadlineError):
            link.left.send(message, timeout_seconds=0.02)

        assert current_stream.waited_for == [link.left_exchange.send_stream]


def test_send_rejects_invalid_tensors_before_touching_exchange() -> None:
    candidates: list[Any] = [
        torch.empty((0,), dtype=torch.uint8),
        torch.ones((1,) * 17, dtype=torch.uint8),
        torch.ones(17, dtype=torch.uint8),
        torch.ones(2, dtype=torch.uint16),
        object(),
    ]
    with _open_tensor_link(
        slot_count=1,
        slot_bytes=16,
        max_tensor_bytes=16,
    ) as link:
        for candidate in candidates:
            with pytest.raises(CudaIpcTensorError):
                link.left.send(candidate)

        assert link.left.stats().logical_messages_sent == 0
        assert link.left_exchange.poll() is None


@pytest.mark.parametrize(
    "source",
    [
        torch.arange(24, dtype=torch.float32).reshape(4, 6).t(),
        torch.arange(5, dtype=torch.float32).reshape(1, 5).expand(3, 5),
        torch.tensor([1.0 + 2.0j, 3.0 - 4.0j]).reshape(2, 1).t().conj(),
    ],
)
def test_send_normalizes_non_contiguous_logical_tensors(
    source: torch.Tensor,
) -> None:
    total_bytes = source.numel() * source.element_size()
    with _open_tensor_link(
        slot_count=2,
        slot_bytes=max(1, total_bytes // 2),
        max_tensor_bytes=total_bytes,
    ) as link:
        received = _roundtrip(link.left, source, link.right)

        assert received.is_contiguous()
        assert received.dtype == source.dtype
        assert received.shape == source.shape
        assert torch.equal(received, source)
        assert link.left.stats().payload_bytes_sent == total_bytes
        assert link.right.stats().payload_bytes_received == total_bytes


def test_receive_rejects_oversized_logical_tensor_and_fails_closed() -> None:
    source = torch.arange(9, dtype=torch.uint8)
    metadata = _encode_frame(
        _TensorFrame(
            dtype=torch.uint8,
            shape=(9,),
            total_bytes=9,
            chunk_index=0,
            chunk_count=1,
            chunk_offset=0,
            chunk_bytes=9,
        )
    )
    with _open_tensor_link(
        slot_count=1,
        slot_bytes=16,
        max_tensor_bytes=8,
        finish_on_exit=False,
    ) as link:
        with ThreadPoolExecutor(max_workers=1) as executor:
            receive = executor.submit(
                link.right.receive,
                device="cpu",
                timeout_seconds=2.0,
            )
            link.left_exchange.send(source, metadata=metadata)
            with pytest.raises(CudaIpcTensorError, match="exceeds"):
                receive.result(timeout=3.0)

        assert link.right.stats().logical_messages_received == 0
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            link.right.receive(device="cpu", timeout_seconds=0.1)


def test_inconsistent_later_chunk_metadata_fails_closed() -> None:
    source = torch.arange(12, dtype=torch.uint8)
    first_metadata = _encode_frame(
        _TensorFrame(
            dtype=torch.uint8,
            shape=(12,),
            total_bytes=12,
            chunk_index=0,
            chunk_count=2,
            chunk_offset=0,
            chunk_bytes=8,
        )
    )
    bad_second_metadata = _encode_frame(
        _TensorFrame(
            dtype=torch.uint8,
            shape=(12,),
            total_bytes=12,
            chunk_index=0,
            chunk_count=2,
            chunk_offset=0,
            chunk_bytes=4,
        )
    )
    with _open_tensor_link(
        slot_count=2,
        slot_bytes=8,
        max_tensor_bytes=32,
        finish_on_exit=False,
    ) as link:
        with ThreadPoolExecutor(max_workers=1) as executor:
            receive = executor.submit(
                link.right.receive,
                device="cpu",
                timeout_seconds=2.0,
            )
            first = link.left_exchange.send(
                source[:8],
                metadata=first_metadata,
            )
            link.left_exchange.wait(first, timeout_seconds=2.0)
            link.left_exchange.send(
                source[8:],
                metadata=bad_second_metadata,
            )
            with pytest.raises(CudaIpcProtocolError, match="inconsistent"):
                receive.result(timeout=3.0)

        assert link.right.stats().logical_messages_received == 0
        assert link.right.stats().chunks_received == 1
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            link.right.receive(device="cpu", timeout_seconds=0.1)


def test_stream_signals_receive_into_queues_all_chunks_before_sender() -> None:
    class _CurrentStream:
        def wait_stream(self, other: object) -> None:
            del other

    runtime = _TorchSignalRuntime()
    source = _make_tensor(torch.float64, (4, 3))
    destination = torch.empty_like(source)
    total_bytes = source.numel() * source.element_size()
    expected_chunks = (total_bytes + 15) // 16
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True),
        patch("torch.cuda.current_stream", return_value=_CurrentStream()),
        _open_tensor_link(
            slot_count=2,
            slot_bytes=16,
            max_tensor_bytes=128,
            runtime=runtime,
        ) as link,
    ):
        assert link.left_exchange.stream_signals_enabled
        assert link.right_exchange.stream_signals_enabled

        link.right.receive_into(destination)

        assert link.left_exchange.stats().payloads_sent == 0
        assert link.right.stats().logical_messages_received == 1
        assert link.right.stats().chunks_received == expected_chunks
        assert link.right_exchange.stats().stream_signal_waits == expected_chunks
        assert link.right_exchange.stats().stream_signal_writes == expected_chunks
        assert link.left_exchange.stats().stream_signal_writes == 0
        assert link.right_exchange.stats().metadata_wait_seconds == 0.0

        link.left.send(source)

        assert link.left.stats().payload_bytes_sent == total_bytes
        assert link.right.stats().payload_bytes_received == total_bytes

    assert torch.equal(destination, source)


def test_stream_signals_receive_into_late_metadata_mismatch_fails_closed() -> None:
    class _CurrentStream:
        def wait_stream(self, other: object) -> None:
            del other

    runtime = _TorchSignalRuntime()
    destination = torch.zeros(4, dtype=torch.uint8)
    wrong_typed_source = torch.zeros(1, dtype=torch.int32)
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True),
        patch("torch.cuda.current_stream", return_value=_CurrentStream()),
        _open_tensor_link(
            slot_count=1,
            slot_bytes=8,
            max_tensor_bytes=32,
            runtime=runtime,
            finish_on_exit=False,
        ) as link,
    ):
        link.right.receive_into(destination)
        link.left.send(wrong_typed_source)

        with pytest.raises(CudaIpcProtocolError, match="metadata"):
            link.right_exchange.poll()
        assert torch.equal(destination, torch.zeros(4, dtype=torch.uint8))
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            link.right.receive_into(destination, timeout_seconds=0.1)

    # Stream-signaled receive_into registers the logical receive before the
    # sender's metadata arrives. A later metadata mismatch still fails closed,
    # while the queued-chunk counters describe what was registered locally.
    assert link.right.stats().logical_messages_received == 1
    assert runtime.released_local_allocations == 4


def test_stream_signals_allocating_receive_preserves_chunked_tensor_bits() -> None:
    runtime = _TorchSignalRuntime()
    source = _make_tensor(torch.float64, (5, 7))
    total_bytes = source.numel() * source.element_size()
    slot_bytes = 32
    expected_chunks = (total_bytes + slot_bytes - 1) // slot_bytes
    with _open_tensor_link(
        slot_count=2,
        slot_bytes=slot_bytes,
        max_tensor_bytes=total_bytes,
        runtime=runtime,
    ) as link:
        received = _roundtrip(link.left, source, link.right)
        _drain_pair(link.left_exchange, link.right_exchange)

        assert link.left_exchange.stream_signals_enabled
        assert link.right_exchange.stream_signals_enabled
        assert link.right_exchange.stats().stream_signal_waits == expected_chunks
        assert link.right_exchange.stats().stream_signal_writes == expected_chunks
        assert link.left_exchange.stats().stream_signal_writes == expected_chunks

    assert received.dtype == source.dtype
    assert received.shape == source.shape
    assert torch.equal(received, source)


def test_stream_signals_receive_into_remains_valid_across_drain_scopes() -> None:
    class _CurrentStream:
        def wait_stream(self, other: object) -> None:
            del other

    runtime = _TorchSignalRuntime()
    sources = [
        torch.arange(45, dtype=torch.uint8).reshape(3, 15),
        torch.arange(17, dtype=torch.uint8),
        torch.arange(56, dtype=torch.uint8).reshape(7, 8),
    ]
    destinations = [torch.empty_like(source) for source in sources]
    expected_chunks = sum((source.numel() + 15) // 16 for source in sources)
    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(torch.Tensor, "record_stream", autospec=True),
        patch("torch.cuda.current_stream", return_value=_CurrentStream()),
        _open_tensor_link(
            slot_count=2,
            slot_bytes=16,
            max_tensor_bytes=64,
            runtime=runtime,
        ) as link,
    ):
        for source, destination in zip(sources, destinations, strict=True):
            link.right.receive_into(destination)
            link.left.send(source)
            _drain_pair(link.left_exchange, link.right_exchange)
            assert torch.equal(destination, source)

        assert link.right_exchange.stats().stream_signal_waits == expected_chunks
        assert link.right_exchange.stats().stream_signal_writes == expected_chunks
        assert link.left_exchange.stats().stream_signal_waits == expected_chunks - 2
        assert link.left.stats().logical_messages_sent == len(sources)
        assert link.right.stats().logical_messages_received == len(sources)

    assert all(
        torch.equal(destination, source)
        for source, destination in zip(sources, destinations, strict=True)
    )
