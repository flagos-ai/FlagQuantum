"""Receive-window establishment for same-host CUDA IPC exchanges."""

from __future__ import annotations

from functools import partial
from typing import Generic

from .cuda_ipc_contract import (
    AllocationT,
    CudaIpcDeadlineError,
    CudaIpcReceiveWindowOffer,
    CudaIpcRuntimeError,
    CudaIpcSupportError,
    ImportedMemoryT,
    LocalEventT,
    PeerEventT,
    StreamT,
    TensorT,
)
from .cuda_ipc_exchange_signals import _ExchangeSignalMixin


class _ExchangeWindowMixin(
    _ExchangeSignalMixin[
        TensorT, AllocationT, ImportedMemoryT, LocalEventT, PeerEventT, StreamT
    ],
    Generic[TensorT, AllocationT, ImportedMemoryT, LocalEventT, PeerEventT, StreamT],
):
    """Allocate, publish, validate, and import one receive window."""

    def _open_window(self) -> None:
        try:
            self._runtime_call(
                "validate same-host CUDA IPC support",
                partial(self._runtime.validate_peer, self._local, self._peer),
            )
        except CudaIpcRuntimeError as exc:
            raise CudaIpcSupportError(
                f"CUDA IPC capability check failed for peer={self._peer.participant}"
            ) from exc

        self._stream_signals_supported = self._runtime_supports_stream_signals()
        if self._stream_signals_supported:
            self._signal_address_method = self._signal_runtime_method(
                "stream_memory_address"
            )
            self._signal_wait_method = self._signal_runtime_method(
                "wait_stream_value64"
            )
            self._signal_write_method = self._signal_runtime_method(
                "write_stream_value64"
            )
        for slot in range(self._slot_count):
            allocation = self._runtime_call(
                f"allocate receive slot {slot}",
                partial(self._runtime.allocate, self._local, self._slot_bytes),
            )
            self._local_allocations.append(allocation)
            self._add_resource(
                f"local receive allocation slot={slot}",
                partial(self._runtime.release_allocation, allocation),
            )
            local_data = self._runtime_call(
                f"create data event slot {slot}",
                partial(self._runtime.create_event, self._local),
            )
            self._local_data_events.append(local_data)
            self._add_resource(
                f"local data event slot={slot}",
                partial(self._runtime.release_local_event, local_data),
            )
            local_ack = self._runtime_call(
                f"create acknowledgement event slot {slot}",
                partial(self._runtime.create_event, self._local),
            )
            self._local_ack_events.append(local_ack)
            self._add_resource(
                f"local acknowledgement event slot={slot}",
                partial(self._runtime.release_local_event, local_ack),
            )
            if self._stream_signals_supported:
                signal_allocation = self._runtime_call(
                    f"allocate receive stream signal slot {slot}",
                    partial(self._runtime.allocate, self._local, 16),
                )
                self._local_signal_allocations.append(signal_allocation)
                self._add_resource(
                    f"local receive stream signal allocation slot={slot}",
                    partial(
                        self._runtime.release_allocation,
                        signal_allocation,
                    ),
                )
                self._runtime_call(
                    f"initialize receive stream signal slot {slot}",
                    partial(
                        self._signal_runtime_method("initialize_stream_signal"),
                        signal_allocation,
                    ),
                )
                self._local_signal_addresses.append(
                    self._resolve_signal_addresses(
                        f"local stream signal slot {slot}",
                        signal_allocation,
                    )
                )

        offers = self._runtime_call(
            "export receiver window",
            self._make_offer,
        )
        self._publish_control(
            "publish receiver window offer",
            offers,
        )
        remote_offer = self._poll_offer(
            self._deadline(self._timeout_seconds, "receive window offer")
        )
        self._validate_offer(remote_offer)

        for slot, handle in enumerate(remote_offer.memory_handles):
            memory = self._runtime_call(
                f"import peer receive allocation slot {slot}",
                partial(
                    self._runtime.import_allocation,
                    handle,
                    self._local,
                    owner_device_index=self._peer.device_index,
                ),
            )
            self._peer_memory.append(memory)
            self._add_resource(
                f"peer receive allocation slot={slot}",
                partial(self._runtime.release_imported_allocation, memory),
            )
        for slot, handle in enumerate(remote_offer.data_event_handles):
            event = self._runtime_call(
                f"open peer data event slot {slot}",
                partial(self._runtime.open_event, handle, self._local),
            )
            self._peer_data_events.append(event)
            self._add_resource(
                f"peer data event slot={slot}",
                partial(self._runtime.release_peer_event, event),
            )
        for slot, handle in enumerate(remote_offer.acknowledgement_event_handles):
            event = self._runtime_call(
                f"open peer acknowledgement event slot {slot}",
                partial(self._runtime.open_event, handle, self._local),
            )
            self._peer_ack_events.append(event)
            self._add_resource(
                f"peer acknowledgement event slot={slot}",
                partial(self._runtime.release_peer_event, event),
            )
        if self._stream_signals_enabled:
            for slot, handle in enumerate(remote_offer.stream_signal_handles):
                signal_memory = self._runtime_call(
                    f"import peer stream signal slot {slot}",
                    partial(
                        self._runtime.import_allocation,
                        handle,
                        self._local,
                        owner_device_index=self._peer.device_index,
                    ),
                )
                self._peer_signal_allocations.append(signal_memory)
                self._peer_signal_addresses.append(
                    self._resolve_signal_addresses(
                        f"peer stream signal slot {slot}",
                        signal_memory,
                    )
                )
                self._add_resource(
                    f"peer stream signal allocation slot={slot}",
                    partial(
                        self._runtime.release_imported_allocation,
                        signal_memory,
                    ),
                )

    def _make_offer(self) -> CudaIpcReceiveWindowOffer:
        return CudaIpcReceiveWindowOffer(
            slot_count=self._slot_count,
            slot_bytes=self._slot_bytes,
            memory_handles=tuple(
                self._runtime.export_allocation(allocation)
                for allocation in self._local_allocations
            ),
            data_event_handles=tuple(
                self._runtime.export_event(event) for event in self._local_data_events
            ),
            acknowledgement_event_handles=tuple(
                self._runtime.export_event(event) for event in self._local_ack_events
            ),
            stream_signals_supported=self._stream_signals_supported,
            stream_signal_handles=(
                tuple(
                    self._runtime.export_allocation(allocation)
                    for allocation in self._local_signal_allocations
                )
                if self._stream_signals_supported
                else ()
            ),
        )

    def _poll_offer(self, deadline: float) -> CudaIpcReceiveWindowOffer:
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise CudaIpcDeadlineError(
                    f"timed out waiting for peer={self._peer.participant} "
                    "receive window offer"
                )
            message = self._poll_control("poll receive window offer")
            if message is not None:
                if not isinstance(message, CudaIpcReceiveWindowOffer):
                    self._protocol_failure(
                        "expected receive window offer, received "
                        f"{type(message).__name__}"
                    )
                return message
            self._wait_for_control_progress(
                min(self._poll_interval_seconds, remaining)
            )

    def _validate_offer(self, offer: CudaIpcReceiveWindowOffer) -> None:
        if offer.slot_count != self._slot_count or offer.slot_bytes != self._slot_bytes:
            self._protocol_failure(
                "receive window dimensions do not match: "
                f"expected=({self._slot_count},{self._slot_bytes}), "
                f"actual=({offer.slot_count},{offer.slot_bytes})"
            )
        collections = (
            ("memory", offer.memory_handles),
            ("data event", offer.data_event_handles),
            ("acknowledgement event", offer.acknowledgement_event_handles),
        )
        for label, handles in collections:
            if len(handles) != self._slot_count or any(
                not isinstance(handle, bytes) or not handle for handle in handles
            ):
                self._protocol_failure(
                    f"{label} handles must contain {self._slot_count} "
                    "non-empty byte strings"
                )
        if offer.stream_signals_supported != self._stream_signals_supported:
            self._protocol_failure(
                "CUDA IPC stream-signal capability mismatch between peers: "
                f"local={self._stream_signals_supported}, "
                f"peer={offer.stream_signals_supported}"
            )
        if offer.stream_signals_supported:
            handles = offer.stream_signal_handles
            if len(handles) != self._slot_count or any(
                not isinstance(handle, bytes) or not handle for handle in handles
            ):
                self._protocol_failure(
                    "stream signal handles must contain "
                    f"{self._slot_count} non-empty byte strings"
                )
            self._stream_signals_enabled = True
        elif offer.stream_signal_handles:
            self._protocol_failure(
                "peer advertised stream signal handles without stream signal support"
            )
