"""Exercise CUDA IPC bootstrap routing across real torchrun GPU ranks.

Every rank sends one deterministic tensor to every other rank in each ordered
scope. Same-host messages must traverse the reusable CUDA IPC transport.
Cross-host messages must remain on the torch.distributed/NCCL fallback.

Launch on one node:

    torchrun --standalone --nproc-per-node=8 \
        -m benchmarks.mps_cuda_ipc_bootstrap_probe --output bootstrap-8.json

Launch across two nodes with eight GPUs each by supplying the usual torchrun
rendezvous arguments and ``--nnodes=2 --nproc-per-node=8``.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.runtime.executors.mps.cuda_ipc_bootstrap import (
    CudaIpcSession,
    CudaIpcTransportConfig,
    bootstrap_cuda_ipc_local_exchange,
    discover_local_cuda_devices,
)
from flagquantum.runtime.executors.mps.cuda_ipc_p2p import (
    CudaIpcMPSTensorTransport,
)
from flagquantum.runtime.executors.mps.p2p_transport import MPSTensorTransport


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-elements", type=_positive_int, default=65_536)
    parser.add_argument("--slot-count", type=_positive_int, default=2)
    parser.add_argument("--slot-bytes", type=_positive_int, default=1024 * 1024)
    parser.add_argument(
        "--max-tensor-bytes",
        type=_positive_int,
        default=64 * 1024 * 1024,
    )
    parser.add_argument("--timeout-seconds", type=_positive_float, default=120.0)
    parser.add_argument("--setup-timeout-seconds", type=_positive_float, default=120.0)
    parser.add_argument("--scopes", type=_positive_int, default=2)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _expected_payload(
    *,
    count: int,
    source_rank: int,
    destination_rank: int,
    scope_index: int,
    device: torch.device,
) -> torch.Tensor:
    indices = torch.arange(count, dtype=torch.int64, device=device)
    real_numerator = (
        indices * (source_rank + 1) + destination_rank * 7 + scope_index * 13
    ) % 101
    imag_numerator = (
        indices * (destination_rank + 3) + source_rank * 5 + scope_index * 17
    ) % 89
    return torch.complex(
        (real_numerator - 50).to(torch.float32),
        (imag_numerator - 44).to(torch.float32),
    )


def _transport_stats(transport: MPSTensorTransport) -> dict[str, int] | None:
    if not isinstance(transport, CudaIpcMPSTensorTransport):
        return None
    return asdict(transport.stats())


def _stats_difference(
    before: dict[str, int],
    after: dict[str, int],
) -> dict[str, int]:
    if before.keys() != after.keys():
        raise AssertionError("CUDA IPC transport statistics fields changed")
    difference: dict[str, int] = {}
    for key, value in after.items():
        delta = int(value) - int(before[key])
        if delta < 0:
            raise AssertionError(
                f"CUDA IPC transport counter {key} moved backwards: {delta}"
            )
        difference[key] = delta
    return difference


def _exchange_payload_totals(session: CudaIpcSession) -> dict[str, int]:
    totals = {
        "payloads_sent": 0,
        "payloads_received": 0,
        "payload_bytes_sent": 0,
        "payload_bytes_received": 0,
    }
    for stats in session.exchange_stats().values():
        totals["payloads_sent"] += int(stats.payloads_sent)
        totals["payloads_received"] += int(stats.payloads_received)
        totals["payload_bytes_sent"] += int(stats.payload_bytes_sent)
        totals["payload_bytes_received"] += int(stats.payload_bytes_received)
    return totals


def _assert_scope_accounting(
    *,
    rank: int,
    scope_index: int,
    local_sends: int,
    local_receives: int,
    remote_sends: int,
    remote_receives: int,
    payload_bytes: int,
    transport_delta: dict[str, int] | None,
    exchange_before: dict[str, int],
    exchange_after: dict[str, int],
) -> None:
    for key in exchange_before:
        if exchange_after[key] < exchange_before[key]:
            raise AssertionError(
                f"CUDA IPC exchange counter {key} moved backwards on rank {rank}"
            )
    exchange_delta = {
        key: exchange_after[key] - exchange_before[key] for key in exchange_after
    }
    expected_exchange = {
        "payloads_sent": local_sends,
        "payloads_received": local_receives,
        "payload_bytes_sent": local_sends * payload_bytes,
        "payload_bytes_received": local_receives * payload_bytes,
    }
    if exchange_delta != expected_exchange:
        raise AssertionError(
            f"scope {scope_index} rank {rank} CUDA IPC exchange accounting "
            f"mismatch: expected={expected_exchange}, actual={exchange_delta}"
        )
    if transport_delta is None:
        if local_sends or local_receives:
            raise AssertionError(
                f"scope {scope_index} rank {rank} had same-host peers without "
                "the CUDA IPC transport"
            )
        return
    expected_transport = {
        "cuda_ipc_messages_sent": local_sends,
        "cuda_ipc_messages_received": local_receives,
        "cuda_ipc_bytes_sent": local_sends * payload_bytes,
        "cuda_ipc_bytes_received": local_receives * payload_bytes,
        "fallback_messages_sent": remote_sends,
        "fallback_messages_received": remote_receives,
        "fallback_bytes_sent": remote_sends * payload_bytes,
        "fallback_bytes_received": remote_receives * payload_bytes,
        "drain_count": 1,
    }
    if transport_delta != expected_transport:
        raise AssertionError(
            f"scope {scope_index} rank {rank} transport accounting mismatch: "
            f"expected={expected_transport}, actual={transport_delta}"
        )


def _run_transfer_scope(
    *,
    scope_index: int,
    rank: int,
    world_size: int,
    hosts: list[str],
    device: torch.device,
    count: int,
    session: CudaIpcSession,
    transport: MPSTensorTransport,
) -> tuple[float, dict[str, Any]]:
    shape = (count,)
    reference = torch.empty(shape, dtype=torch.complex64, device=device)
    local_sends = 0
    local_receives = 0
    remote_sends = 0
    remote_receives = 0
    pending_validation: list[tuple[torch.Tensor, torch.Tensor, int, int]] = []

    transport_before = _transport_stats(transport)
    exchange_before = _exchange_payload_totals(session)
    dist.barrier()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()

    with torch.no_grad():
        for source in range(world_size):
            for destination in range(world_size):
                if source == destination:
                    continue
                same_host = hosts[source] == hosts[destination]
                if same_host and rank == source:
                    local_sends += 1
                elif same_host and rank == destination:
                    local_receives += 1
                elif not same_host and rank == source:
                    remote_sends += 1
                elif not same_host and rank == destination:
                    remote_receives += 1
                dist.barrier()
                if rank == source:
                    payload = _expected_payload(
                        count=count,
                        source_rank=source,
                        destination_rank=destination,
                        scope_index=scope_index,
                        device=device,
                    )
                    transport.send(payload, dst=destination)
                elif rank == destination:
                    received = transport.receive(src=source, reference=reference)
                    expected = _expected_payload(
                        count=count,
                        source_rank=source,
                        destination_rank=destination,
                        scope_index=scope_index,
                        device=device,
                    )
                    pending_validation.append((received, expected, source, destination))
                dist.barrier()

        drain = getattr(transport, "drain", None)
        if callable(drain):
            drain()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - started
    for received, expected, source, destination in pending_validation:
        if received.dtype != torch.complex64 or received.shape != shape:
            raise AssertionError(
                "payload metadata mismatch: "
                f"scope={scope_index}, source={source}, destination={destination}, "
                f"dtype={received.dtype}, shape={tuple(received.shape)}"
            )
        if not torch.equal(received, expected):
            mismatch = (received != expected).nonzero().flatten()[:8].tolist()
            raise AssertionError(
                "payload mismatch: "
                f"scope={scope_index}, source={source}, destination={destination}, "
                f"mismatch_indices={mismatch}"
            )

    transport_after = _transport_stats(transport)
    exchange_after = _exchange_payload_totals(session)
    if transport_before is None or transport_after is None:
        transport_delta = None
    else:
        transport_delta = _stats_difference(transport_before, transport_after)
    payload_bytes = count * reference.element_size()
    _assert_scope_accounting(
        rank=rank,
        scope_index=scope_index,
        local_sends=local_sends,
        local_receives=local_receives,
        remote_sends=remote_sends,
        remote_receives=remote_receives,
        payload_bytes=payload_bytes,
        transport_delta=transport_delta,
        exchange_before=exchange_before,
        exchange_after=exchange_after,
    )
    return elapsed, {
        "local_messages_sent": local_sends,
        "local_messages_received": local_receives,
        "remote_messages_sent": remote_sends,
        "remote_messages_received": remote_receives,
        "payload_bytes": payload_bytes,
        "transport_delta": transport_delta,
        "exchange_payload_delta": {
            key: exchange_after[key] - exchange_before[key] for key in exchange_after
        },
    }


def _session_snapshot(session: CudaIpcSession) -> dict[str, Any] | None:
    snapshot = session.stats()
    return None if snapshot is None else asdict(snapshot)


def main() -> int:
    arguments = parse_args()
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError("launch this probe with torchrun")
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(seconds=max(240.0, arguments.timeout_seconds * 2)),
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} GPUs"
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    local_host = socket.gethostname()

    hosts: list[str | None] = [None] * world_size
    dist.all_gather_object(hosts, local_host)
    resolved_hosts = [str(value) for value in hosts]
    same_host_peers = tuple(
        peer
        for peer, host in enumerate(resolved_hosts)
        if peer != rank and host == local_host
    )

    visible_devices = discover_local_cuda_devices()
    config = CudaIpcTransportConfig(
        slot_count=arguments.slot_count,
        slot_bytes=arguments.slot_bytes,
        max_tensor_bytes=arguments.max_tensor_bytes,
        exchange_timeout_seconds=arguments.timeout_seconds,
        setup_timeout_seconds=arguments.setup_timeout_seconds,
        poll_interval_seconds=0.0005,
    )

    print(
        f"[rank {rank}/{world_size}] phase=bootstrap "
        f"host={local_host} device={local_rank} "
        f"gpu={torch.cuda.get_device_name(device)}",
        flush=True,
    )
    started_bootstrap = time.perf_counter()
    session = bootstrap_cuda_ipc_local_exchange(
        device=device,
        visible_devices=visible_devices,
        host_id=local_host,
        config=config,
    )
    bootstrap_seconds = time.perf_counter() - started_bootstrap
    actual_peers = session.ipc_peer_ranks
    if actual_peers != same_host_peers:
        session.close()
        raise AssertionError(
            "CUDA IPC peer routing mismatch: "
            f"rank={rank}, expected={same_host_peers}, actual={actual_peers}"
        )

    round_times: list[float] = []
    round_stats: list[dict[str, Any]] = []
    with session:
        transport = session.transport()
        if same_host_peers and not isinstance(transport, CudaIpcMPSTensorTransport):
            raise AssertionError(
                "same-host peers exist but session.transport() did not return "
                "CudaIpcMPSTensorTransport"
            )
        if not same_host_peers and isinstance(transport, CudaIpcMPSTensorTransport):
            raise AssertionError(
                "no same-host peers exist but session.transport() returned a "
                "CUDA IPC transport"
            )
        if isinstance(transport, CudaIpcMPSTensorTransport):
            if transport.ipc_peer_ranks != same_host_peers:
                raise AssertionError(
                    "CUDA IPC transport peer mismatch: "
                    f"expected={same_host_peers}, "
                    f"actual={transport.ipc_peer_ranks}"
                )
        for scope_index in range(arguments.scopes):
            elapsed, statistics = _run_transfer_scope(
                scope_index=scope_index,
                rank=rank,
                world_size=world_size,
                hosts=resolved_hosts,
                device=device,
                count=arguments.payload_elements,
                session=session,
                transport=transport,
            )
            round_times.append(elapsed)
            round_stats.append(statistics)
            print(
                f"[rank {rank}/{world_size}] phase=scope "
                f"scope={scope_index + 1}/{arguments.scopes} "
                f"seconds={elapsed:.6f} "
                f"local={statistics['local_messages_sent']}"
                f"/{statistics['local_messages_received']} "
                f"remote={statistics['remote_messages_sent']}"
                f"/{statistics['remote_messages_received']}",
                flush=True,
            )
        dist.barrier()
        preclose_stats = _session_snapshot(session)
        final_transport_stats = _transport_stats(transport)

    final_exchange_stats = _session_snapshot(session)
    if final_exchange_stats is not None:
        if final_exchange_stats["state"] != "closed":
            raise AssertionError(
                f"CUDA IPC exchange did not close: {final_exchange_stats['state']}"
            )
    if final_transport_stats is not None:
        if final_transport_stats["drain_count"] != arguments.scopes:
            raise AssertionError(
                "CUDA IPC transport drain count mismatch: "
                f"expected={arguments.scopes}, "
                f"actual={final_transport_stats['drain_count']}"
            )

    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    record: dict[str, Any] = {
        "rank": rank,
        "world_size": world_size,
        "host": local_host,
        "local_rank": local_rank,
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "visible_devices": [asdict(item) for item in visible_devices],
        "expected_ipc_peers": list(same_host_peers),
        "ipc_peers": list(actual_peers),
        "transport_primitive": transport.communication_primitive,
        "bootstrap_seconds": bootstrap_seconds,
        "scope_seconds": round_times,
        "scope_stats": round_stats,
        "preclose_exchange": preclose_stats,
        "final_exchange": final_exchange_stats,
        "final_transport": final_transport_stats,
        "peak_allocated_bytes": peak_allocated,
        "ok": True,
    }

    gathered: list[dict[str, Any] | None] = [None] * world_size
    dist.all_gather_object(gathered, record)
    dist.barrier()
    if rank == 0:
        records = [item for item in gathered if item is not None]
        if len(records) != world_size:
            raise RuntimeError(
                f"expected {world_size} probe records, received {len(records)}"
            )
        payload = {
            "schema": "flagquantum.mps.cuda_ipc_bootstrap_probe.v2",
            "configuration": {
                "world_size": world_size,
                "payload_elements": arguments.payload_elements,
                "payload_dtype": "torch.complex64",
                "payload_bytes": arguments.payload_elements * 8,
                "slot_count": arguments.slot_count,
                "slot_bytes": arguments.slot_bytes,
                "max_tensor_bytes": arguments.max_tensor_bytes,
                "timeout_seconds": arguments.timeout_seconds,
                "setup_timeout_seconds": arguments.setup_timeout_seconds,
                "scopes": arguments.scopes,
            },
            "ranks": sorted(records, key=lambda item: int(item["rank"])),
        }
        text = json.dumps(payload, indent=2, sort_keys=True)
        if arguments.output is None:
            print(text, flush=True)
        else:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = arguments.output.with_suffix(arguments.output.suffix + ".tmp")
            temporary.write_text(text + "\n", encoding="utf-8")
            temporary.replace(arguments.output)
            print(f"wrote {arguments.output}", flush=True)
    dist.barrier()
    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
