"""Two-process same-host CUDA IPC exchange probe for the MPS runtime."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import socket
import sys
import traceback
from dataclasses import asdict


PAYLOAD_COUNTS = (1, 31, 4096, 65536, 262144, 7, 65536)
DTYPE_BYTES = 4
SLOT_COUNT = 2
SLOT_BYTES = max(PAYLOAD_COUNTS) * DTYPE_BYTES
BATCH_SIZE = SLOT_COUNT


def _expected(count: int, sender_offset: float, payload_index: int):
    import torch

    values = torch.arange(count, dtype=torch.float32) * 0.25
    return values + (sender_offset + payload_index)


def participant_main(
    role: str,
    host_id: str,
    device_index: int,
    peer_device_index: int,
    control_socket,
    result_queue,
) -> None:
    import torch

    from flagquantum.runtime.executors.mps.cuda_ipc_control import (
        CudaIpcSocketControlPlane,
    )
    from flagquantum.runtime.executors.mps.cuda_ipc_cuda import CudaIpcCudaRuntime
    from flagquantum.runtime.executors.mps.cuda_ipc_exchange import (
        CudaIpcDevice,
        CudaIpcExchange,
    )

    exchange = None
    try:
        torch.cuda.set_device(device_index)
        local_name = role
        peer_name = "b" if role == "a" else "a"
        local = CudaIpcDevice(
            participant=local_name,
            host_id=host_id,
            device_index=device_index,
        )
        peer = CudaIpcDevice(
            participant=peer_name,
            host_id=host_id,
            device_index=peer_device_index,
        )
        control = CudaIpcSocketControlPlane({peer_name: control_socket})
        runtime = CudaIpcCudaRuntime()
        send_stream = torch.cuda.Stream(device=torch.device("cuda", device_index))
        receive_stream = torch.cuda.Stream(
            device=torch.device("cuda", device_index)
        )
        exchange = CudaIpcExchange(
            runtime,
            control,
            local,
            peer,
            send_stream,
            receive_stream,
            slot_count=SLOT_COUNT,
            slot_bytes=SLOT_BYTES,
            timeout_seconds=30.0,
            poll_interval_seconds=0.0005,
        )

        own_offset = 1000.0 if role == "a" else 2000.0
        peer_offset = 2000.0 if role == "a" else 1000.0
        checked_payloads = 0
        checked_bytes = 0

        for batch_start in range(0, len(PAYLOAD_COUNTS), BATCH_SIZE):
            batch = PAYLOAD_COUNTS[batch_start : batch_start + BATCH_SIZE]
            sources = []
            destinations = []
            for local_index, count in enumerate(batch):
                payload_index = batch_start + local_index
                source = _expected(count, own_offset, payload_index).to(
                    device=f"cuda:{device_index}"
                )
                destination = torch.zeros(
                    count,
                    dtype=torch.float32,
                    device=f"cuda:{device_index}",
                )
                sources.append(source)
                destinations.append(destination)
            torch.cuda.synchronize(device_index)

            send_tickets = [exchange.send(source) for source in sources]
            receive_tickets = [
                exchange.receive(destination) for destination in destinations
            ]
            for ticket in send_tickets:
                exchange.wait(ticket)
            for ticket in receive_tickets:
                exchange.wait(ticket)

            for local_index, count in enumerate(batch):
                payload_index = batch_start + local_index
                expected = _expected(count, peer_offset, payload_index)
                actual = destinations[local_index].cpu()
                if not torch.equal(actual, expected):
                    mismatch = (actual != expected).nonzero().flatten()[:8].tolist()
                    raise AssertionError(
                        "payload mismatch: "
                        f"role={role}, payload={payload_index}, "
                        f"count={count}, mismatch_indices={mismatch}"
                    )
                checked_payloads += 1
                checked_bytes += count * DTYPE_BYTES

        exchange.finish()
        stats = asdict(exchange.stats())
        exchange.close()
        exchange = None
        control_socket.close()
        result_queue.put(
            {
                "role": role,
                "ok": True,
                "device_index": device_index,
                "device_name": torch.cuda.get_device_name(device_index),
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "checked_payloads": checked_payloads,
                "checked_bytes": checked_bytes,
                "stats": stats,
            }
        )
    except BaseException as exc:
        cleanup = None
        if exchange is not None:
            try:
                exchange.close()
            except BaseException as close_exc:
                cleanup = f"{type(close_exc).__name__}: {close_exc}"
        control_socket.close()
        result_queue.put(
            {
                "role": role,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "cleanup": cleanup,
            }
        )


def main() -> int:
    try:
        import torch
        from cuda.bindings import runtime as cuda_runtime

        visible = torch.cuda.device_count()
        binding_version = getattr(cuda_runtime, "__file__", "available")
        print(
            json.dumps(
                {
                    "parent": {
                        "pid": os.getpid(),
                        "host": socket.gethostname(),
                        "visible_devices": visible,
                        "torch": torch.__version__,
                        "torch_cuda": torch.version.cuda,
                        "cuda_bindings": binding_version,
                    }
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if visible < 2:
            raise RuntimeError(f"two CUDA devices required, found {visible}")
    except BaseException:
        traceback.print_exc()
        return 2

    context = mp.get_context("spawn")
    left_socket, right_socket = socket.socketpair()
    host_id = socket.gethostname()
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=participant_main,
            args=("a", host_id, 0, 1, left_socket, result_queue),
            name="cuda-ipc-a",
        ),
        context.Process(
            target=participant_main,
            args=("b", host_id, 1, 0, right_socket, result_queue),
            name="cuda-ipc-b",
        ),
    ]
    for process in processes:
        process.start()
    left_socket.close()
    right_socket.close()

    for process in processes:
        process.join(timeout=120.0)
    failures = []
    for process in processes:
        if process.is_alive():
            failures.append(f"{process.name} timed out")
            process.terminate()
            process.join(timeout=10.0)
        elif process.exitcode != 0:
            failures.append(f"{process.name} exitcode={process.exitcode}")

    results = []
    while True:
        try:
            results.append(result_queue.get(timeout=1.0))
        except Exception:
            break
    payload = {
        "results": sorted(results, key=lambda item: item.get("role", "")),
        "failures": failures,
    }
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    if failures or len(results) != 2 or any(not item.get("ok") for item in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
