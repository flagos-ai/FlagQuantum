"""Two-process same-host probe for chunked CUDA IPC tensor messages."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import queue
import socket
import sys
import time
import traceback
from dataclasses import asdict
from typing import Any

SLOT_COUNT = 2
SLOT_BYTES = 64 * 1024
MAX_TENSOR_BYTES = 32 * 1024 * 1024
OPERATION_TIMEOUT_SECONDS = 60.0

CASES = (
    {
        "case_id": "small_f32_a_to_b",
        "sender": "a",
        "dtype": "float32",
        "shape": (3, 5),
    },
    {
        "case_id": "small_f64_b_to_a",
        "sender": "b",
        "dtype": "float64",
        "shape": (8, 8),
    },
    {
        "case_id": "complex128_a_to_b",
        "sender": "a",
        "dtype": "complex128",
        "shape": (16, 16),
    },
    {
        "case_id": "multi_chunk_f32_b_to_a",
        "sender": "b",
        "dtype": "float32",
        "shape": (129, 257),
    },
    {
        "case_id": "multi_chunk_f16_a_to_b",
        "sender": "a",
        "dtype": "float16",
        "shape": (256, 256),
    },
    {
        "case_id": "multi_chunk_bf16_b_to_a",
        "sender": "b",
        "dtype": "bfloat16",
        "shape": (257, 257),
    },
    {
        "case_id": "multi_chunk_complex64_a_to_b",
        "sender": "a",
        "dtype": "complex64",
        "shape": (65, 129),
    },
    {
        "case_id": "multi_chunk_i64_b_to_a",
        "sender": "b",
        "dtype": "int64",
        "shape": (33, 257),
    },
    {
        "case_id": "multi_chunk_i32_a_to_b",
        "sender": "a",
        "dtype": "int32",
        "shape": (129, 129),
    },
    {
        "case_id": "multi_chunk_i16_b_to_a",
        "sender": "b",
        "dtype": "int16",
        "shape": (257, 129),
    },
    {
        "case_id": "multi_chunk_i8_a_to_b",
        "sender": "a",
        "dtype": "int8",
        "shape": (513, 129),
    },
    {
        "case_id": "multi_chunk_u8_b_to_a",
        "sender": "b",
        "dtype": "uint8",
        "shape": (511, 129),
    },
    {
        "case_id": "multi_chunk_bool_a_to_b",
        "sender": "a",
        "dtype": "bool",
        "shape": (257, 257),
    },
    {
        "case_id": "large_f64_b_to_a",
        "sender": "b",
        "dtype": "float64",
        "shape": (1024, 2048),
    },
)


def _make_tensor(dtype_name: str, shape: tuple[int, ...], device: str):
    import torch

    dtype = getattr(torch, dtype_name)
    count = math.prod(shape)
    integers = torch.arange(count, dtype=torch.int64, device=device)
    if dtype == torch.bool:
        values = integers % 3 != 0
    elif dtype in (torch.int64, torch.int32, torch.int16, torch.int8):
        values = ((integers % 101) - 50).to(dtype)
    elif dtype == torch.uint8:
        values = (integers % 251).to(dtype)
    elif dtype.is_complex:
        real = (integers % 257).to(torch.float64) * 0.25 - 32.0
        imaginary = (integers % 113).to(torch.float64) * 0.125 - 7.0
        values = torch.complex(real, imaginary).to(dtype)
    else:
        values = ((integers % 257).to(torch.float64) * 0.25 - 32.0).to(dtype)
    return values.reshape(shape)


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
        MAX_TRANSFER_METADATA_BYTES,
        CudaIpcDevice,
        CudaIpcExchange,
    )
    from flagquantum.runtime.executors.mps.cuda_ipc_tensor import (
        CudaIpcTensorTransport,
    )

    exchange = None
    try:
        torch.cuda.set_device(device_index)
        peer_name = "b" if role == "a" else "a"
        local = CudaIpcDevice(
            participant=role,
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
        receive_stream = torch.cuda.Stream(device=torch.device("cuda", device_index))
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
        transport = CudaIpcTensorTransport(
            exchange,
            max_tensor_bytes=MAX_TENSOR_BYTES,
        )
        device = torch.device("cuda", device_index)
        records = []

        for case in CASES:
            dtype_name = case["dtype"]
            shape = case["shape"]
            dtype = getattr(torch, dtype_name)
            logical_bytes = (
                math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            )
            chunk_count = (logical_bytes + SLOT_BYTES - 1) // SLOT_BYTES
            if role == case["sender"]:
                source = _make_tensor(dtype_name, shape, str(device))
                torch.cuda.synchronize(device_index)
                started = time.perf_counter()
                transport.send(
                    source,
                    timeout_seconds=OPERATION_TIMEOUT_SECONDS,
                )
                elapsed = time.perf_counter() - started
                records.append(
                    {
                        "case_id": case["case_id"],
                        "operation": "send",
                        "direction": f"{role}_to_{peer_name}",
                        "dtype": dtype_name,
                        "shape": list(shape),
                        "logical_bytes": logical_bytes,
                        "chunk_count": chunk_count,
                        "elapsed_seconds": elapsed,
                        "ok": True,
                    }
                )
                del source
            else:
                started = time.perf_counter()
                received = transport.receive(
                    device=device,
                    timeout_seconds=OPERATION_TIMEOUT_SECONDS,
                )
                elapsed = time.perf_counter() - started
                expected = _make_tensor(dtype_name, shape, str(device))
                equal = (
                    received.dtype == expected.dtype
                    and tuple(received.shape) == shape
                    and torch.equal(received, expected)
                )
                if not equal:
                    raise AssertionError(
                        "tensor mismatch: "
                        f"role={role}, case={case['case_id']}, "
                        f"dtype={received.dtype}, shape={tuple(received.shape)}"
                    )
                records.append(
                    {
                        "case_id": case["case_id"],
                        "operation": "receive",
                        "direction": f"{peer_name}_to_{role}",
                        "dtype": dtype_name,
                        "shape": list(shape),
                        "logical_bytes": logical_bytes,
                        "chunk_count": chunk_count,
                        "elapsed_seconds": elapsed,
                        "elementwise_equal": bool(equal),
                        "ok": True,
                    }
                )
                del received, expected

        exchange.finish()
        transport_stats = asdict(transport.stats())
        exchange_stats = asdict(exchange.stats())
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
                "metadata_limit_bytes": MAX_TRANSFER_METADATA_BYTES,
                "records": records,
                "transport_stats": transport_stats,
                "exchange_stats": exchange_stats,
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


def _validate_results(results: list[dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    by_role_and_case: dict[tuple[str, str], dict[str, Any]] = {}
    for result in results:
        role = str(result.get("role", ""))
        records = result.get("records", [])
        if len(records) != len(CASES):
            failures.append(
                f"{role} reported {len(records)} cases, expected {len(CASES)}"
            )
        for record in records:
            key = (role, str(record.get("case_id", "")))
            if key in by_role_and_case:
                failures.append(f"duplicate case record for {key}")
            by_role_and_case[key] = record

    for case in CASES:
        sender_role = str(case["sender"])
        receiver_role = "b" if sender_role == "a" else "a"
        sender = by_role_and_case.get((sender_role, str(case["case_id"])))
        receiver = by_role_and_case.get((receiver_role, str(case["case_id"])))
        if sender is None or receiver is None:
            failures.append(f"missing case records for {case['case_id']}")
            continue
        if sender.get("operation") != "send":
            failures.append(f"sender operation mismatch for {case['case_id']}")
        if receiver.get("operation") != "receive":
            failures.append(f"receiver operation mismatch for {case['case_id']}")
        if receiver.get("elementwise_equal") is not True:
            failures.append(f"elementwise mismatch for {case['case_id']}")
        for field in ("dtype", "shape", "logical_bytes", "chunk_count"):
            if sender.get(field) != receiver.get(field):
                failures.append(
                    f"{field} disagreement between endpoints for {case['case_id']}"
                )
        if sender.get("direction") != receiver.get("direction"):
            failures.append(
                f"direction disagreement between endpoints for {case['case_id']}"
            )
        if (
            int(sender.get("chunk_count", 0))
            != (int(sender.get("logical_bytes", 0)) + SLOT_BYTES - 1) // SLOT_BYTES
        ):
            failures.append(f"chunk count mismatch for {case['case_id']}")
        if not sender.get("ok") or not receiver.get("ok"):
            failures.append(f"case failed for {case['case_id']}")
    return failures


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
            name="cuda-ipc-tensor-a",
        ),
        context.Process(
            target=participant_main,
            args=("b", host_id, 1, 0, right_socket, result_queue),
            name="cuda-ipc-tensor-b",
        ),
    ]
    for process in processes:
        process.start()
    left_socket.close()
    right_socket.close()

    for process in processes:
        process.join(timeout=240.0)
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
        except queue.Empty:
            break
    if len(results) != 2:
        failures.append(f"expected 2 participant results, received {len(results)}")
    if any(not item.get("ok") for item in results):
        failures.append("one or more participants failed")
    if not failures:
        failures.extend(_validate_results(results))

    payload = {
        "schema_version": 1,
        "probe": "mps_cuda_ipc_tensor_transport",
        "configuration": {
            "slot_count": SLOT_COUNT,
            "slot_bytes": SLOT_BYTES,
            "max_tensor_bytes": MAX_TENSOR_BYTES,
            "cases": list(CASES),
        },
        "results": sorted(results, key=lambda item: item.get("role", "")),
        "validated_cases": 0 if failures else len(CASES),
        "failures": failures,
    }
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
