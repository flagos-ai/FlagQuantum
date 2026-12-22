"""Compare NCCL P2P and CUDA IPC exchanges with the same dependency chain."""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import time

import torch
import torch.distributed as dist
from cuda.bindings import runtime as rt

ITERATIONS = 70
COUNT = 1 << 15
SLOT_BYTES = COUNT * 4
SEND_SLOT = 0
INCOMING_SLOT = 2
HANDLE_BYTES = 64


def checked(result: object, name: str):
    if isinstance(result, tuple):
        error, *values = result
        if int(error) != 0:
            raise RuntimeError(f"{name} failed with {error}")
        return values[0] if len(values) == 1 else values
    if int(result) != 0:
        raise RuntimeError(f"{name} failed with {result}")
    return None


def pack_handle(handle: object) -> bytes:
    return ctypes.string_at(handle.getPtr(), HANDLE_BYTES)


def unpack_mem(raw: bytes) -> object:
    handle = rt.cudaIpcMemHandle_t()
    ctypes.memmove(handle.getPtr(), raw, len(raw))
    return handle


def unpack_event(raw: bytes) -> object:
    handle = rt.cudaIpcEventHandle_t()
    ctypes.memmove(handle.getPtr(), raw, len(raw))
    return handle


class IpcTransport:
    def __init__(
        self,
        rank: int,
        world: int,
        device: torch.device,
        stream: int,
        submission_flags: memoryview,
    ) -> None:
        self.rank = rank
        self.world = world
        self.device = device
        self.stream = stream
        self.submission_flags = submission_flags
        self.expected: dict[tuple[int, int, str], int] = {}
        self.buffer = torch.empty((4, COUNT), dtype=torch.float32, device=device)
        mem_handle = checked(
            rt.cudaIpcGetMemHandle(self.buffer.data_ptr()), "cudaIpcGetMemHandle"
        )
        mem_payload = pack_handle(mem_handle)
        gathered_mem = [None] * world
        dist.all_gather_object(gathered_mem, mem_payload)

        self.mapped: dict[int, int] = {}
        for peer in (rank - 1, rank + 1):
            if 0 <= peer < world:
                mapped = checked(
                    rt.cudaIpcOpenMemHandle(
                        unpack_mem(gathered_mem[peer]),
                        rt.cudaIpcMemLazyEnablePeerAccess,
                    ),
                    "cudaIpcOpenMemHandle",
                )
                self.mapped[peer] = int(mapped)

        self.events: dict[tuple[int, str], object] = {}
        local_handles: dict[tuple[int, str], bytes] = {}
        flags = int(rt.cudaEventInterprocess) | int(rt.cudaEventDisableTiming)
        for direction in ("input", "return"):
            for step in range(ITERATIONS):
                event = checked(
                    rt.cudaEventCreateWithFlags(flags), "cudaEventCreateWithFlags"
                )
                handle = checked(
                    rt.cudaIpcGetEventHandle(event), "cudaIpcGetEventHandle"
                )
                key = (step, direction)
                self.events[key] = event
                local_handles[key] = pack_handle(handle)
        gathered_events = [None] * world
        dist.all_gather_object(gathered_events, local_handles)

        self.imported: dict[tuple[int, int, str], object] = {}
        for peer in (rank - 1, rank + 1):
            if not 0 <= peer < world:
                continue
            for step in range(ITERATIONS):
                for direction in ("input", "return"):
                    event = checked(
                        rt.cudaIpcOpenEventHandle(
                            unpack_event(gathered_events[peer][(step, direction)])
                        ),
                        "cudaIpcOpenEventHandle",
                    )
                    self.imported[(peer, step, direction)] = event

    def peer_slot(self, peer: int, slot: int) -> int:
        return self.mapped[peer] + slot * SLOT_BYTES

    def copy_to_peer(
        self,
        peer: int,
        destination_slot: int,
        source_slot: int,
        *,
        destination_device: int,
    ) -> None:
        src = self.buffer[source_slot].data_ptr()
        dst = self.peer_slot(peer, destination_slot)
        checked(
            rt.cudaMemcpyPeerAsync(
                dst,
                destination_device,
                src,
                self.rank,
                SLOT_BYTES,
                self.stream,
            ),
            "cudaMemcpyPeerAsync",
        )

    def flag_index(self, rank: int, step: int, direction: str) -> int:
        kind = 0 if direction == "input" else 1
        return (rank * 2 + kind) * ITERATIONS + step

    def record(self, step: int, direction: str) -> None:
        checked(
            rt.cudaEventRecord(self.events[(step, direction)], self.stream),
            "cudaEventRecord",
        )
        index = self.flag_index(self.rank, step, direction)
        self.submission_flags[index] = int(self.submission_flags[index]) + 1

    def wait(self, peer: int, step: int, direction: str) -> None:
        key = (peer, step, direction)
        expected = self.expected.get(key, 0) + 1
        self.expected[key] = expected
        index = self.flag_index(peer, step, direction)
        while int(self.submission_flags[index]) < expected:
            pass
        checked(
            rt.cudaStreamWaitEvent(
                self.stream, self.imported[(peer, step, direction)], 0
            ),
            "cudaStreamWaitEvent",
        )

    def serial(self) -> None:
        rank, world = self.rank, self.world
        for step in range(ITERATIONS):
            for link in range(world - 1):
                if rank == link + 1:
                    self.copy_to_peer(
                        link,
                        INCOMING_SLOT,
                        SEND_SLOT,
                        destination_device=link,
                    )
                    self.record(step, "input")
                if rank == link:
                    self.wait(link + 1, step, "input")
                    self.buffer[INCOMING_SLOT].add_(rank + 1)
                    self.copy_to_peer(
                        link + 1,
                        SEND_SLOT,
                        INCOMING_SLOT,
                        destination_device=link + 1,
                    )
                    self.record(step, "return")
                if rank == link + 1:
                    self.wait(link, step, "return")

    def parallel(self) -> None:
        rank, world = self.rank, self.world
        for step in range(ITERATIONS):
            if rank > 0:
                self.copy_to_peer(
                    rank - 1,
                    INCOMING_SLOT,
                    SEND_SLOT,
                    destination_device=rank - 1,
                )
                self.record(step, "input")
            if rank + 1 < world:
                self.wait(rank + 1, step, "input")
                self.buffer[INCOMING_SLOT].add_(rank + 1)
                self.copy_to_peer(
                    rank + 1,
                    SEND_SLOT,
                    INCOMING_SLOT,
                    destination_device=rank + 1,
                )
                self.record(step, "return")
            if rank > 0:
                self.wait(rank - 1, step, "return")

    def close(self) -> None:
        for event in self.events.values():
            checked(rt.cudaEventDestroy(event), "cudaEventDestroy")
        for event in self.imported.values():
            checked(rt.cudaEventDestroy(event), "cudaEventDestroy")
        for mapped in self.mapped.values():
            checked(rt.cudaIpcCloseMemHandle(mapped), "cudaIpcCloseMemHandle")


def nccl_serial(rank: int, world: int, buffer: torch.Tensor) -> None:
    for _ in range(ITERATIONS):
        for link in range(world - 1):
            if rank == link + 1:
                work = dist.isend(buffer[SEND_SLOT], dst=link)
                work.block_current_stream()
            if rank == link:
                work = dist.irecv(buffer[INCOMING_SLOT], src=link + 1)
                work.block_current_stream()
                buffer[INCOMING_SLOT].add_(rank + 1)
                work = dist.isend(buffer[INCOMING_SLOT], dst=link + 1)
                work.block_current_stream()
            if rank == link + 1:
                work = dist.irecv(buffer[SEND_SLOT], src=link)
                work.block_current_stream()


def expected_send(rank: int) -> torch.Tensor:
    return torch.full(
        (COUNT,),
        float(rank * 1000 + 1 + ITERATIONS * rank),
        dtype=torch.float32,
        device=torch.device("cuda", torch.cuda.current_device()),
    )


def main() -> None:
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    stream = torch.cuda.current_stream(device).cuda_stream

    flag_path = os.environ.get("IPC_FLAG_PATH", "/dev/shm/fq-mps-ipc-exchange-flags")
    flag_bytes = world * 2 * ITERATIONS * 8
    if rank == 0:
        fd = os.open(flag_path, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
        os.ftruncate(fd, flag_bytes)
        os.close(fd)
    dist.barrier()
    flag_fd = os.open(flag_path, os.O_RDWR)
    flag_mmap = mmap.mmap(flag_fd, flag_bytes)
    submission_flags = memoryview(flag_mmap).cast("Q")
    ipc = IpcTransport(rank, world, device, stream, submission_flags)
    nccl_buffer = torch.empty((4, COUNT), dtype=torch.float32, device=device)
    initial = rank * 1000 + 1

    def reset() -> None:
        nccl_buffer[SEND_SLOT].fill_(initial)
        ipc.buffer[SEND_SLOT].fill_(initial)
        torch.cuda.synchronize(device)

    methods = {
        "nccl_serial": lambda: nccl_serial(rank, world, nccl_buffer),
        "ipc_serial": ipc.serial,
        "ipc_parallel": ipc.parallel,
    }
    order = os.environ.get("IPC_METHOD_ORDER", ",".join(methods)).split(",")
    if len(order) != len(methods) or set(order) != set(methods):
        raise ValueError(f"invalid IPC_METHOD_ORDER: {order}")
    results: dict[str, dict[str, object]] = {}
    for name in order:
        method = methods[name]
        reset()
        method()
        torch.cuda.synchronize(device)
        dist.barrier()
        samples = []
        for _ in range(5):
            reset()
            dist.barrier()
            started = time.perf_counter()
            method()
            torch.cuda.synchronize(device)
            dist.barrier()
            samples.append((time.perf_counter() - started) * 1e3)
            target = (
                ipc.buffer[SEND_SLOT]
                if name.startswith("ipc_")
                else nccl_buffer[SEND_SLOT]
            )
            torch.testing.assert_close(target, expected_send(rank), rtol=0, atol=0)
            dist.barrier()
        results[name] = {
            "median_ms": sorted(samples)[len(samples) // 2],
            "samples_ms": samples,
        }

    gathered = [None] * world
    dist.all_gather_object(gathered, results)
    if rank == 0:
        print(
            json.dumps({"method_order": order, "ranks": gathered}, indent=2),
            flush=True,
        )
    ipc.close()
    submission_flags.release()
    flag_mmap.close()
    os.close(flag_fd)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
