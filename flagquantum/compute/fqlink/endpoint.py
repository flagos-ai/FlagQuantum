"""Experimental GPU-owned RoCEv2 RC/UC SEND/RECV sessions with 64-byte slots."""

from __future__ import annotations

import re
import shlex
import struct
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from ipaddress import IPv6Address
from typing import IO, Literal

from flagquantum.compute import realtime as rt

Role = Literal["send", "receive", "rpc", "serve"]
_RECORD = struct.Struct("<QQ64s")
_MAX_BATCH = 65536
_UC_BATCH = 256
QueueType = Literal["rc", "uc"]


@dataclass(frozen=True)
class RoceAddress:
    gid: IPv6Address
    qpn: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.gid, IPv6Address)
            or self.gid.scope_id is not None
            or self.gid.is_unspecified
            or self.gid.is_multicast
            or type(self.qpn) is not int
            or not 1 <= self.qpn <= 0xFFFFFF
        ):
            raise ValueError("expected a unicast GID and 24-bit nonzero QPN")


@dataclass(frozen=True)
class FpgaEndpoint:
    """Board-specific control hooks. The role describes the FPGA side.

    Connect provisions the board with our address and returns its address.
    Start arms a batch or triggers the board's transmitter. Neither callback
    runs in the per-message loop. The caller owns the board lifetime.
    """

    role: Role
    connect: Callable[[RoceAddress], RoceAddress]
    start: Callable[[int], None]

    def __post_init__(self) -> None:
        if self.role not in ("send", "receive", "rpc", "serve"):
            raise ValueError("unsupported FPGA role")
        if not callable(self.connect) or not callable(self.start):
            raise TypeError("board connection and batch hooks are required")


@dataclass(frozen=True)
class GpuEndpoint:
    """An installed FQLink native peer on Linux, optionally reached via SSH."""

    executable: str
    device: str
    gpu: int
    gid_index: int
    host: str | None = None

    def command(self, role: Role, qp_type: QueueType = "rc") -> list[str]:
        if qp_type not in ("rc", "uc") or (
            qp_type == "uc" and role not in ("send", "receive")
        ):
            raise ValueError("UC supports one-way SEND/RECV only")
        if (
            not self.executable.startswith("/")
            or not re.fullmatch(r"[a-zA-Z0-9_.-]+", self.device)
            or type(self.gpu) is not int
            or self.gpu < 0
            or type(self.gid_index) is not int
            or not 0 <= self.gid_index <= 255
        ):
            raise ValueError("invalid executable, device, GPU or GID index")
        cmd = [
            "timeout",
            "-k",
            "5",
            "300",
            "env",
            "CUDA_DEVICE_ORDER=PCI_BUS_ID",
            "MLX5_SCATTER_TO_CQE=0",
            f"CUDA_VISIBLE_DEVICES={self.gpu}",
            self.executable,
            role,
            "device",
            self.device,
            str(self.gid_index),
            "1",
            str(rt.function_id("echo")),
            str(rt.function_id("majority_decode")),
            "endpoint_uc" if qp_type == "uc" else "endpoint",
        ]
        if self.host is None:
            return cmd
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.host):
            raise ValueError("invalid SSH alias")
        return [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=2",
            self.host,
            shlex.join(cmd),
        ]


@dataclass(frozen=True)
class Sample:
    """Two local GPU timer readings and the corresponding slot."""

    start_ns: int
    end_ns: int
    slot: bytes


class _Peer:
    def __init__(self, config: GpuEndpoint, role: Role, qp_type: QueueType) -> None:
        self.process = subprocess.Popen(
            config.command(role, qp_type), stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        assert self.process.stdin and self.process.stdout
        self.writer: IO[bytes] = self.process.stdin
        self.reader: IO[bytes] = self.process.stdout

    def address(self) -> RoceAddress:
        fields = self.reader.readline(128).decode("ascii").split()
        if len(fields) != 2:
            raise RuntimeError("native peer did not announce a GID and QPN")
        gid, qpn = fields
        return RoceAddress(IPv6Address(gid), int(qpn))

    def write(self, data: bytes) -> None:
        self.writer.write(data)
        self.writer.flush()

    def connect(self, addr: RoceAddress) -> None:
        if not isinstance(addr, RoceAddress):
            raise TypeError("connect must return a RoceAddress")
        self.write(f"{addr.gid} {addr.qpn}\n".encode())

    def expect(self, message: bytes) -> None:
        if self.reader.readline(128) != message + b"\n":
            raise RuntimeError(f"native peer failed before {message!r}")

    def results(self, count: int) -> tuple[Sample, ...]:
        data = self.reader.read(count * _RECORD.size)
        if len(data) != count * _RECORD.size:
            raise RuntimeError("incomplete native completion report")
        rows = tuple(Sample(*r) for r in _RECORD.iter_unpack(data))
        if any(r.end_ns < r.start_ns for r in rows):
            raise RuntimeError("invalid GPU timer interval")
        return rows

    def close(self) -> None:
        try:
            self.writer.close()
        except BrokenPipeError:
            pass
        self.reader.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class _Session:
    slot_size = 64

    def __init__(
        self,
        local: GpuEndpoint,
        peer: GpuEndpoint | FpgaEndpoint,
        role: Role,
        opposite: Role,
        qp_type: QueueType | None,
    ) -> None:
        if isinstance(peer, FpgaEndpoint) and peer.role != opposite:
            raise ValueError(f"FPGA must support {opposite}")
        if qp_type is None:
            qp_type = (
                "uc"
                if isinstance(peer, FpgaEndpoint) and role in ("send", "receive")
                else "rc"
            )
        if qp_type not in ("rc", "uc") or (
            qp_type == "uc" and role in ("rpc", "serve")
        ):
            raise ValueError("UC supports one-way SEND/RECV only")
        self.qp_type: QueueType = qp_type
        self._local = local
        self._peer = peer
        self._role = role
        self._opposite = opposite
        self._workers: list[_Peer] = []
        self.samples: tuple[Sample, ...] = ()
        self.peer_samples: tuple[Sample, ...] = ()
        self.completed = 0

    def statistics(self) -> dict[str, int | str]:
        """Session completions and latest local GPU intervals, in nanoseconds."""
        report: dict[str, int | str] = {
            "role": self._role,
            "qp_type": self.qp_type,
            "completed": self.completed,
            "batch_size": len(self.samples),
            "interval": {
                "send": "submit_to_send_completion",
                "rpc": "submit_to_both_completions",
                "receive": "receive_copy_and_rearm",
                "serve": "receive_copy_dispatch_and_post",
            }[self._role],
        }
        if self.samples:
            values = sorted(row.end_ns - row.start_ns for row in self.samples)
            for percentile in (50, 99, 100):
                report[f"p{percentile}_ns"] = values[
                    (len(values) * percentile - 1) // 100
                ]
        return report

    def _open(self) -> None:
        if self._workers:
            raise RuntimeError("session already open")
        self.completed = 0
        self.samples = self.peer_samples = ()
        try:
            local = _Peer(self._local, self._role, self.qp_type)
            self._workers.append(local)
            address = local.address()
            if isinstance(self._peer, GpuEndpoint):
                remote = _Peer(self._peer, self._opposite, self.qp_type)
                self._workers.append(remote)
                local.connect(remote.address())
                remote.connect(address)
            else:
                local.connect(self._peer.connect(address))
            for worker in self._workers:
                worker.expect(b"connected")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        while self._workers:
            self._workers.pop().close()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _batch(self, count: int, slots: Sequence[bytes] = ()) -> None:
        if not self._workers:
            raise RuntimeError("session is closed")
        limit = _UC_BATCH if self.qp_type == "uc" else _MAX_BATCH
        if type(count) is not int or not 1 <= count <= limit:
            raise ValueError(f"expected 1 to {limit} slots")
        slots = tuple(slots)
        if len(slots) != (count if self._role in ("send", "rpc") else 0):
            raise ValueError("inconsistent batch size")
        if any(not isinstance(s, bytes) or len(s) != 64 for s in slots):
            raise ValueError("expected full 64-byte slots")
        self.samples = self.peer_samples = ()
        header = f"{count}\n".encode()
        try:
            local = self._workers[0]
            local.write(header + b"".join(slots))
            if len(self._workers) == 2:
                self._workers[1].write(header)
            for worker in self._workers:
                worker.expect(b"ready")
            if isinstance(self._peer, FpgaEndpoint):
                if self._role in ("send", "rpc"):
                    self._peer.start(count)
                local.write(b"go\n")
                if self._role in ("receive", "serve"):
                    self._peer.start(count)
            else:
                self._workers[1].write(b"go\n")
                local.write(b"go\n")
            rows = local.results(count)
            if len(self._workers) == 2:
                received = self._workers[1].results(count)
                if any(r.slot != s for r, s in zip(received, slots, strict=True)):
                    raise RuntimeError("emulated receiver payload mismatch")
                self.peer_samples = received
            self.samples = rows
            self.completed += count
        except BaseException:
            self.close()
            raise


class GpuSender(_Session):
    """Single-producer sender. Enable rpc to use as a Controller transport."""

    def __init__(
        self,
        local: GpuEndpoint,
        peer: GpuEndpoint | FpgaEndpoint,
        *,
        rpc: bool = False,
        qp_type: QueueType | None = None,
    ) -> None:
        super().__init__(
            local,
            peer,
            "rpc" if rpc else "send",
            "serve" if rpc else "receive",
            qp_type,
        )

    def __enter__(self) -> GpuSender:
        self._open()
        return self

    def send(self, payload: bytes) -> None:
        """Send one echo request carrying up to 40 bytes with a session sequence ID."""
        header = rt.RPCHeader(rt.function_id("echo"), len(payload), self.completed)
        self.send_slots([rt.frame_request(header, payload, slot_size=self.slot_size)])

    def send_slots(self, slots: Sequence[bytes]) -> None:
        """Send exact application slots without awaiting application replies."""
        if self._role != "send":
            raise ValueError("use exchange for RPC")
        self._batch(len(slots), slots)

    def exchange(self, frames: Sequence[bytes]) -> list[bytes]:
        """Return complete reply slots. Controller checks status and correlation."""
        if self._role != "rpc":
            raise ValueError("one-way sessions cannot receive replies")
        self._batch(len(frames), frames)
        return [row.slot for row in self.samples]


class GpuReceiver(_Session):
    """Receive from a transmitting board, optionally replying on the GPU."""

    def __init__(
        self,
        local: GpuEndpoint,
        peer: FpgaEndpoint,
        *,
        serve: bool = False,
        qp_type: QueueType | None = None,
    ) -> None:
        if not isinstance(peer, FpgaEndpoint):
            raise TypeError("receiver requires an external transmitting FPGA endpoint")
        super().__init__(
            local,
            peer,
            "serve" if serve else "receive",
            "rpc" if serve else "send",
            qp_type,
        )

    def __enter__(self) -> GpuReceiver:
        self._open()
        return self

    def receive(self, count: int) -> list[bytes]:
        self._batch(count)
        return [r.slot for r in self.samples]
