"""Read-only Linux RDMA inventory and a proposed native adapter boundary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Port:
    device: str
    port: int
    state: str
    link_layer: str


def rdma_ports(root: Path = Path("/sys/class/infiniband")) -> list[Port]:
    """Report local ports only. An active port cannot prove peer DMA support."""
    ports = []
    for path in sorted(root.glob("*/ports/[0-9]*")):
        try:
            state = (path / "state").read_text().strip()
            layer = (path / "link_layer").read_text().strip()
        except FileNotFoundError:
            continue  # Removed between enumeration and read.
        ports.append(Port(path.parent.parent.name, int(path.name), state, layer))
    return ports


@dataclass(frozen=True)
class DeviceRing:
    """Non-owning process-local device pointers for an external bridge."""

    data: int
    flags: int
    stride: int
    slots: int


class RdmaBridge(Protocol):
    """Future adapter owns registration and completion signaling, never allocations."""

    def bind(self, port: Port, rx: DeviceRing, tx: DeviceRing) -> None:
        """Validate device reachability, geometry and flag semantics before binding."""
        ...

    def start(self) -> None:
        """Enable delivery only after the device service is ready."""
        ...

    def close(self) -> None:
        """Quiesce DMA and deregister before the caller releases the rings."""
        ...
