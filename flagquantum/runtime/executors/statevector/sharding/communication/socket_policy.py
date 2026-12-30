"""Choose transport once, before NCCL starts in a dedicated SV forward worker."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

import torch
import torch.distributed as dist
from torch.distributed.rendezvous import rendezvous

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
    _dependencies,
)
from flagquantum.runtime.executors.statevector.sharding.planning.policy import (
    is_matrix_gate,
    literal_forward_program,
)

_CUMEM = "NCCL_CUMEM_ENABLE"
_PEER_CHANNELS = "NCCL_NCHANNELS_PER_NET_PEER"
_SETTINGS = {
    "NCCL_SOCKET_NTHREADS": "2",
    "NCCL_NSOCKS_PERTHREAD": "1",
    "FQ_STATEVECTOR_JOINT_EXCHANGE": "0",
    "FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS": "off",
}


def _requires_exchange(ir: CircuitIR, bits: int) -> bool:
    """Rule out a free projected prefix followed by a fixed host qubit."""
    graph = _dependencies(ir, bits, cross_node=True)
    graph = graph.commuting or graph
    full = (1 << len(ir.instructions)) - 1
    roots = [graph.blocked(w, full) for w in range(ir.n_wires)]
    # The unfinished suffix contains the union of the initial rank cones.
    # Allow any host qubit after projection and unlimited local swaps. If
    # enough roots avoid its blocking gates, keep the ordinary schedule.
    return all(
        sum(not (root & uses) for root in roots) < bits for uses in graph.blocking_uses
    )


def _roce_ports(
    dev: Path = Path("/dev/infiniband"), sysfs: Path = Path("/sys/class")
) -> bool:
    """Check for four accessible active Ethernet HCAs, without selecting a backend."""
    active = set()
    try:
        for node in dev.glob("uverbs*"):
            if not os.access(node, os.R_OK | os.W_OK):
                continue
            name = (
                (sysfs / "infiniband_verbs" / node.name / "ibdev").read_text().strip()
            )
            if not name.startswith("mlx5_") or "/" in name:
                continue
            port = sysfs / "infiniband" / name / "ports" / "1"
            if (port / "state").read_text().strip() == "4: ACTIVE" and (
                port / "link_layer"
            ).read_text().strip() == "Ethernet":
                active.add(name)
                if len(active) >= 4:
                    return True
    except (OSError, UnicodeError):
        return False
    return False


def _allocator_configured() -> bool:
    """Leave explicit transport and allocator policies under operator control."""
    # CUDA images advertise the installed version even without user tuning.
    if any(
        k != "NCCL_VERSION" and k.startswith(("NCCL_", "FQ_STATEVECTOR_"))
        for k in os.environ
    ):
        return True
    try:
        for path in (Path("/etc/nccl.conf"), Path.home() / ".nccl.conf"):
            try:
                path.stat()
            except FileNotFoundError:
                continue
            return True
    except (OSError, RuntimeError):
        return True
    return False


def _vote(
    ir: CircuitIR,
    world: int,
    local: int,
    gpu: str,
    *,
    socket_job: bool,
    detect: bool = False,
) -> str:
    if (
        world == local == 8
        and "A800" in gpu
        and ir.n_wires == 32
        and not socket_job
        and not detect
    ):
        if _allocator_configured():
            return "override"
        if (
            ir.dtype != "complex64"
            or not literal_forward_program(ir)
            or not all(is_matrix_gate(g) for g in ir.instructions)
        ):
            return "program"
        return "cuda_malloc" if _requires_exchange(ir, 3) else "local_possible"
    if world not in (4, 8) or world != 2 * local or "A800" not in gpu:
        return "topology"
    if any(
        k.startswith("FQ_STATEVECTOR_") or k in _SETTINGS or k == _PEER_CHANNELS
        for k in os.environ
    ):
        return "override"
    network = os.getenv("NCCL_NET", "")
    if network and network.lower() != "socket":
        return "network"
    if (
        ir.dtype != "complex64"
        or not 26 <= ir.n_wires <= 28
        or not literal_forward_program(ir)
        or not all(is_matrix_gate(g) for g in ir.instructions)
    ):
        return "program"
    if not _requires_exchange(ir, world.bit_length() - 1):
        return "local_possible"
    if not network and not socket_job:
        if detect and not any(k.startswith("NCCL_DEBUG") for k in os.environ):
            return "probe"
        if (
            not detect
            and world == 8
            and ir.n_wires == 26
            and not any(
                k.startswith(
                    ("NCCL_IB_", "NCCL_NET_", "NCCL_P2P_", "NCCL_MIN_", "NCCL_MAX_")
                )
                for k in os.environ
            )
            and _roce_ports()
        ):
            return "roce_channels"
        return "unconfirmed"
    return "socket"


def _network(log: Path) -> str:
    """Accept only explicit selection by the live communicator."""
    try:
        with log.open("rb") as stream:
            networks = {
                match[1]
                for line in stream
                if (match := re.search(rb"NCCL INFO Using network ([^\r\n]+)", line))
            }
    except OSError:
        return "unconfirmed"
    if networks == {b"Socket"}:
        return "socket_detected"
    return "network" if networks else "unconfirmed"


@contextmanager
def _settings(values: dict[str, str]) -> Iterator[None]:
    previous = {k: os.getenv(k) for k in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def _trace(enabled: bool) -> Iterator[Path | None]:
    """Capture only a dedicated worker's NCCL initialization and network log."""
    if not enabled:
        yield None
        return
    try:
        directory = TemporaryDirectory(prefix="fq-nccl-")
    except OSError:
        yield None
        return
    with directory:
        log = Path(directory.name) / "network.log"
        if "%" in str(log):
            # NCCL expands percent escapes in file names.
            yield None
            return
        with _settings(
            {
                "NCCL_DEBUG": "INFO",
                "NCCL_DEBUG_SUBSYS": "INIT,NET",
                "NCCL_DEBUG_FILE": str(log),
            }
        ):
            try:
                yield log
            finally:
                # NCCL can retain the log descriptor until process exit.
                # Surface warnings even when group construction failed.
                try:
                    with log.open(errors="replace") as stream:
                        for line in stream:
                            if "NCCL WARN" in line:
                                sys.stderr.write(line)
                except OSError:
                    pass


class _VoteStore(Protocol):
    """Rendezvous operations used to agree on the transport policy."""

    def set(self, key: str, value: str, /) -> None: ...

    def multi_get(self, keys: list[str], /) -> list[bytes]: ...


def _agree(
    store: _VoteStore, rank: int, world: int, vote: str, phase: str = "policy"
) -> str:
    keys = [f"fq-sv-transport/{phase}/{i}" for i in range(world)]
    store.set(keys[rank], vote)
    votes = {v.decode() for v in store.multi_get(keys)}
    return vote if votes == {vote} else "mixed"


@contextmanager
def forward_group(
    ir: CircuitIR,
    device: torch.device,
    *,
    socket_job: bool = False,
    automatic: bool = True,
    detect: bool = False,
    timeout: timedelta = timedelta(seconds=300),
) -> Iterator[str]:
    """Own one torchrun NCCL group for one repeated, forward-only workload.

    Call once per fresh worker before any NCCL use. All ranks must use this
    context. Set socket_job only for a known Socket deployment. Never wrap
    training, concurrent threads or mixed programs in this context.
    """
    if dist.is_initialized():
        raise RuntimeError("forward_group requires a fresh torchrun worker")
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.getenv("LOCAL_WORLD_SIZE", str(world)))
    choice = "standard"
    kwargs: dict[str, Any] = {}
    if world in (4, 8):
        # Exchange votes on the rendezvous store before creating a communicator.
        # Use the same store for NCCL so rank zero binds the port only once.
        workers = rendezvous("env://", timeout=timeout)
        store, rank, world = next(workers)
        store.set_timeout(timeout)
        vote = (
            _vote(
                ir,
                world,
                local,
                torch.get_device_module(device).get_device_name(device),
                socket_job=socket_job,
                detect=detect,
            )
            if automatic
            else "standard"
        )
        choice = _agree(store, rank, world, vote)
        kwargs.update(store=store, rank=rank, world_size=world)
    with _trace(choice == "probe") as log:
        if choice == "probe":
            choice = _agree(
                store, rank, world, "probe" if log else "unconfirmed", "trace"
            )
        # Socket helper counts are consumed at init. They never force a
        # transport. Delay SV routing changes until network consensus.
        helpers = {k: v for k, v in _SETTINGS.items() if k.startswith("NCCL_")}
        routing = {k: v for k, v in _SETTINGS.items() if k.startswith("FQ_")}
        values = (
            _SETTINGS if choice == "socket" else helpers if choice == "probe" else {}
        )
        if choice == "roce_channels":
            values = {_PEER_CHANNELS: "4"}
        elif choice == "cuda_malloc":
            values = {_CUMEM: "0"}
        with _settings(values):
            dist.init_process_group("nccl", device_id=device, timeout=timeout, **kwargs)
            try:
                if choice == "probe" and log is not None:
                    choice = _agree(store, rank, world, _network(log), "network")
                with _settings(routing if choice == "socket_detected" else {}):
                    yield choice
            finally:
                dist.destroy_process_group()
