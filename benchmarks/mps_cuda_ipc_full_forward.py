"""Compare planned NCCL and reusable same-host CUDA IPC MPS forward paths.

Launch on one node:

    torchrun --standalone --nproc-per-node=8 \
        -m benchmarks.mps_cuda_ipc_full_forward \
        --cases ghz-64 brickwork-32 brickwork-64 --output result.json

Launch across two nodes with eight GPUs each by supplying the usual torchrun
rendezvous arguments and ``--nnodes=2 --nproc-per-node=8``.

``FQ_MPS_PLANNED_EXCHANGE=1`` is enabled for both candidates so the comparison
isolates point-to-point transport. Same-host peers use one reusable CUDA IPC
session, while cross-host peers remain on planned NCCL. The forward executor
drains the injected transport in its finally block, so setup, warmup,
validation, accounting, and cleanup remain outside the timed range.

The accuracy check compares the candidate against the same-precision planned
NCCL path. It is not an independent high-precision reference or a cuQuantum
comparison, and the experiment does not establish scalability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.mps.cuda_ipc_bootstrap import (
    CudaIpcSession,
    CudaIpcTransportConfig,
    bootstrap_cuda_ipc_local_exchange,
    discover_local_cuda_devices,
)
from flagquantum.runtime.executors.mps.cuda_ipc_p2p import (
    CUDA_IPC_TENSOR_PRIMITIVE,
    CudaIpcMPSTensorTransport,
    CudaIpcMPSTransportStats,
)
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)
from flagquantum.runtime.executors.mps.p2p_transport import (
    TORCH_DISTRIBUTED_P2P,
    TORCH_DISTRIBUTED_P2P_PRIMITIVE,
    MPSTensorTransport,
)
from flagquantum.runtime.executors.mps.transport import (
    warmup_mps_neighbor_communicators,
)


@dataclass(frozen=True)
class Case:
    family: str
    wires: int
    depth: int
    cap: int
    seed: int = 302

    @property
    def name(self) -> str:
        return f"{self.family}-{self.wires}-{self.depth}-{self.cap}-{self.seed}"


CASE_BY_ALIAS = {
    "ghz-64": Case("ghz", 64, 1, 2, 302),
    "brickwork-32": Case("brickwork", 32, 14, 32, 302),
    "brickwork-64": Case("brickwork", 64, 16, 64, 302),
}

Gate = tuple[tuple[int, ...], torch.Tensor]
# Unmarked archived runs gathered counters and reduced residual and norm
# separately. The current batch-one runner packs all five words in one row.
_LEGACY_COLLECTIVE_MESSAGES = 3
_CANONICALIZATION_COLLECTIVE_BYTES = 3 * 8 + 8 + 8
_TRANSPORT_COUNTER_NAMES = tuple(
    field for field in CudaIpcMPSTransportStats.__dataclass_fields__
)


def gates_for(case: Case) -> list[Gate]:
    """Construct the fixed complex64 CPU operands for the benchmark cases."""
    real = torch.float32
    dtype = torch.complex64
    rng = torch.Generator().manual_seed(case.seed)
    n = case.wires
    h = torch.tensor([[1, 1], [1, -1]], dtype=dtype) / math.sqrt(2)
    x = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    eye = torch.eye(2, dtype=dtype)
    cx = torch.block_diag(eye, x)
    if case.family == "ghz":
        return [((0,), h)] + [((q, q + 1), cx) for q in range(n - 1)]
    if case.family != "brickwork":
        raise ValueError(f"unsupported benchmark circuit family: {case.family}")
    result: list[Gate] = []
    for layer in range(case.depth):
        for qubit in range(n):
            a, b = torch.randn(2, generator=rng, dtype=real) / 2
            ry = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()]).reshape(2, 2)
            rz = torch.diag(torch.stack([(-1j * b).exp(), (1j * b).exp()]))
            result.append(((qubit,), rz @ ry.to(dtype)))
        for qubit in range(layer % 2, n - 1, 2):
            result.append(((qubit, qubit + 1), cx))
    return result


def gate_digest(gates: list[Gate]) -> str:
    """Bind a timing record to the ordered complex64 gate inputs."""
    digest = hashlib.sha256()
    for wires, matrix in gates:
        if matrix.dtype != torch.complex64 or matrix.shape != (2 ** len(wires),) * 2:
            raise ValueError("expected prebuilt complex64 gate matrices")
        digest.update(json.dumps(wires, separators=(",", ":")).encode("ascii"))
        digest.update(
            matrix.detach()
            .cpu()
            .resolve_conj()
            .contiguous()
            .numpy()
            .astype("<c8", copy=False)
            .tobytes()
        )
    return digest.hexdigest()


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=tuple(CASE_BY_ALIAS),
        default=["ghz-64", "brickwork-32", "brickwork-64"],
    )
    parser.add_argument("--repeats", type=_positive_int, default=10)
    parser.add_argument("--warmups", type=_non_negative_int, default=2)
    parser.add_argument("--slot-count", type=_positive_int, default=2)
    parser.add_argument("--slot-bytes", type=_positive_int, default=1024 * 1024)
    parser.add_argument(
        "--max-tensor-bytes",
        type=_positive_int,
        default=64 * 1024 * 1024,
    )
    parser.add_argument("--timeout-seconds", type=_positive_float, default=120.0)
    parser.add_argument(
        "--setup-timeout-seconds",
        type=_positive_float,
        default=120.0,
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _host_token(host: str) -> str:
    return hashlib.sha256(host.encode()).hexdigest()[:16]


def _make_circuit_ir(case: Case, gates: list[Gate], device: torch.device) -> Any:
    circuit = fq.Circuit(
        case.wires,
        device=device,
        dtype=torch.complex64,
        bsz=1,
    )
    for wires, matrix in gates:
        circuit.any(*wires, matrix=matrix.to(device), name="prebuilt")
    return circuit.to_ir()


def _run_forward(
    ir: Any,
    *,
    case: Case,
    device: torch.device,
    transport: MPSTensorTransport,
) -> Any:
    with torch.no_grad():
        return execute_torch_distributed_mps_forward(
            ir,
            device=device,
            dtype=torch.complex64,
            max_bond=case.cap,
            cutoff=0.0,
            rebalance_threshold=float("inf"),
            p2p_transport=transport,
        )


def _session_snapshot(session: CudaIpcSession) -> dict[str, Any] | None:
    snapshot = session.stats()
    return None if snapshot is None else asdict(snapshot)


def _link_stats(session: CudaIpcSession) -> dict[int, dict[str, int]]:
    snapshot = session.stats()
    if snapshot is None:
        return {}
    return {peer: asdict(link_stats) for peer, link_stats in snapshot.links}


def _exchange_stats(session: CudaIpcSession) -> dict[int, dict[str, float | int]]:
    return {peer: asdict(stats) for peer, stats in session.exchange_stats().items()}


def _transport_stats(
    transport: MPSTensorTransport,
) -> dict[str, int] | None:
    if not isinstance(transport, CudaIpcMPSTensorTransport):
        return None
    return asdict(transport.stats())


def _link_stats_difference(
    before: dict[int, dict[str, int]],
    after: dict[int, dict[str, int]],
) -> dict[int, dict[str, int]]:
    if before.keys() != after.keys():
        raise RuntimeError("CUDA IPC link sets changed during forward execution")
    difference: dict[int, dict[str, int]] = {}
    for peer in sorted(before):
        left = before[peer]
        right = after[peer]
        if left.keys() != right.keys():
            raise RuntimeError(f"CUDA IPC link {peer} changed its statistics fields")
        difference[peer] = {}
        for key, value in right.items():
            if key == "maximum_message_bytes":
                difference[peer][key] = int(value)
            else:
                difference[peer][key] = int(value) - int(left[key])
                if difference[peer][key] < 0:
                    raise RuntimeError(
                        f"CUDA IPC link {peer} counter {key} moved backwards"
                    )
    return difference


def _exchange_stats_difference(
    before: dict[int, dict[str, float | int]],
    after: dict[int, dict[str, float | int]],
) -> dict[int, dict[str, float | int]]:
    if before.keys() != after.keys():
        raise RuntimeError("CUDA IPC exchange link sets changed during forward")
    difference: dict[int, dict[str, float | int]] = {}
    for peer in sorted(before):
        left = before[peer]
        right = after[peer]
        if left.keys() != right.keys():
            raise RuntimeError(
                f"CUDA IPC exchange link {peer} changed its statistics fields"
            )
        difference[peer] = {}
        for key, value in right.items():
            previous = left[key]
            if isinstance(value, int):
                delta: float | int = int(value) - int(previous)
                if delta < 0:
                    raise RuntimeError(
                        f"CUDA IPC exchange link {peer} counter {key} moved backwards"
                    )
            else:
                delta = max(0.0, float(value) - float(previous))
            difference[peer][key] = delta
    return difference


def _transport_stats_difference(
    before: dict[str, int],
    after: dict[str, int],
) -> dict[str, int]:
    if before.keys() != after.keys():
        raise RuntimeError("CUDA IPC transport changed its statistics fields")
    difference: dict[str, int] = {}
    for key, value in after.items():
        delta = int(value) - int(before[key])
        if delta < 0:
            raise RuntimeError(f"CUDA IPC transport counter {key} moved backwards")
        difference[key] = delta
    return difference


def _sum_link_messages(stats: dict[int, dict[str, int]]) -> int:
    return sum(
        int(values["logical_messages_sent"]) + int(values["logical_messages_received"])
        for values in stats.values()
    )


def _sum_link_bytes(stats: dict[int, dict[str, int]]) -> int:
    return sum(
        int(values["payload_bytes_sent"]) + int(values["payload_bytes_received"])
        for values in stats.values()
    )


def _expected_transport_accounting(
    result_accounting: dict[str, Any],
    rank: int,
) -> tuple[int, int]:
    reported_rank = int(result_accounting["rank"])
    if reported_rank != rank:
        raise RuntimeError(
            f"forward result reports rank {reported_rank}, expected {rank}"
        )
    messages_by_rank = tuple(
        int(value) for value in result_accounting["canonicalization_messages_by_rank"]
    )
    bytes_by_rank = tuple(
        int(value) for value in result_accounting["canonicalization_bytes_by_rank"]
    )
    if rank >= len(messages_by_rank) or rank >= len(bytes_by_rank):
        raise RuntimeError("forward result omitted the local canonicalization count")
    layout = result_accounting.get("canonicalization_collective_layout", "legacy")
    if layout == "packed_metrics":
        collective_messages = 1 if len(messages_by_rank) <= 4096 else 2
    elif layout == "legacy":
        collective_messages = _LEGACY_COLLECTIVE_MESSAGES
    else:
        raise RuntimeError(f"unknown canonicalization collective layout: {layout}")
    messages = (
        int(result_accounting["boundary_messages"])
        + int(result_accounting["rebalance_messages"])
        + messages_by_rank[rank]
        - collective_messages
    )
    byte_count = (
        int(result_accounting["boundary_bytes"])
        + int(result_accounting["rebalance_bytes"])
        + bytes_by_rank[rank]
        - _CANONICALIZATION_COLLECTIVE_BYTES
    )
    if (
        messages_by_rank[rank] < collective_messages
        or bytes_by_rank[rank] < _CANONICALIZATION_COLLECTIVE_BYTES
        or messages < 0
        or byte_count < 0
    ):
        raise RuntimeError(
            "forward result reported fewer transport messages than its own "
            f"collective overhead: messages={messages}, bytes={byte_count}"
        )
    return messages, byte_count


def _expected_candidate_primitive(
    cumulative: dict[str, int],
    *,
    fallback_primitive: str = TORCH_DISTRIBUTED_P2P_PRIMITIVE,
) -> str:
    used_ipc = (
        int(cumulative["cuda_ipc_messages_sent"])
        + int(cumulative["cuda_ipc_messages_received"])
        > 0
    )
    used_fallback = (
        int(cumulative["fallback_messages_sent"])
        + int(cumulative["fallback_messages_received"])
        > 0
    )
    primitives: list[str] = []
    if used_ipc:
        primitives.append(CUDA_IPC_TENSOR_PRIMITIVE)
    if used_fallback:
        primitives.append(fallback_primitive)
    return "+".join(primitives) if primitives else "no_point_to_point_transfer"


def _assert_transport_accounting(
    *,
    mode: str,
    rank: int,
    result_accounting: dict[str, Any],
    transport_peer_ranks: tuple[int, ...],
    transport_stats: dict[str, int] | None,
    transport_cumulative: dict[str, int] | None,
    link_stats: dict[int, dict[str, int]],
    single_host: bool,
    expected_ipc_peers: tuple[int, ...],
    cross_host_neighbors: tuple[int, ...],
    fallback_primitive: str = TORCH_DISTRIBUTED_P2P_PRIMITIVE,
) -> None:
    expected_messages, expected_bytes = _expected_transport_accounting(
        result_accounting, rank
    )
    link_messages = _sum_link_messages(link_stats)
    link_bytes = _sum_link_bytes(link_stats)
    primitive = str(result_accounting["communication_primitive"])
    if mode == "default":
        if (
            transport_peer_ranks
            or transport_stats is not None
            or transport_cumulative is not None
        ):
            raise RuntimeError(
                f"rank {rank} default planned NCCL unexpectedly carried a "
                "CUDA IPC transport"
            )
        if link_messages != 0 or link_bytes != 0:
            raise RuntimeError(
                f"rank {rank} default planned NCCL touched CUDA IPC links: "
                f"messages={link_messages}, bytes={link_bytes}"
            )
        if primitive != TORCH_DISTRIBUTED_P2P_PRIMITIVE:
            raise RuntimeError(
                f"rank {rank} default route reported primitive {primitive!r}"
            )
        return
    if mode != "cuda_ipc":
        raise RuntimeError(f"rank {rank} unknown transport mode: {mode}")
    if tuple(sorted(transport_peer_ranks)) != tuple(sorted(expected_ipc_peers)):
        raise RuntimeError(
            f"rank {rank} CUDA IPC transport peers differ from same-host ranks: "
            f"actual={transport_peer_ranks}, expected={expected_ipc_peers}"
        )
    if not expected_ipc_peers:
        if transport_stats is not None or transport_cumulative is not None:
            raise RuntimeError(
                f"rank {rank} has no same-host peers but acquired an IPC route"
            )
        if link_messages != 0 or link_bytes != 0:
            raise RuntimeError(
                f"rank {rank} without same-host peers touched CUDA IPC links"
            )
        if primitive != fallback_primitive:
            raise RuntimeError(
                f"rank {rank} fallback-only route reported primitive {primitive!r}"
            )
        return
    if transport_stats is None or transport_cumulative is None:
        raise RuntimeError(
            f"rank {rank} expected CUDA IPC accounting but received none"
        )
    if set(transport_stats) != set(_TRANSPORT_COUNTER_NAMES):
        raise RuntimeError(f"rank {rank} transport statistics fields changed")
    if int(transport_stats["drain_count"]) != 1:
        raise RuntimeError(
            f"rank {rank} forward did not drain its transport exactly once: "
            f"drain_count={transport_stats['drain_count']}"
        )
    ipc_messages = int(transport_stats["cuda_ipc_messages_sent"]) + int(
        transport_stats["cuda_ipc_messages_received"]
    )
    ipc_bytes = int(transport_stats["cuda_ipc_bytes_sent"]) + int(
        transport_stats["cuda_ipc_bytes_received"]
    )
    fallback_messages = int(transport_stats["fallback_messages_sent"]) + int(
        transport_stats["fallback_messages_received"]
    )
    fallback_bytes = int(transport_stats["fallback_bytes_sent"]) + int(
        transport_stats["fallback_bytes_received"]
    )
    if link_messages != ipc_messages or link_bytes != ipc_bytes:
        raise RuntimeError(
            f"rank {rank} CUDA IPC link evidence diverges from transport: "
            f"transport=({ipc_messages},{ipc_bytes}) "
            f"links=({link_messages},{link_bytes})"
        )
    if ipc_messages + fallback_messages != expected_messages:
        raise RuntimeError(
            f"rank {rank} CUDA IPC and fallback messages do not partition "
            f"forward messages: ipc={ipc_messages}, "
            f"fallback={fallback_messages}, expected={expected_messages}"
        )
    if ipc_bytes + fallback_bytes != expected_bytes:
        raise RuntimeError(
            f"rank {rank} CUDA IPC and fallback bytes do not partition "
            f"forward bytes: ipc={ipc_bytes}, fallback={fallback_bytes}, "
            f"expected={expected_bytes}"
        )
    if single_host:
        if fallback_messages != 0 or fallback_bytes != 0:
            raise RuntimeError(
                f"rank {rank} single-host forward left fallback traffic: "
                f"messages={fallback_messages}, bytes={fallback_bytes}"
            )
    elif cross_host_neighbors:
        if fallback_messages <= 0:
            raise RuntimeError(
                f"rank {rank} boundary forward did not retain cross-host NCCL: "
                f"neighbors={cross_host_neighbors}"
            )
    elif fallback_messages != 0:
        raise RuntimeError(
            f"rank {rank} interior rank used fallback without cross-host "
            f"neighbors: fallback_messages={fallback_messages}"
        )
    expected_primitive = _expected_candidate_primitive(
        transport_cumulative,
        fallback_primitive=fallback_primitive,
    )
    if primitive != expected_primitive:
        raise RuntimeError(
            f"rank {rank} reported primitive {primitive!r}, "
            f"expected {expected_primitive!r}"
        )


def _result_accounting(result: Any) -> dict[str, Any]:
    summary = result.summary()
    return {
        "rank": int(summary["rank"]),
        "boundary_messages": int(summary["boundary_messages"]),
        "boundary_bytes": int(summary["boundary_bytes"]),
        "rebalance_messages": int(summary["rebalance_messages"]),
        "rebalance_bytes": int(summary["rebalance_bytes"]),
        "canonicalization_collective_layout": "packed_metrics",
        "canonicalization_messages_by_rank": tuple(
            int(value) for value in summary["canonicalization_messages_by_rank"]
        ),
        "canonicalization_bytes_by_rank": tuple(
            int(value) for value in summary["canonicalization_bytes_by_rank"]
        ),
        "communication_messages": int(summary["communication_messages"]),
        "communication_bytes": int(summary["communication_bytes"]),
        "communication_primitive": str(summary["communication_primitive"]),
    }


def _timed_forward(
    ir: Any,
    *,
    mode: str,
    case: Case,
    rank: int,
    device: torch.device,
    session: CudaIpcSession,
    candidate_transport: MPSTensorTransport,
    single_host: bool,
    expected_ipc_peers: tuple[int, ...],
    cross_host_neighbors: tuple[int, ...],
) -> dict[str, Any]:
    selected_transport = (
        TORCH_DISTRIBUTED_P2P if mode == "default" else candidate_transport
    )
    dist.barrier()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    links_before = _link_stats(session)
    exchange_before = _exchange_stats(session)
    transport_before = _transport_stats(selected_transport)
    started = time.perf_counter()
    result = _run_forward(
        ir,
        case=case,
        device=device,
        transport=selected_transport,
    )
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    links_after = _link_stats(session)
    exchange_after = _exchange_stats(session)
    transport_after = _transport_stats(selected_transport)
    links_during = _link_stats_difference(links_before, links_after)
    exchange_during = _exchange_stats_difference(exchange_before, exchange_after)
    if mode == "cuda_ipc":
        transport_during = (
            None
            if transport_before is None or transport_after is None
            else _transport_stats_difference(transport_before, transport_after)
        )
    else:
        if transport_before is not None or transport_after is not None:
            raise RuntimeError("default planned NCCL used the CUDA IPC transport")
        transport_during = None
    accounting = _result_accounting(result)
    selected_ipc_peer_ranks = (
        selected_transport.ipc_peer_ranks
        if isinstance(selected_transport, CudaIpcMPSTensorTransport)
        else ()
    )
    _assert_transport_accounting(
        mode=mode,
        rank=rank,
        result_accounting=accounting,
        transport_peer_ranks=selected_ipc_peer_ranks,
        transport_stats=transport_during,
        transport_cumulative=transport_after,
        link_stats=links_during,
        single_host=single_host,
        expected_ipc_peers=expected_ipc_peers,
        cross_host_neighbors=cross_host_neighbors,
    )
    peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
    rank_tensor_bytes = tuple(int(value) for value in result.rank_tensor_bytes)
    del result
    slowest = torch.tensor([elapsed], dtype=torch.float64, device=device)
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    return {
        "rank_seconds": elapsed,
        "slow_rank_seconds": float(slowest.item()),
        "peak_allocated_bytes": peak_allocated_bytes,
        "rank_tensor_bytes": list(rank_tensor_bytes),
        "result_accounting": accounting,
        "transport_stats": transport_during,
        "transport_cumulative": transport_after,
        "link_stats": links_during,
        "exchange_stats": exchange_during,
    }


def _validate_accuracy(
    ir: Any,
    *,
    case: Case,
    rank: int,
    device: torch.device,
    candidate_transport: MPSTensorTransport,
) -> dict[str, Any]:
    reference_result = _run_forward(
        ir,
        case=case,
        device=device,
        transport=TORCH_DISTRIBUTED_P2P,
    )
    reference = gather_mps_for_validation(reference_result)
    del reference_result
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    candidate_result = _run_forward(
        ir,
        case=case,
        device=device,
        transport=candidate_transport,
    )
    candidate = gather_mps_for_validation(candidate_result)
    del candidate_result
    torch.cuda.synchronize(device)

    if rank != 0:
        if reference is not None or candidate is not None:
            raise RuntimeError("non-destination rank materialized a validation MPS")
        dist.barrier()
        return {"checked": False}
    if reference is None or candidate is None:
        raise RuntimeError("rank 0 did not materialize both validation states")
    if len(reference.tensors) != len(candidate.tensors):
        raise RuntimeError("validation MPS states have different site counts")

    exact = True
    maximum_absolute_error = 0.0
    sites: list[dict[str, Any]] = []
    for site, (left, right) in enumerate(
        zip(reference.tensors, candidate.tensors, strict=True)
    ):
        if (
            left.shape != right.shape
            or left.dtype != right.dtype
            or left.device != right.device
        ):
            raise RuntimeError(
                f"MPS site {site} metadata differs: "
                f"default=({left.shape},{left.dtype},{left.device}) "
                f"cuda_ipc=({right.shape},{right.dtype},{right.device})"
            )
        equal = bool(torch.equal(left, right))
        difference = (
            torch.zeros((), dtype=torch.float32, device=device)
            if equal
            else (left - right).abs().max().to(torch.float32)
        )
        error = float(difference.item())
        if not math.isfinite(error):
            raise RuntimeError(
                f"MPS site {site} validation produced a non-finite error: "
                f"max_abs={error}"
            )
        maximum_absolute_error = max(maximum_absolute_error, error)
        exact = exact and equal
        sites.append(
            {
                "site": site,
                "shape": list(left.shape),
                "dtype": str(left.dtype),
                "device": str(left.device),
                "exact": equal,
                "max_abs": error,
            }
        )
    dist.barrier()
    if maximum_absolute_error > 1.0e-5:
        raise RuntimeError(
            "CUDA IPC and planned NCCL MPS states differed: "
            f"max_abs={maximum_absolute_error}"
        )
    return {
        "checked": True,
        "reference": "planned_nccl_same_precision",
        "independent_reference": False,
        "exact": exact,
        "max_abs": maximum_absolute_error,
        "site_count": len(sites),
        "sites": sites,
    }


def _run_case(
    *,
    alias: str,
    arguments: argparse.Namespace,
    rank: int,
    device: torch.device,
    session: CudaIpcSession,
    candidate_transport: MPSTensorTransport,
    single_host: bool,
    expected_ipc_peers: tuple[int, ...],
    cross_host_neighbors: tuple[int, ...],
) -> dict[str, Any]:
    case = CASE_BY_ALIAS[alias]
    gates = gates_for(case)
    digest = gate_digest(gates)
    ir = _make_circuit_ir(case, gates, device)

    print(
        f"[rank {rank}] phase=warmup case={alias} warmups={arguments.warmups}",
        flush=True,
    )
    for warmup in range(arguments.warmups):
        for mode, route in (
            ("default", TORCH_DISTRIBUTED_P2P),
            ("cuda_ipc", candidate_transport),
        ):
            result = _run_forward(
                ir,
                case=case,
                device=device,
                transport=route,
            )
            del result
            torch.cuda.synchronize(device)
            dist.barrier()
        print(
            f"[rank {rank}] phase=warmup case={alias} "
            f"step={warmup + 1}/{arguments.warmups}",
            flush=True,
        )

    repeats: list[dict[str, dict[str, Any]]] = []
    print(
        f"[rank {rank}] phase=timing case={alias} repeats={arguments.repeats}",
        flush=True,
    )
    for repeat in range(arguments.repeats):
        order = ("default", "cuda_ipc") if repeat % 2 == 0 else ("cuda_ipc", "default")
        row: dict[str, dict[str, Any]] = {}
        for mode in order:
            row[mode] = _timed_forward(
                ir,
                mode=mode,
                case=case,
                rank=rank,
                device=device,
                session=session,
                candidate_transport=candidate_transport,
                single_host=single_host,
                expected_ipc_peers=expected_ipc_peers,
                cross_host_neighbors=cross_host_neighbors,
            )
        repeats.append(row)
        print(
            f"[rank {rank}] case={alias} repeat={repeat + 1}/{arguments.repeats} "
            f"default={row['default']['slow_rank_seconds']:.6f}s "
            f"cuda_ipc={row['cuda_ipc']['slow_rank_seconds']:.6f}s",
            flush=True,
        )

    print(f"[rank {rank}] phase=accuracy case={alias}", flush=True)
    accuracy = _validate_accuracy(
        ir,
        case=case,
        rank=rank,
        device=device,
        candidate_transport=candidate_transport,
    )
    return {
        "case": alias,
        "parameters": {
            "family": case.family,
            "wires": case.wires,
            "depth": case.depth,
            "cap": case.cap,
            "seed": case.seed,
            "gate_digest_sha256": digest,
        },
        "repeats": repeats,
        "validation_accuracy": accuracy,
    }


def _case_summary(
    case_record: dict[str, Any],
    rank_records: list[dict[str, Any]],
) -> dict[str, Any]:
    alias = str(case_record["case"])
    repeats = len(case_record["repeats"])
    default_seconds: list[float] = []
    cuda_ipc_seconds: list[float] = []
    speedups: list[float] = []
    for index in range(repeats):
        default = max(
            float(
                record["cases"][alias]["repeats"][index]["default"]["slow_rank_seconds"]
            )
            for record in rank_records
        )
        cuda_ipc = max(
            float(
                record["cases"][alias]["repeats"][index]["cuda_ipc"][
                    "slow_rank_seconds"
                ]
            )
            for record in rank_records
        )
        default_seconds.append(default)
        cuda_ipc_seconds.append(cuda_ipc)
        speedups.append(default / cuda_ipc)

    accuracy = next(
        (
            record["cases"][alias]["validation_accuracy"]
            for record in rank_records
            if record["rank"] == 0
        ),
        None,
    )
    if accuracy is None or not accuracy.get("checked"):
        raise RuntimeError(f"rank 0 did not report accuracy for {alias}")

    return {
        "case": alias,
        "parameters": case_record["parameters"],
        "accuracy": accuracy,
        "timing": {
            "scope": (
                "one pure-forward call with automatic transport drain; slowest "
                "rank after CUDA synchronization"
            ),
            "default_slow_rank_seconds": default_seconds,
            "cuda_ipc_slow_rank_seconds": cuda_ipc_seconds,
            "paired_speedup": speedups,
            "default_median_seconds": statistics.median(default_seconds),
            "cuda_ipc_median_seconds": statistics.median(cuda_ipc_seconds),
            "median_paired_speedup": statistics.median(speedups),
            "geometric_mean_speedup": math.exp(
                sum(math.log(value) for value in speedups) / len(speedups)
            ),
            "minimum_paired_speedup": min(speedups),
            "maximum_paired_speedup": max(speedups),
        },
    }


def _summary(
    arguments: argparse.Namespace,
    rank_records: list[dict[str, Any]],
) -> dict[str, Any]:
    case_records = {
        alias: {
            "case": alias,
            "parameters": record["cases"][alias]["parameters"],
            "repeats": record["cases"][alias]["repeats"],
        }
        for record in rank_records
        for alias in arguments.cases
    }
    return {
        "schema": "flagquantum.mps.cuda_ipc_full_forward.v2",
        "configuration": {
            "world_size": len(rank_records),
            "node_count": len({record["host_token"] for record in rank_records}),
            "warmups": arguments.warmups,
            "repeats": arguments.repeats,
            "slot_count": arguments.slot_count,
            "slot_bytes": arguments.slot_bytes,
            "max_tensor_bytes": arguments.max_tensor_bytes,
            "timeout_seconds": arguments.timeout_seconds,
            "setup_timeout_seconds": arguments.setup_timeout_seconds,
            "dtype": "torch.complex64",
            "planned_exchange": True,
            "automatic_transport_drain": True,
            "nccl_p2p_warmup_seconds_max": max(
                float(record["nccl_p2p_warmup_seconds"]) for record in rank_records
            ),
        },
        "distribution_semantics": "sharded_across_ranks",
        "scalability_claim_allowed": False,
        "communication_scope": (
            "same-host CUDA IPC with cross-host planned NCCL fallback"
        ),
        "claim_scope": (
            "pure-forward transport A/B against planned NCCL and same-precision "
            "state equivalence; not an independent circuit-accuracy certificate "
            "and not a cuQuantum comparison"
        ),
        "cases": [
            _case_summary(case_records[alias], rank_records)
            for alias in arguments.cases
        ],
        "ranks": rank_records,
    }


def main() -> int:
    arguments = parse_args()
    os.environ["FQ_MPS_PLANNED_EXCHANGE"] = "1"
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError("launch this benchmark with torchrun")
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(seconds=max(240.0, arguments.timeout_seconds * 2)),
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} GPUs"
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    host = socket.gethostname()

    hosts: list[str | None] = [None] * world
    dist.all_gather_object(hosts, host)
    resolved_hosts = [str(value) for value in hosts]
    expected_ipc_peers = tuple(
        peer
        for peer, peer_host in enumerate(resolved_hosts)
        if peer != rank and peer_host == host
    )
    cross_host_neighbors = tuple(
        peer
        for peer in (rank - 1, rank + 1)
        if 0 <= peer < world and resolved_hosts[peer] != host
    )
    single_host = len(set(resolved_hosts)) == 1

    print(f"[rank {rank}/{world}] phase=warmup_nccl_p2p", flush=True)
    nccl_p2p_warmup_seconds = warmup_mps_neighbor_communicators(device)

    visible_devices = discover_local_cuda_devices()
    config = CudaIpcTransportConfig(
        slot_count=arguments.slot_count,
        slot_bytes=arguments.slot_bytes,
        max_tensor_bytes=arguments.max_tensor_bytes,
        exchange_timeout_seconds=arguments.timeout_seconds,
        setup_timeout_seconds=arguments.setup_timeout_seconds,
        poll_interval_seconds=0.0002,
    )
    print(
        f"[rank {rank}/{world}] phase=bootstrap "
        f"gpu={torch.cuda.get_device_name(device)} "
        f"expected_ipc_peers={expected_ipc_peers}",
        flush=True,
    )
    bootstrap_started = time.perf_counter()
    session = bootstrap_cuda_ipc_local_exchange(
        device=device,
        visible_devices=visible_devices,
        host_id=host,
        config=config,
    )
    bootstrap_seconds = time.perf_counter() - bootstrap_started
    if session.ipc_peer_ranks != expected_ipc_peers:
        session.close()
        raise RuntimeError(
            "CUDA IPC peer routing mismatch: "
            f"rank={rank}, expected={expected_ipc_peers}, "
            f"actual={session.ipc_peer_ranks}"
        )

    properties = torch.cuda.get_device_properties(device)
    local_cases: dict[str, dict[str, Any]] = {}
    with session:
        candidate_transport = session.transport()
        if expected_ipc_peers and not isinstance(
            candidate_transport, CudaIpcMPSTensorTransport
        ):
            raise RuntimeError(
                "same-host peers exist but no CUDA IPC transport was built"
            )
        if not expected_ipc_peers and candidate_transport is not TORCH_DISTRIBUTED_P2P:
            raise RuntimeError(
                "no same-host peers exist but a CUDA IPC transport was built"
            )
        for alias in arguments.cases:
            local_cases[alias] = _run_case(
                alias=alias,
                arguments=arguments,
                rank=rank,
                device=device,
                session=session,
                candidate_transport=candidate_transport,
                single_host=single_host,
                expected_ipc_peers=expected_ipc_peers,
                cross_host_neighbors=cross_host_neighbors,
            )
        dist.barrier()
        preclose_session = _session_snapshot(session)
        final_transport_stats = _transport_stats(candidate_transport)

    final_session = _session_snapshot(session)
    expected_drains = len(arguments.cases) * (arguments.warmups + arguments.repeats + 1)
    if preclose_session is not None:
        if final_session is None:
            raise RuntimeError("CUDA IPC session statistics were not available")
        if preclose_session["state"] != "open":
            raise RuntimeError(
                f"CUDA IPC session was not open before close: "
                f"{preclose_session['state']}"
            )
        if final_session["state"] != "closed":
            raise RuntimeError(
                f"CUDA IPC session did not close: {final_session['state']}"
            )
        if int(preclose_session["drain_count"]) != 0:
            raise RuntimeError(
                "production forward unexpectedly updated the local exchange "
                "drain count instead of the injected transport: "
                f"drain_count={preclose_session['drain_count']}"
            )
        if final_transport_stats is None:
            raise RuntimeError("CUDA IPC session did not expose transport statistics")
        if int(final_transport_stats["drain_count"]) != expected_drains:
            raise RuntimeError(
                "CUDA IPC transport did not drain once per candidate forward: "
                f"expected={expected_drains}, "
                f"actual={final_transport_stats['drain_count']}"
            )
    elif expected_ipc_peers:
        raise RuntimeError("same-host peers did not produce a CUDA IPC session")

    local_record: dict[str, Any] = {
        "rank": rank,
        "local_rank": local_rank,
        "host_token": _host_token(host),
        "device_index": local_rank,
        "device_name": properties.name,
        "device_total_memory_bytes": int(properties.total_memory),
        "expected_cuda_ipc_peer_ranks": list(expected_ipc_peers),
        "cross_host_neighbor_ranks": list(cross_host_neighbors),
        "cuda_ipc_peer_ranks": list(session.ipc_peer_ranks),
        "cuda_ipc_stream_signals_enabled": session.stream_signals_enabled(),
        "bootstrap_seconds": bootstrap_seconds,
        "nccl_p2p_warmup_seconds": nccl_p2p_warmup_seconds,
        "preclose_session": preclose_session,
        "final_session": final_session,
        "final_candidate_transport_stats": final_transport_stats,
        "cases": local_cases,
    }
    gathered: list[dict[str, Any] | None] = [None] * world
    dist.all_gather_object(gathered, local_record)
    complete_records = [item for item in gathered if item is not None]
    if len(complete_records) != world:
        raise RuntimeError("failed to gather every benchmark record")

    dist.barrier()
    if rank == 0:
        ordered = sorted(complete_records, key=lambda item: int(item["rank"]))
        summary = _summary(arguments, ordered)
        summary["environment"] = {
            "torch_version": str(torch.__version__),
            "torch_cuda_version": torch.version.cuda,
            "device_name": properties.name,
            "world_size": world,
            "node_count": len({record["host_token"] for record in ordered}),
        }
        text = json.dumps(summary, indent=2, sort_keys=True)
        if arguments.output is None:
            print(text, flush=True)
        else:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = arguments.output.with_suffix(arguments.output.suffix + ".tmp")
            temporary.write_text(text + "\n", encoding="utf-8")
            temporary.replace(arguments.output)
            print(f"wrote {arguments.output}", flush=True)
        for case_summary in summary["cases"]:
            timing = case_summary["timing"]
            accuracy = case_summary["accuracy"]
            print(
                f"[summary] case={case_summary['case']} "
                f"default_median={timing['default_median_seconds']:.6f}s "
                f"cuda_ipc_median={timing['cuda_ipc_median_seconds']:.6f}s "
                f"geomean_speedup={timing['geometric_mean_speedup']:.3f}x "
                f"exact={accuracy['exact']} "
                f"max_abs={accuracy['max_abs']:.3e}",
                flush=True,
            )

    dist.barrier()
    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
