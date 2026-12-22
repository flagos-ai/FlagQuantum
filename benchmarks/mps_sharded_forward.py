"""Measure one MPS circuit across real torchrun ranks, with untimed validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

import flagquantum as fq
from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    LONG,
    NORM_TOL,
    PRECISION_CASES,
    STRESS,
    SUITE,
    Case,
    Gate,
    Sites,
    cycle_stop,
    dense,
    expanded,
    fidelity,
    flatten,
    gate_digest,
    gates_for,
    inner,
    qualifies,
    requires_unit_fidelity,
    run_cuquantum,
)
from flagquantum.runtime.executors.mps.canonicalization import boundary_counts
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)
from flagquantum.runtime.executors.mps.metadata_transport import (
    _REPORT_DECODER,
    _REPORT_STATS,
    _forward_report_stats,
    _reuse_forward_reports,
    all_gather_json,
)
from flagquantum.runtime.executors.mps.schedule import (
    _SCHEDULE,
    _reuse_forward_schedule,
)
from flagquantum.runtime.executors.mps.state import (
    gate_aligned_cost_aware_mps_ownership,
    initial_mps_ownership,
    staggered_edge_ownership,
)
from flagquantum.runtime.executors.mps.transport import (
    _LocalExchange,
    _p2p_timeout,
    forward_sends_by_peer,
    mps_p2p_stats,
    reset_mps_p2p_stats,
    stream_ordered_mps_p2p,
    warmup_mps_neighbor_communicators,
)
from flagquantum.simulation.kernels.dispatch import _opt_in_environment_flag
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.canonical_chain import chain_replays
from flagquantum.simulation.mps.early_transfer import early_replays
from flagquantum.simulation.mps.factorization import (
    mps_svd_fallback_stats,
    reset_mps_svd_fallback_stats,
)
from flagquantum.simulation.mps.forward_plan import cap_may_bind
from flagquantum.simulation.mps.svd_dispatch import shard_svd_diagnostics

POLAR_CONTROL = Case("brickwork", 512, 10, 32, 303)
CASES = {c.name: c for c in (*SUITE, *STRESS, *LONG, *PRECISION_CASES, POLAR_CONTROL)}


def weak_cases(world: int) -> tuple[Case, Case]:
    """Grow a single connected circuit by 64 sites per rank at fixed depth."""
    if world not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("Weak scaling requires powers of two up to 64 ranks")
    return Case("brickwork", 64 * world, 10, 16, 302), Case(
        "brickwork", 64 * world, 14, 64, 777
    )


def _rank_identity(device: torch.device) -> dict[str, str | None]:
    """Record equality tokens without publishing raw hostnames or device IDs."""

    def token(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    gpu = device.type == "cuda"
    uuid = (
        getattr(torch.cuda.get_device_properties(device), "uuid", None) if gpu else None
    )
    return dict(
        host_token=token(socket.gethostname()),
        device_token=token(str(uuid)) if uuid else None,
        device_model=torch.cuda.get_device_name(device) if gpu else "cpu",
        torch_version=str(torch.__version__),
    )


def routed(gates: list[Gate], *, centered: bool) -> list[Gate]:
    """Make each individual SWAP visible in the rank ownership audit."""
    swap = torch.eye(4, dtype=torch.complex64)[[0, 2, 1, 3]]
    result: list[Gate] = []
    for wires, matrix in gates:
        if len(wires) == 1 or abs(wires[0] - wires[1]) == 1:
            result.append((wires, matrix))
            continue
        left, right = sorted(wires)
        pivot = (left + right) // 2 if centered else left
        sites = [*range(left, pivot), *range(right - 1, pivot, -1)]
        path = [((i, i + 1), swap) for i in sites]
        pair = (pivot, pivot + 1) if wires[0] == left else (pivot + 1, pivot)
        result.extend([*path, (pair, matrix), *reversed(path)])
    return result


def layout_gates(
    case: Case,
    original: list[Gate],
    ownership: tuple[tuple[int, ...], ...],
    local_world: int,
    *,
    reverse: bool = False,
) -> list[Gate]:
    """Lower exact layout steps to the same explicit adjacent gate interface."""
    from flagquantum.runtime.executors.mps.exact_layout import plan_exact_layout

    ir = make_circuit(case, original, torch.device("cpu")).to_ir()
    plan = plan_exact_layout(
        tuple(ir.instructions),
        wires=case.wires,
        max_bond=case.cap,
        cutoff=0.0,
        ownership=ownership,
        local_world_size=local_world,
        zero_input=reverse,
    )
    if plan is None:
        raise ValueError("No beneficial exact layout for this trial")
    swap = torch.eye(4, dtype=torch.complex64)[[0, 2, 1, 3]]
    result: list[Gate] = []
    for (_, matrix), (swaps, positions) in zip(original, plan.steps, strict=True):
        result.extend(((i, i + 1), swap) for i in swaps)
        result.append((positions, matrix))
    result.extend(((i, i + 1), swap) for i in plan.restore)
    return result


def exact_cx_widths(gates: list[Gate], cap: int) -> dict[int, int]:
    """Prove that every routed pair can expand, before copying gates to CUDA."""
    widths: dict[int, int] = {}
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    for wires, matrix in gates:
        if len(wires) == 1:
            continue
        if (
            len(wires) != 2
            or abs(wires[0] - wires[1]) != 1
            or not torch.equal(matrix, cx)
        ):
            return {}
        cut = min(wires)
        widths[cut] = 2 * widths.get(cut, 1)
        if widths[cut] > min(cap, 64):
            return {}
    return widths


def ownership_check(
    rows: list[dict[str, Any]],
    wires: int,
    gates: list[Gate],
    *,
    expanded_cx: bool = False,
) -> bool:
    owners = {}
    for rank, row in enumerate(rows):
        if not row["sites"] or row["rank"] != rank or row["bytes"] <= 0:
            return False
        for site in row["sites"]:
            if site in owners:
                return False
            owners[site] = rank
    if sorted(owners) != list(range(wires)):
        return False
    local = [0] * len(rows)
    boundaries = 0
    messages = [0] * len(rows)
    for sites, _ in gates:
        peers = {owners[q] for q in sites}
        if len(peers) == 1:
            local[peers.pop()] += 1
        else:
            boundaries += 1
            for peer in peers:
                messages[peer] += 0 if expanded_cx else 2
    return all(
        r["local_gates"] == local[i]
        and r["boundary_gates"] == boundaries
        and r["boundary_messages"] == messages[i]
        and (r["boundary_bytes"] > 0) == (messages[i] > 0)
        for i, r in enumerate(rows)
    )


def make_circuit(
    case: Case, gates: list[Gate], device: torch.device, *, native_cx: bool = False
) -> fq.Circuit:
    circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex64)
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]] if native_cx else None
    for wires, matrix in gates:
        if cx is not None and len(wires) == 2:
            if abs(wires[0] - wires[1]) != 1 or not torch.equal(matrix, cx):
                raise ValueError("Expected adjacent CX for structural rank")
            circuit.cx(*wires)
            continue
        circuit.any(*wires, matrix=matrix.to(device), name="prebuilt")
    return circuit


def plan_sites(
    case: Case,
    gates: list[Gate],
    world_size: int,
    *,
    cost_floor: float = 0.0,
    stagger_cuts: bool = False,
    saturated_cuts: bool = False,
    outward_splits: bool = False,
    edge_sites: int = 0,
) -> tuple[tuple[int, ...], ...]:
    """Estimate final bond shapes without inspecting numerical tensor values."""
    previous = None
    checkerboard = False
    widths = [1] * (case.wires + 1)
    for pair, _ in gates:
        if len(pair) == 1:
            previous = None
            continue
        left, right = sorted(pair)
        if right != left + 1:
            raise ValueError("Site planning requires adjacent gates")
        if stagger_cuts and previous is not None and abs(previous - left) == 2:
            checkerboard = True
        previous = left
        widths[right] = min(case.cap, 2 * widths[left], 2 * widths[right + 1])
    if outward_splits and not (saturated_cuts or edge_sites):
        raise ValueError("Outward splits require saturated cuts or explicit end widths")
    if saturated_cuts and (not stagger_cuts or edge_sites):
        raise ValueError(
            "Automatic saturated cuts require staggered cuts and no explicit edge"
        )
    if type(edge_sites) is not int or edge_sites < 0:
        raise ValueError("Invalid end shard width")
    if edge_sites:
        if not checkerboard:
            raise ValueError("End shards require staggered checkerboard cuts")
        return staggered_edge_ownership(case.wires, world_size, edge_sites)
    return gate_aligned_cost_aware_mps_ownership(
        widths,
        world_size,
        alignment=1,
        cost_floor=cost_floor,
        stagger_cuts=checkerboard,
        saturated_cuts=checkerboard and saturated_cuts,
        outward_splits=checkerboard and outward_splits,
    )


def boundary_waves(
    gates: list[Gate], ownership: tuple[tuple[int, ...], ...]
) -> list[Gate]:
    """Schedule only independent adjacent pairs, with even cuts then odd cuts."""
    cut = {part[-1]: rank % 2 for rank, part in enumerate(ownership[:-1])}
    ordered: list[Gate] = []
    layer: list[Gate] = []
    busy: set[int] = set()

    def flush() -> None:
        ordered.extend(sorted(layer, key=lambda gate: cut.get(min(gate[0]), 2)))
        busy.clear()
        layer.clear()

    for gate in gates:
        wires = gate[0]
        if len(wires) != 2:
            flush()
            ordered.append(gate)
            continue
        if abs(wires[0] - wires[1]) != 1:
            raise ValueError("Boundary scheduling requires adjacent gates")
        if busy.intersection(wires):
            flush()
        busy.update(wires)
        layer.append(gate)
    flush()
    return ordered


def peer_totals(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Classify each P2P send once, using the launcher placement."""
    totals = {
        scope: dict(sends=0, payload_bytes=0) for scope in ("intra_node", "inter_node")
    }
    for row in rows:
        sends = size = 0
        for key, (count, payload) in row["sends_by_peer"].items():
            peer = int(key)
            if (
                not 0 <= peer < len(rows)
                or peer == row["rank"]
                or count <= 0
                or payload <= 0
            ):
                raise ValueError("Invalid MPS peer or payload")
            scope = (
                "intra_node"
                if row["node_rank"] == rows[peer]["node_rank"]
                else "inter_node"
            )
            totals[scope]["sends"] += count
            totals[scope]["payload_bytes"] += payload
            sends += count
            size += payload
        if (
            sends != row["p2p"]["logical_tensor_count"]
            or size != row["p2p"]["logical_payload_bytes"]
        ):
            raise ValueError("Per-peer send totals disagree with transport counters")
    return totals


def _reference_score(
    sites: Sites, ref: Sites | torch.Tensor, norm: float, ref_norm: float
) -> float:
    denominator = norm * ref_norm
    if not 0 < denominator < math.inf:
        raise ValueError("Invalid reference or candidate norm")
    if isinstance(ref, torch.Tensor):
        return float(torch.vdot(ref, flatten(sites)).abs().square() / denominator)
    return abs(inner(sites, ref)) ** 2 / denominator


def _cuquantum_check(
    case: Case,
    gates: list[Gate],
    actual: Sites,
    ref: Sites | torch.Tensor,
    norm: float,
    score: float,
    ref_norm: float,
    capped: Sites | None = None,
    *,
    cuq_cycle: bool = False,
    cuq_double: bool = False,
) -> dict[str, Any]:
    """Compare the gathered sharded state to strict cuTensorNet outside timing."""
    try:
        import cuquantum

        operands = [
            (list(w), g.to("cuda:0").contiguous().reshape([2] * (2 * len(w))))
            for w, g in gates
        ]
        evidence: dict[str, Any] = {}
        if cuq_double:
            if cuq_cycle or capped is None or not requires_unit_fidelity(case):
                raise ValueError("Double reference requires a fixed exact comparison")
            evidence["double"] = True
            promoted = [(w, op.cdouble()) for w, op in operands]
            _, other = run_cuquantum(case, promoted, "gesvd", True, double=True)
            if not all(x.dtype == torch.complex128 for x in other):
                raise ValueError("Expected complex128 cuQuantum output")
            other = [x.to(actual[0].device) for x in other]
        else:
            _, other = run_cuquantum(case, operands, "gesvd", True)
        if cuq_cycle:
            if capped is None:
                raise ValueError(
                    "Cycle comparison requires an independent capped state"
                )
            # Deferred Gloo validation compares saved CPU sites on the host.
            other = [site.to(actual[0].device) for site in other]
            stop = cycle_stop(case, gates)
            evidence.update(
                cycle_stop=stop, reference_gpu=_rank_identity(torch.device("cuda:0"))
            )
            if stop is not None:
                fixed_norm = inner(other, other).real
                evidence["fixed_gesvd"] = dict(
                    norm2=fixed_norm,
                    reference=_reference_score(other, ref, fixed_norm, ref_norm),
                    strict=fidelity(actual, other),
                    balanced=fidelity([site.cpu() for site in other], capped),
                )
                _, prefix = run_cuquantum(
                    replace(case, cap=4), operands[:stop], "gesvd", True
                )
                _, suffix = run_cuquantum(
                    case, operands[stop:], "gesvd", True, initial=prefix
                )
                other = [site.to(actual[0].device) for site in suffix]
        other_norm = inner(other, other).real
        metrics = {
            "gesvd": dict(
                norm2=other_norm,
                reference=_reference_score(other, ref, other_norm, ref_norm),
                strict=1.0,
            ),
            "sharded": dict(
                norm2=norm, reference=score, strict=fidelity(actual, other)
            ),
        }
        if capped is not None:
            metrics["gesvd"]["balanced"] = fidelity([x.cpu() for x in other], capped)
        if not all(math.isfinite(v) for m in metrics.values() for v in m.values()):
            raise ValueError("Nonfinite comparison")
        return dict(
            **evidence,
            version=cuquantum.__version__,
            metrics=metrics,
            passed=qualifies(metrics, "sharded", case),
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        return dict(passed=False, error=str(exc))


@contextmanager
def _validation_phase() -> Iterator[None]:
    """Keep peers out of the next measurement if rank zero cannot validate."""
    try:
        yield
    except Exception as exc:
        all_gather_json(f"{type(exc).__name__}: {exc}")
        raise
    else:
        for error in all_gather_json(None):
            if error is not None:
                raise RuntimeError(f"MPS validation failed on peer: {error}")


HOST_PHASES = ("setup", "gates", "sweep", "canonical_metrics", "metadata", "completion")


def _phase_durations(start: float, marks: list[tuple[str, float]]) -> dict[str, float]:
    """Partition rank wall time without introducing device synchronizations."""
    if tuple(name for name, _ in marks) != HOST_PHASES:
        raise ValueError("Incomplete or out-of-order MPS timing marks")
    durations = {}
    for name, stop in marks:
        delta = (stop - start) * 1000
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("Invalid MPS phase interval")
        durations[name] = delta
        start = stop
    return durations


def _peak_allocated_bytes(device: torch.device) -> int:
    # max_memory_allocated flattens every counter using a recursive closure.
    # Its cycles can trigger GC inside a later timed forward. Read the same
    # allocator field directly, preserving the empty-stats fallback.
    stats = torch.cuda.memory_stats_as_nested_dict(device)
    return int(stats.get("allocated_bytes", {}).get("all", {}).get("peak", 0))


def _agree_inputs(
    case: Case,
    frozen: bool,
    *,
    auto_overlap: bool = False,
    repeats: int = 1,
    layout: bool | None = None,
    reverse_layout: bool = False,
) -> tuple[list[Gate], dict[str, str]]:
    # Every rank participates even if a local archive is absent or corrupt.
    try:
        if frozen:
            from benchmarks.mps_frozen_inputs import sharded_gates

            original, metadata = sharded_gates(case)
        else:
            original, metadata = gates_for(case), {}
        identity = dict(
            case=case.name,
            frozen=frozen,
            auto_overlap=auto_overlap,
            layout=layout,
            reverse_layout=reverse_layout,
            repeats=repeats,
            digest=metadata.get("gate_sha256") or gate_digest(original),
        )
    except Exception as exc:
        identity = dict(error=f"{type(exc).__name__}: {exc}")
    peers = all_gather_json(identity)
    for rank, peer in enumerate(peers):
        if "error" in peer:
            raise ValueError(f"MPS input failure on rank {rank}: {peer['error']}")
    if any(peer != identity for peer in peers):
        raise ValueError("MPS input disagreement across ranks")
    return original, metadata


def _shard_digest(local: dict[int, torch.Tensor]) -> str:
    """Bind site identities, shapes, types and exact values in one host copy."""
    digest = hashlib.sha256()
    chunks = []
    for site, tensor in sorted(local.items()):
        header = [site, list(tensor.shape), str(tensor.dtype)]
        digest.update(json.dumps(header).encode("ascii"))
        raw = tensor.detach().resolve_conj().resolve_neg().contiguous().reshape(-1)
        chunks.append(raw.view(torch.uint8))
    if chunks:
        digest.update(torch.cat(chunks).cpu().numpy().tobytes())
    return digest.hexdigest()


def _check_shard_replays(
    rows: list[dict[str, Any]], repeats: int, *, gathered: bool = False
) -> None:
    """Require every local output to match the independently checked final one."""
    for rank, row in enumerate(rows):
        values = row.get("shard_sha256")
        if (
            not isinstance(values, list)
            or len(values) != repeats + 1
            or not isinstance(values[-1], str)
            or len(values[-1]) != 64
            or any(c not in "0123456789abcdef" for c in values[-1])
            or any(v != values[-1] for v in values)
            or (gathered and row.get("validated_shard_sha256") != values[-1])
        ):
            raise ValueError(f"Missing or inconsistent MPS outputs on rank {rank}")


@torch.no_grad()
def measure(
    case: Case,
    device: torch.device,
    repeats: int,
    *,
    weighted: bool = False,
    layout: bool | None = None,
    reverse_layout: bool = False,
    waves: bool = False,
    overlap: bool = False,
    auto_overlap: bool = False,
    inward: bool = False,
    stream_ordered: bool = False,
    local_exchange: _LocalExchange | None = None,
    check_cuquantum: bool = False,
    cuq_cycle: bool = False,
    cuq_double: bool = False,
    validation_sites: Path | None = None,
    verify_replays: bool = False,
    balanced_reference: bool = False,
    frozen_inputs: bool = False,
    exact_controls: bool = False,
    cost_floor: float = 0.0,
    stagger_cuts: bool = False,
    saturated_cuts: bool = False,
    outward_splits: bool = False,
    edge_sites: int = 0,
) -> dict[str, Any] | None:
    if cuq_double and not (
        check_cuquantum
        and not cuq_cycle
        and frozen_inputs
        and balanced_reference
        and verify_replays
        and requires_unit_fidelity(case)
    ):
        raise ValueError("Double reference requires exact frozen replay validation")
    if cuq_cycle and not (
        check_cuquantum
        and frozen_inputs
        and balanced_reference
        and not waves
        and _opt_in_environment_flag("FQ_MPS_CYCLE_RANK")
    ):
        raise ValueError(
            "Cycle comparison requires frozen, capped, cycle-ranked cuQuantum validation"
        )
    if local_exchange is not None and (
        not stream_ordered
        or (overlap and local_exchange.receive_stream is None)
        or device.type != "cuda"
        or not _opt_in_environment_flag("FQ_MPS_PLANNED_EXCHANGE")
    ):
        raise ValueError(
            "Local exchange requires planned stream-ordered CUDA and a receive stream for overlap"
        )
    if saturated_cuts and not stagger_cuts:
        raise ValueError("saturated_cuts requires stagger_cuts")
    if stagger_cuts and not weighted:
        raise ValueError("stagger_cuts requires weighted placement")
    if cost_floor and not weighted:
        raise ValueError("cost_floor requires weighted placement")
    # Establish both directions on every cut before ranks diverge into
    # circuit-specific ordering. Record setup separately from steady state.
    setup = warmup_mps_neighbor_communicators(device) if stream_ordered else 0.0
    schedule = _SCHEDULE.get()
    if schedule and (
        schedule.builds or not _opt_in_environment_flag("FQ_MPS_PLANNED_EXCHANGE")
    ):
        raise ValueError("Schedule reuse requires a fresh planned exchange scope")
    wire = _REPORT_STATS.get()
    decoder = _REPORT_DECODER.get()
    if decoder is not None and (
        decoder.calls
        or not _opt_in_environment_flag("FQ_MPS_FUSED_REPORT")
        or not _opt_in_environment_flag("FQ_MPS_PLANNED_EXCHANGE")
    ):
        raise ValueError("Report reuse needs a fresh scope with fused planned exchange")
    original, input_metadata = _agree_inputs(
        case,
        frozen_inputs,
        auto_overlap=auto_overlap,
        repeats=repeats,
        layout=layout,
        reverse_layout=reverse_layout,
    )
    source = make_circuit(case, original, device)
    centered = cap_may_bind(source.to_ir(), (1,) * (case.wires - 1), case.cap)
    gates = routed(original, centered=centered)
    ownership = (
        plan_sites(
            case,
            gates,
            dist.get_world_size(),
            cost_floor=cost_floor,
            stagger_cuts=stagger_cuts,
            saturated_cuts=saturated_cuts,
            outward_splits=outward_splits,
            edge_sites=edge_sites,
        )
        if weighted
        else None
    )
    if outward_splits and not (
        weighted and _opt_in_environment_flag("FQ_MPS_PLANNED_EXCHANGE")
    ):
        raise ValueError("Outward splits require planned weighted exchange")
    # Compare with the unmodified placement, so a coincidental six-site
    # end shard on an unsupported profile never changes the solver.
    solve_right = outward_splits and (
        bool(edge_sites)
        or ownership
        != plan_sites(
            case,
            gates,
            dist.get_world_size(),
            cost_floor=cost_floor,
            stagger_cuts=stagger_cuts,
            saturated_cuts=saturated_cuts,
        )
    )
    layout_info = {}
    if reverse_layout and not layout:
        raise ValueError("Reverse layout requires exact layout reuse")
    if layout is not None:
        if (
            weighted
            or centered
            or not frozen_inputs
            or not balanced_reference
            or waves
            or exact_controls
            or outward_splits
            or auto_overlap
            or case.cap < 1 << (case.wires // 2)
        ):
            raise ValueError("Expected a frozen untruncated layout trial")
        ownership = ownership or initial_mps_ownership(
            case.wires, dist.get_world_size()
        )
        start_plan = time.perf_counter()
        if layout:
            gates = layout_gates(
                case,
                original,
                ownership,
                int(os.environ["LOCAL_WORLD_SIZE"]),
                reverse=reverse_layout,
            )
        planning_ms = (time.perf_counter() - start_plan) * 1000
        layout_info = dict(
            reuse_layout=layout,
            reverse_layout=reverse_layout,
            layout_digest=gate_digest(gates),
            layout_planning_ms=planning_ms,
        )
        identity = [layout_info["layout_digest"], [list(part) for part in ownership]]
        if any(other != identity for other in all_gather_json(identity)):
            raise ValueError("Inconsistent routing or ownership across ranks")
    if waves:
        gates = boundary_waves(
            gates, ownership or initial_mps_ownership(case.wires, dist.get_world_size())
        )
    structural_rank = _opt_in_environment_flag("FQ_MPS_STRUCTURAL_RANK")
    expand = exact_controls and bool(exact_cx_widths(gates, case.cap))
    solve_right = solve_right and not expand
    native = not expand and structural_rank and centered and case.family == "brickwork"
    ir = make_circuit(case, gates, device, native_cx=native or expand).to_ir()
    samples = []
    rank_samples: list[float] = []
    digests: list[str] = []
    phases: list[dict[str, float]] = []
    marks: list[tuple[str, float]] = []

    def mark(name: str) -> None:
        marks.append((name, time.perf_counter()))

    def run_mode(mode: str) -> Any:
        marks.clear()
        with (
            stream_ordered_mps_p2p(
                local_exchange=local_exchange,
                defer_sends=_opt_in_environment_flag("FQ_MPS_DEFER_SENDS"),
                direct=_opt_in_environment_flag("FQ_MPS_DIRECT_P2P"),
            )
            if stream_ordered
            else nullcontext()
        ):
            result = execute_torch_distributed_mps_forward(
                ir,
                device=device,
                dtype=torch.complex64,
                max_bond=case.cap,
                rebalance_threshold=float("inf"),
                site_ownership=ownership,
                overlap_boundary_work=mode != "off",
                wire_lookahead=mode == "wire",
                controlled_expansion=expand,
                solve_last_on_right=solve_right,
                inward_canonicalization=inward,
                phase_observer=mark,
            )
            mark("metadata")
        return result

    mode = (
        ("wire" if _opt_in_environment_flag("FQ_MPS_WIRE_LOOKAHEAD") else "layer")
        if overlap
        else "off"
    )
    selection = {}
    if auto_overlap:
        from benchmarks.mps_overlap_routing import calibrate_overlap

        if (
            repeats < 5
            or overlap
            or not frozen_inputs
            or not balanced_reference
            or not _opt_in_environment_flag("FQ_MPS_PLANNED_EXCHANGE")
            or any(
                _opt_in_environment_flag("FQ_MPS_" + key)
                for key in (
                    "WIRE_LOOKAHEAD",
                    "SHARD_BUCKETS",
                    "REFINE_PROJECTION",
                    "FUSED_REPORT",
                )
            )
            or local_exchange is not None
            or wire is not None
            or decoder is not None
        ):
            raise ValueError(
                "Auto overlap requires isolated frozen planned trials with capped validation"
            )
        data = calibrate_overlap(
            run_mode,
            device,
            repeats,
            reuse=schedule is not None,
            skip=expand or dist.get_world_size() == 1,
        )
        mode = data["selected"]
        overlap = mode != "off"
        selection["overlap_selection"] = data

    peaks: list[int] = []
    before_stats: dict[str, int] = {}
    initial_sends, initial_retries = boundary_counts()
    for iteration in range(repeats + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        reset_mps_p2p_stats()
        reset_mps_svd_fallback_stats()
        before_stats = shard_svd_diagnostics()
        replay_start = chain_replays()
        early_start = early_replays()
        marks.clear()
        dist.barrier()
        start = time.perf_counter()
        result = run_mode(mode)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        mark("completion")
        elapsed = (marks[-1][1] - start) * 1000
        if iteration and device.type == "cuda":
            peaks.append(_peak_allocated_bytes(device))
        duration = torch.tensor(elapsed, device=device, dtype=torch.float64)
        dist.all_reduce(duration, op=dist.ReduceOp.MAX)
        if iteration:
            samples.append(duration.item())
            rank_samples.append(elapsed)
            phases.append(_phase_durations(start, marks))
        if verify_replays:
            digests.append(_shard_digest(result.shard_state.local_tensors))
        if iteration < repeats:
            del result
    state = result.shard_state
    rows = list(
        all_gather_json(
            dict(
                rank=state.rank,
                cycle_splits=state.cycle_splits,
                lookahead_indices=state.lookahead_indices,
                **input_metadata,
                **layout_info,
                **_rank_identity(device),
                samples_ms=rank_samples,
                **({"shard_sha256": digests} if verify_replays else {}),
                schedule_builds=schedule.builds if schedule else 0,
                schedule_hits=schedule.hits if schedule else 0,
                expansion_replays=schedule.expansion.replays
                if schedule and schedule.expansion
                else 0,
                packed_rows=wire.encoded if wire else 0,
                json_fallback_rows=wire.json_rows if wire else 0,
                packed_decodes=wire.decoded if wire else 0,
                report_payload_bytes=wire.payload_bytes if wire else 0,
                report_collective_input_bytes=wire.collective_input_bytes
                if wire
                else 0,
                report_decoder_calls=decoder.calls if decoder else 0,
                report_decoder_hits=decoder.hits if decoder else 0,
                chain_replays=chain_replays()
                - replay_start
                + early_replays()
                - early_start,
                forecast_sends=boundary_counts()[0] - initial_sends,
                forecast_retries=boundary_counts()[1] - initial_retries,
                early_transfers=early_replays() - early_start,
                host_phases_ms=phases,
                neighbor_setup_seconds=setup,
                local_rank=int(
                    os.environ.get("LOCAL_RANK", state.rank % result.local_world_size)
                ),
                node_rank=int(
                    os.environ.get("GROUP_RANK", state.rank // result.local_world_size)
                ),
                peak_allocated_bytes=max(peaks, default=None),
                sends_by_peer=forward_sends_by_peer(),
                sites=sorted(state.local_tensors),
                bytes=sum(
                    x.numel() * x.element_size() for x in state.local_tensors.values()
                ),
                p2p=mps_p2p_stats(),
                svd_fallbacks=mps_svd_fallback_stats(),
                fused_svd_checks={
                    k: v - before_stats[k] for k, v in shard_svd_diagnostics().items()
                },
                local_gates=result.local_gate_count,
                boundary_gates=result.boundary_gate_count,
                boundary_messages=result.boundary_messages,
                boundary_bytes=result.boundary_bytes,
                canonicalization_bytes=result.canonicalization.bytes_by_rank[
                    state.rank
                ],
            )
        )
    )
    if any("shard_sha256" in row for row in rows):
        _check_shard_replays(rows, repeats)
    # Validation deliberately reconstructs the state outside timed execution.
    gathered = gather_mps_for_validation(result)
    with _validation_phase():
        if state.rank:
            return None
        assert gathered is not None
        if verify_replays:
            for row in rows:
                row["validated_shard_sha256"] = _shard_digest(
                    {j: gathered.tensors[j] for j in row["sites"]}
                )
            _check_shard_replays(rows, repeats, gathered=True)
        actual = [t[0] for t in gathered.tensors]
        if tuple(t.shape[-1] for t in actual[:-1]) != result.bond_dimensions:
            raise ValueError("Reported bond dimensions disagree with gathered tensors")
        if tuple(row["bytes"] for row in rows) != result.rank_tensor_bytes:
            raise ValueError("Reported shard sizes disagree with owned tensors")
        reset_mps_svd_fallback_stats()
        local = run_mps(source, device=device, max_bond=case.cap)
        baseline = [t[0] for t in local.tensors]
        overlap_score = fidelity(actual, baseline)
        norm = inner(actual, actual).real
        local_norm = inner(baseline, baseline).real
        norm_delta = abs(norm - local_norm)
        ref = (
            dense(case.wires, original).to(device)
            if case.wires <= 12
            else expanded(case.wires, original, device)
        )
        # Reuse the independent norm and expose input drift separately from
        # loss introduced by the solver, especially on long unitary circuits.
        ref_norm = (
            float(torch.vdot(ref, ref).real)
            if isinstance(ref, torch.Tensor)
            else inner(ref, ref).real
        )
        score = _reference_score(actual, ref, norm, ref_norm)
        local_score = _reference_score(baseline, ref, local_norm, ref_norm)
        capped = None
        if balanced_reference:
            from benchmarks.mps_balanced_reference import checked_sites

            capped = checked_sites(case, original)
        comparison = (
            _cuquantum_check(
                case,
                original,
                actual,
                ref,
                norm,
                score,
                ref_norm,
                capped,
                cuq_cycle=cuq_cycle,
                cuq_double=cuq_double,
            )
            if check_cuquantum
            else None
        )
        expansions = sum(
            r.get("method") == "controlled_expansion" for r in result.truncation_records
        )
        if expansions != (sum(len(w) == 2 for w, _ in gates) if expand else 0):
            raise ValueError("Unexpected number of exact controlled expansions")
        ownership_ok = ownership_check(rows, case.wires, gates, expanded_cx=expand)
        center = case.wires // 2 if inward else case.wires - 1
        canonical = result.canonicalization
        canonical_ok = (
            canonical.center == center
            and canonical.residual <= FIDELITY_TOL
            and len(canonical.state_norms) == 1
            and abs(canonical.state_norms[0] - norm) <= NORM_TOL
        )
        # Both participants report the two boundary payloads. The transport
        # counts each send once, plus one QR transfer per cut in the final sweep.
        transfers = sum(r["boundary_messages"] for r in rows) // 2
        sends = sum(r["p2p"]["logical_tensor_count"] for r in rows)
        by_scope = peer_totals(rows)
        transport_ok = sends == transfers + state.world_size - 1
        exact = requires_unit_fidelity(case)
        passed = (
            (comparison is None or comparison["passed"])
            and ownership_ok
            and transport_ok
            and canonical_ok
            and abs(overlap_score - 1) <= FIDELITY_TOL
            and norm_delta <= NORM_TOL
            and (
                not exact
                or (
                    abs(score - 1) <= FIDELITY_TOL
                    and abs(norm - 1) <= NORM_TOL
                    and abs(ref_norm - 1) <= NORM_TOL
                )
            )
        )
        diagnostics = {}
        if capped is not None:
            capped_norm = inner(capped, capped).real
            capped_score = fidelity([x.cpu() for x in actual], capped)
            diagnostics["balanced_reference_norm2"] = capped_norm
            diagnostics["balanced_reference_fidelity"] = capped_score
            passed = (
                passed
                and abs(norm - capped_norm) <= NORM_TOL
                and abs(1 - capped_score) <= FIDELITY_TOL
            )
            if comparison is not None and comparison["passed"]:
                other_metrics = comparison["metrics"]["gesvd"]
                passed = (
                    passed
                    and abs(other_metrics["norm2"] - capped_norm) <= NORM_TOL
                    and abs(1 - other_metrics["balanced"]) <= FIDELITY_TOL
                )
        if validation_sites is not None:
            from benchmarks.mps_shard_snapshot import save_sites

            if capped is None or not frozen_inputs:
                raise ValueError("Snapshot requires frozen capped validation")
            diagnostics["snapshot_sha256"] = save_sites(
                validation_sites, case, input_metadata["gate_sha256"], actual, capped
            )
        info = result.summary()
        return dict(
            case=asdict(case),
            cpu_double_svd=device.type == "cpu"
            and os.getenv("FQ_MPS_CPU_DOUBLE_SVD") == "1",
            **input_metadata,
            **layout_info,
            boundary_waves=waves,
            cost_floor=cost_floor,
            stagger_cuts=stagger_cuts,
            saturated_cuts=saturated_cuts,
            outward_splits=outward_splits,
            edge_sites=edge_sites,
            solve_last_on_right=solve_right,
            inward_canonicalization=inward,
            stream_ordered=stream_ordered,
            defer_sends=_opt_in_environment_flag("FQ_MPS_DEFER_SENDS"),
            direct_p2p=_opt_in_environment_flag("FQ_MPS_DIRECT_P2P"),
            wide_projection_allowed=state.config.allow_wide_projection,
            partial_projection=state.config.limit_shard_projection,
            half_projection=_opt_in_environment_flag("FQ_MPS_HALF_PROJECTION"),
            half_projection_active=state.config.half_shard_projection,
            chain_graphs=_opt_in_environment_flag("FQ_MPS_CHAIN_GRAPHS"),
            projection_graphs=_opt_in_environment_flag("FQ_MPS_PROJECTION_GRAPHS"),
            batch_single_eigh=_opt_in_environment_flag("FQ_MPS_BATCH_SINGLE_EIGH"),
            grouped_residual=_opt_in_environment_flag("FQ_MPS_GROUPED_RESIDUAL"),
            reuse_forward_schedule=schedule is not None,
            packed_forward_reports=bool(wire and wire.packed),
            reuse_forward_reports=decoder is not None,
            fused_report=_opt_in_environment_flag("FQ_MPS_FUSED_REPORT"),
            refine_projection=_opt_in_environment_flag("FQ_MPS_REFINE_PROJECTION"),
            packed_sites=_opt_in_environment_flag("FQ_MPS_PACKED_SITES"),
            bucket_graphs=_opt_in_environment_flag("FQ_MPS_BUCKET_GRAPHS"),
            linked_projection=_opt_in_environment_flag("FQ_MPS_LINKED_PROJECTION"),
            narrow_jacobi=_opt_in_environment_flag("FQ_MPS_NARROW_JACOBI"),
            controlled_projection=_opt_in_environment_flag(
                "FQ_MPS_CONTROLLED_PROJECTION"
            ),
            fast_sweep=_opt_in_environment_flag("FQ_MPS_FAST_SWEEP"),
            deferred_sweep=_opt_in_environment_flag("FQ_MPS_DEFERRED_SWEEP"),
            narrow_sweep=_opt_in_environment_flag("FQ_MPS_NARROW_SWEEP"),
            long_sweep=_opt_in_environment_flag("FQ_MPS_LONG_SWEEP"),
            extended_prefix=_opt_in_environment_flag("FQ_MPS_EXTENDED_PREFIX"),
            wide_prefix=_opt_in_environment_flag("FQ_MPS_WIDE_PREFIX"),
            boundary_trial=_opt_in_environment_flag("FQ_MPS_BOUNDARY_TRIAL"),
            polar_pipeline=_opt_in_environment_flag("FQ_MPS_POLAR_PIPELINE"),
            polar_sweep=_opt_in_environment_flag("FQ_MPS_POLAR_SWEEP"),
            long_polar=_opt_in_environment_flag("FQ_MPS_LONG_POLAR"),
            expansion_graph=_opt_in_environment_flag("FQ_MPS_EXPANSION_GRAPHS"),
            expansion_buckets=_opt_in_environment_flag("FQ_MPS_EXPANSION_BUCKETS"),
            compact_gates=_opt_in_environment_flag("FQ_MPS_COMPACT_GATES"),
            edge_graphs=_opt_in_environment_flag("FQ_MPS_EDGE_GRAPHS"),
            edge_layers=_opt_in_environment_flag("FQ_MPS_EDGE_LAYERS"),
            gram_graphs=_opt_in_environment_flag("FQ_MPS_GRAM_GRAPHS"),
            full_balance=_opt_in_environment_flag("FQ_MPS_FULL_BALANCE"),
            shard_svd_stats=_opt_in_environment_flag("FQ_MPS_SHARD_SVD_STATS"),
            planned_exchange=_opt_in_environment_flag("FQ_MPS_PLANNED_EXCHANGE"),
            structural_rank=structural_rank,
            cycle_rank=_opt_in_environment_flag("FQ_MPS_CYCLE_RANK"),
            local_cycle_splits=local.cycle_rank_count,
            wire_lookahead=mode == "wire",
            **selection,
            structural_rank_active=native,
            exact_controls=exact_controls,
            controlled_expansions=expansions,
            boundary_bucket_sizes=[
                item["boundary_bucket_size"]
                for item in result.truncation_records
                if "boundary_bucket_size" in item
            ],
            boundary_buckets=_opt_in_environment_flag("FQ_MPS_BOUNDARY_BUCKETS"),
            shard_streams=_opt_in_environment_flag("FQ_MPS_SHARD_STREAMS"),
            shard_buckets=_opt_in_environment_flag("FQ_MPS_SHARD_BUCKETS"),
            sharded_triton=_opt_in_environment_flag("FQ_TRITON_MPS_SHARDED"),
            canonical_ok=canonical_ok,
            local_svd_fallbacks=mps_svd_fallback_stats(),
            canonical_center=canonical.center,
            canonical_residual=canonical.residual,
            center_norm2=canonical.state_norms[0],
            overlap_boundary_work=overlap,
            placement="factorization" if weighted else "uniform",
            device=str(device),
            device_model=torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "cpu",
            torch_version=torch.__version__,
            backend=info["backend"],
            world_size=state.world_size,
            local_world_size=info["local_world_size"],
            node_count=info["node_count"],
            distribution_semantics=info["distribution_semantics"],
            rank_ownership=rows,
            ownership_ok=ownership_ok,
            transport_ok=transport_ok,
            memory=dict(
                tensor_bytes_by_rank=list(result.rank_tensor_bytes),
                torch_peak_allocated_bytes_by_rank=[
                    r["peak_allocated_bytes"] for r in rows
                ],
            ),
            communication=dict(
                p2p_by_scope=by_scope,
                boundary_payload_bytes=sum(r["boundary_bytes"] for r in rows) // 2,
                boundary_tensor_transfers=transfers,
                p2p_sends_including_canonicalization=sends,
                p2p_payload_bytes_including_canonicalization=sum(
                    r["p2p"]["logical_payload_bytes"] for r in rows
                ),
                excludes_descriptors_and_collectives=True,
            ),
            validation_full_gathers=1,
            original_gate_count=len(original),
            routed_gate_count=len(gates),
            samples_ms=samples,
            median_ms=statistics.median(samples),
            cuquantum_mps=comparison,
            **({"cuq_cycle": True} if cuq_cycle else {}),
            fidelity_vs_local=overlap_score,
            norm2=norm,
            **diagnostics,
            reference_norm2=ref_norm,
            local_norm2=local_norm,
            local_fidelity_vs_untruncated=local_score,
            norm2_delta=norm_delta,
            fidelity_vs_untruncated=score,
            passed=passed,
            benchmark_evidence_class="local"
            if device.type == "cpu"
            else "accelerator_semantics",
            scalability_claim_allowed=False,
            release_gate_allowed=False,
            blockers=["Single configuration without a verified scaling series"],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--cases", nargs="+", choices=list(CASES))
    selection.add_argument("--weak", action="store_true")
    selection.add_argument(
        "--compare-refine-projection",
        action="store_true",
        help="Compare double and refined eigensystems on the fixed suite.",
    )
    parser.add_argument(
        "--refine-projection",
        action="store_true",
        help="Try checked mixed precision after repeated wide cuts.",
    )
    selection.add_argument(
        "--compare-narrow-jacobi",
        action="store_true",
        help="Compare standard and narrow Jacobi splits on the fixed suite.",
    )
    parser.add_argument(
        "--narrow-jacobi",
        action="store_true",
        help="Try Triton Jacobi on narrow full-rank shard splits.",
    )
    selection.add_argument(
        "--compare-controlled-projection",
        action="store_true",
        help="Compare full and rank-reduced splits on the fixed suite.",
    )
    parser.add_argument(
        "--controlled-projection",
        action="store_true",
        help="Try smaller solves on control-diagonal gates at bond 32.",
    )
    selection.add_argument(
        "--compare-fast-sweep",
        action="store_true",
        help="Compare standard and batched inward sweeps on the fixed suite.",
    )
    parser.add_argument(
        "--fast-sweep",
        action="store_true",
        help="Batch prefix factorizations and pass square edges inward.",
    )
    selection.add_argument(
        "--compare-deferred-sweep",
        action="store_true",
        help="Compare immediate and collective sweep validation on the fixed suite.",
    )
    parser.add_argument(
        "--deferred-sweep",
        action="store_true",
        help="Validate provisional sweep groups in the existing rank report.",
    )
    selection.add_argument(
        "--compare-long-sweep",
        action="store_true",
        help="Compare long sweep policies on the fixed suite.",
    )
    parser.add_argument(
        "--long-sweep",
        action="store_true",
        help="Extend prefix sweeps to twelve sites.",
    )
    selection.add_argument(
        "--compare-narrow-sweep",
        action="store_true",
        help="Compare narrow sweep policies on the fixed suite.",
    )
    parser.add_argument(
        "--extended-prefix",
        action="store_true",
        help="Allow up to 24 equal-width sites in checked width-16 prefix groups.",
    )
    parser.add_argument(
        "--expansion-graphs",
        action="store_true",
        help="Replay rank-local exact site programs with refreshed single-site matrices.",
    )
    parser.add_argument(
        "--expansion-buckets",
        action="store_true",
        help="Batch disjoint exact controlled expansions and single-site layers.",
    )
    parser.add_argument(
        "--polar-sweep",
        action="store_true",
        help="Refine checked prefix isometries for exact controlled expansions.",
    )
    parser.add_argument(
        "--long-polar",
        action="store_true",
        help="Try up to 64 sites for refined width-32 prefixes, retrying short groups on rejection.",
    )
    parser.add_argument(
        "--wide-prefix",
        action="store_true",
        help="Raise the checked width-16 prefix limit from 24 to 64 sites.",
    )
    parser.add_argument(
        "--narrow-sweep",
        action="store_true",
        help="Group equal-width 16 and 32 bond sites during the prefix sweep.",
    )
    selection.add_argument(
        "--compare-compact-gates",
        action="store_true",
        help="Compare compact gates policies on the fixed suite.",
    )
    parser.add_argument(
        "--compact-gates",
        action="store_true",
        help="Try control-diagonal reduction at bond widths 16 and 32.",
    )
    selection.add_argument(
        "--compare-edge-graphs",
        action="store_true",
        help="Compare eager and captured exact edge splits on the fixed suite.",
    )
    parser.add_argument(
        "--edge-graphs",
        action="store_true",
        help="Replay exact edge splits for small CUDA shard groups.",
    )
    selection.add_argument(
        "--compare-edge-layers",
        action="store_true",
        help="Compare independent and grouped edge replay.",
    )
    parser.add_argument(
        "--edge-layers",
        action="store_true",
        help="Group independent CUDA edge splits with a shared native CX.",
    )
    selection.add_argument(
        "--compare-defer-sends",
        action="store_true",
        help="Compare immediate and deferred joins for gate sends.",
    )
    parser.add_argument(
        "--defer-sends",
        action="store_true",
        help="Retain gate send buffers and join them at the bounded NCCL drain.",
    )
    selection.add_argument(
        "--compare-direct-p2p",
        action="store_true",
        help="Compare batched and direct planned sends and receives.",
    )
    parser.add_argument(
        "--direct-p2p",
        action="store_true",
        help="Submit individual planned NCCL operations directly.",
    )
    selection.add_argument(
        "--compare-packed-sites",
        action="store_true",
        help="Compare individual and packed one-site gate preparation.",
    )
    parser.add_argument(
        "--packed-sites",
        action="store_true",
        help="Stack compatible one-site operator tensors directly on each shard.",
    )
    selection.add_argument(
        "--compare-bucket-graphs",
        action="store_true",
        help="Compare eager and captured small Jacobi buckets.",
    )
    parser.add_argument(
        "--bucket-graphs",
        action="store_true",
        help="Replay small sharded contractions and Jacobi splits.",
    )
    selection.add_argument(
        "--compare-linked-projection",
        action="store_true",
        help="Compare separate and linked refinement graphs.",
    )
    parser.add_argument(
        "--linked-projection",
        action="store_true",
        help="Share Gram storage and try two checked basis updates on wide pairs.",
    )
    selection.add_argument(
        "--compare-gram-graphs",
        action="store_true",
        help="Compare eager and captured Gram preparation on the fixed suite.",
    )
    parser.add_argument(
        "--gram-graphs",
        action="store_true",
        help="Replay Gram preparation for small CUDA shard groups.",
    )
    selection.add_argument(
        "--compare-full-balance",
        action="store_true",
        help="Compare gap and factor balance checks on the fixed suite.",
    )
    parser.add_argument(
        "--full-balance",
        action="store_true",
        help="Verify untruncated square factors directly on CUDA shards.",
    )
    selection.add_argument(
        "--compare-fused-report",
        action="store_true",
        help="Run separate/fused/fused/separate final reports on the fixed suite.",
    )
    parser.add_argument(
        "--grouped-residual",
        action="store_true",
        help="Batch canonical residual Gram matrices by orientation and shape on CUDA.",
    )
    parser.add_argument(
        "--reuse-forward-schedule",
        action="store_true",
        help="Reuse a bounded shape-only plan for fixed CX/CZ topology.",
    )
    parser.add_argument(
        "--packed-forward-reports",
        action="store_true",
        help="Pack scalar fused reports losslessly with per-source JSON fallback.",
    )
    parser.add_argument(
        "--reuse-forward-reports",
        action="store_true",
        help="Reuse exact fused report decoding within each measurement block.",
    )
    parser.add_argument(
        "--fused-report",
        action="store_true",
        help="Gather canonical metrics and forward reports together.",
    )
    selection.add_argument(
        "--compare-single-eigh",
        action="store_true",
        help="Run the fixed shard regression suite in scalar/batched/batched/scalar order.",
    )
    selection.add_argument(
        "--route-plan",
        type=Path,
        help="Run only the fixed cases assigned to this process group by mps_forward_routing.",
    )
    parser.add_argument("--placement-plan", type=Path)
    parser.add_argument("--compare-placement", action="store_true")
    parser.add_argument(
        "--polar-pipeline",
        action="store_true",
        help="Check exact polar sweeps collectively and retry synchronously on rejection.",
    )
    parser.add_argument(
        "--compare-polar-pipeline",
        action="store_true",
        help="Compare immediate and collective polar checks on one frozen exact placement.",
    )
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--sweep-placement", action="store_true")
    sweep.add_argument(
        "--sweep-exact-edges",
        action="store_true",
        help="Compare shorter end shards for width-32 exact expansions in both orders.",
    )
    sweep.add_argument(
        "--sweep-edges",
        action="store_true",
        help="Include fixed end widths in checkerboard placement calibration.",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--check-cuquantum", action="store_true")
    parser.add_argument(
        "--validation-sites",
        type=Path,
        help="Save gathered and independent MPS sites after timing to a fresh directory.",
    )
    parser.add_argument(
        "--cuq-cycle",
        action="store_true",
        help="Run proof-bounded GESVD validation on the rank zero GPU.",
    )
    parser.add_argument(
        "--balanced-reference",
        action="store_true",
        help="Check state fidelity and norm against an untimed high-precision capped CPU solve.",
    )
    parser.add_argument("--boundary-buckets", action="store_true")
    parser.add_argument(
        "--shard-svd-stats",
        action="store_true",
        help="Fuse finite checks and truncation diagnostics in eligible CUDA shard splits.",
    )
    parser.add_argument(
        "--batch-single-eigh",
        action="store_true",
        help="Use two-item CUDA eigensolves for singleton shard projections.",
    )
    parser.add_argument(
        "--projection-graphs",
        action="store_true",
        help="Replay checked wide split postprocessing on CUDA.",
    )
    parser.add_argument(
        "--half-projection",
        action="store_true",
        help="Project half of eligible spatial buckets at 257 through 512 sites.",
    )
    parser.add_argument(
        "--partial-projection",
        action="store_true",
        help="Limit projection to a prefix of wide spatial buckets on long chains.",
    )
    parser.add_argument(
        "--chain-graphs",
        action="store_true",
        help="Replay checked inward canonicalization groups on CUDA.",
    )
    parser.add_argument("--streams", action="store_true")
    parser.add_argument("--buckets", action="store_true")
    parser.add_argument("--triton", action="store_true")
    parser.add_argument(
        "--exact-controls",
        action="store_true",
        help="Expand adjacent CX gates locally when all routed cuts fit the cap",
    )
    parser.add_argument(
        "--structural-rank",
        action="store_true",
        help="Use native CX rank bounds on capped brickwork only.",
    )
    parser.add_argument(
        "--planned-exchange",
        action="store_true",
        help="Predict fixed zero-cutoff forward shapes and send payloads only.",
    )
    parser.add_argument(
        "--stream-ordered",
        action="store_true",
        help="Use NCCL stream dependencies and drain planned traffic before timing ends.",
    )
    parser.add_argument("--inward", action="store_true")
    parser.add_argument("--cost-floor", type=float, default=0.0)
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--waves", action="store_true")
    parser.add_argument("--stagger-cuts", action="store_true")
    parser.add_argument(
        "--saturated-cuts",
        action="store_true",
        help="Keep full-width interiors off the end ranks for short saturated shards",
    )
    parser.add_argument(
        "--outward-splits",
        action="store_true",
        help="Move both end cuts one site inward and solve the final cut on the right rank when eligible",
    )
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-inputs", action="store_true")
    parser.add_argument("--cpu-double-svd", action="store_true")
    parser.add_argument("--cycle-rank", action="store_true")
    parser.add_argument("--wire-lookahead", action="store_true")
    parser.add_argument(
        "--auto-overlap",
        action="store_true",
        help="Calibrate off, layer and wire overlap before a separate paired replay.",
    )
    parser.add_argument(
        "--overlap-plan",
        type=Path,
        help="Replay a validated --auto-overlap report without tuning.",
    )
    args = parser.parse_args()
    if args.overlap_plan and args.auto_overlap:
        parser.error("Separate overlap calibration from replay")
    if (args.auto_overlap or args.overlap_plan) and (
        args.route_plan
        or args.weak
        or not args.cases
        or not args.frozen_inputs
        or not args.balanced_reference
        or not args.planned_exchange
        or args.overlap
        or args.wire_lookahead
        or args.buckets
        or args.refine_projection
        or args.fused_report
        or args.repeats < 5
        or args.placement_plan
        or args.sweep_placement
        or (args.device == "cuda" and not args.check_cuquantum)
    ):
        parser.error(
            "Automatic overlap requires fixed frozen cases, capped reference, planned exchange and >=5 repeats without manual overlap, buckets, placement tuning or fused reports. CUDA requires cuQuantum."
        )
    if args.wire_lookahead and (
        not args.planned_exchange
        or not args.overlap
        or args.buckets
        or args.refine_projection
    ):
        parser.error(
            "--wire-lookahead requires planned exchange and overlap without buckets or projection refinement"
        )
    if args.cycle_rank and (not args.balanced_reference or args.waves or args.buckets):
        parser.error(
            "--cycle-rank requires --balanced-reference and unmodified, unbucketed routing"
        )
    if args.cpu_double_svd and args.device != "cpu":
        parser.error("--cpu-double-svd requires CPU")
    if args.outward_splits and not (args.saturated_cuts and args.planned_exchange):
        parser.error("--outward-splits requires --saturated-cuts --planned-exchange")
    if args.saturated_cuts and (not args.stagger_cuts or args.sweep_edges):
        parser.error(
            "--saturated-cuts requires --stagger-cuts and excludes --sweep-edges"
        )
    if args.stagger_cuts and not args.weighted:
        parser.error("--stagger-cuts requires --weighted")
    if not 0 <= args.cost_floor <= 1 or (args.cost_floor and not args.weighted):
        parser.error("Use --cost-floor in [0,1] with --weighted")
    if args.polar_pipeline and not (
        args.deferred_sweep and args.long_polar and not args.compare_polar_pipeline
    ):
        parser.error(
            "--polar-pipeline requires --deferred-sweep and --long-polar without --compare-polar-pipeline"
        )
    if args.compare_polar_pipeline and not (
        args.placement_plan
        and args.deferred_sweep
        and args.long_polar
        and not args.compare_placement
        and args.repeats >= 5
    ):
        parser.error(
            "--compare-polar-pipeline requires --placement-plan, --deferred-sweep, --long-polar and >=5 repetitions without --compare-placement"
        )
    if args.compare_placement and not args.placement_plan:
        parser.error("--compare-placement requires --placement-plan")
    if args.sweep_exact_edges and not (
        args.long_polar
        and args.stagger_cuts
        and args.balanced_reference
        and not args.saturated_cuts
        and args.expansion_buckets
    ):
        parser.error(
            "--sweep-exact-edges requires --long-polar, --stagger-cuts, --balanced-reference and --expansion-buckets without --saturated-cuts"
        )
    calibrating = args.sweep_placement or args.sweep_edges or args.sweep_exact_edges
    if args.sweep_edges and not args.stagger_cuts:
        parser.error("--sweep-edges requires --stagger-cuts")
    if (args.fused_report or args.compare_fused_report) and not args.planned_exchange:
        parser.error("Fused reports require --planned-exchange")
    comparison = None
    for requested, key, off, on in (
        (args.compare_refine_projection, "refine_projection", "double", "refined"),
        (args.compare_narrow_jacobi, "narrow_jacobi", "standard", "narrow"),
        (
            args.compare_controlled_projection,
            "controlled_projection",
            "full",
            "compact",
        ),
        (args.compare_fast_sweep, "fast_sweep", "serial", "prefix"),
        (args.compare_deferred_sweep, "deferred_sweep", "immediate", "deferred"),
        (args.compare_narrow_sweep, "narrow_sweep", "wide", "narrow"),
        (args.compare_long_sweep, "long_sweep", "eight", "twelve"),
        (args.compare_compact_gates, "compact_gates", "wide", "reduced"),
        (args.compare_edge_graphs, "edge_graphs", "eager", "captured"),
        (args.compare_edge_layers, "edge_layers", "individual", "grouped"),
        (args.compare_packed_sites, "packed_sites", "individual", "packed"),
        (args.compare_bucket_graphs, "bucket_graphs", "eager", "captured"),
        (args.compare_linked_projection, "linked_projection", "separate", "linked"),
        (args.compare_defer_sends, "defer_sends", "immediate", "deferred"),
        (args.compare_direct_p2p, "direct_p2p", "batched", "direct"),
        (args.compare_gram_graphs, "gram_graphs", "eager", "captured"),
        (args.compare_full_balance, "full_balance", "gap", "balance"),
        (args.compare_fused_report, "fused_report", "separate", "fused"),
        (args.compare_single_eigh, "batch_single_eigh", "scalar", "batched"),
    ):
        if not requested:
            continue
        if (
            args.device != "cuda"
            or not args.check_cuquantum
            or args.repeats < 5
            or getattr(args, key)
            or args.placement_plan
            or calibrating
        ):
            parser.error(
                "Comparison requires CUDA, --check-cuquantum, >=5 repetitions and no fixed comparison switch or placement plan/sweep"
            )
        if (
            key not in ("fused_report", "direct_p2p", "defer_sends")
            and not args.streams
        ):
            parser.error("Solver comparison requires --streams")
        comparison = (key, off, on)
    if args.placement_plan or calibrating:
        if not (
            args.cases
            and args.check_cuquantum
            and args.weighted
            and args.cost_floor == 0.35
        ):
            parser.error(
                "Placement requires --cases --check-cuquantum --weighted --cost-floor 0.35"
            )
        if calibrating and args.placement_plan:
            parser.error("Separate placement calibration from replay")
        if (calibrating or args.compare_placement) and args.repeats < 5:
            parser.error("Placement timings require >= 5 repetitions")
    if args.overlap_plan and (comparison or calibrating or args.compare_placement):
        parser.error("Overlap replay requires fixed execution settings")
    plan_path = args.route_plan or args.placement_plan or args.overlap_plan
    if plan_path:
        if plan_path.resolve() == args.output.resolve():
            parser.error("Use separate plan and output files")
        if args.device == "cuda" and not args.check_cuquantum:
            parser.error("CUDA route replay requires --check-cuquantum")
    if args.weak and not (
        args.weighted
        and args.waves
        and args.inward
        and args.overlap
        and args.cost_floor == 0.35
        and args.repeats >= 5
    ):
        parser.error(
            "--weak requires --weighted --waves --inward --overlap --cost-floor 0.35 and >=5 repeats"
        )
    if args.repeats < 1:
        parser.error("Positive repetitions required")
    for key in list(os.environ):
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[key]
    if args.wire_lookahead:
        os.environ["FQ_MPS_WIRE_LOOKAHEAD"] = "1"
    if args.cycle_rank:
        os.environ["FQ_MPS_CYCLE_RANK"] = "1"
    if args.cpu_double_svd:
        os.environ["FQ_MPS_CPU_DOUBLE_SVD"] = "1"
    os.environ["FQ_MPS_BALANCED_SVD"] = "auto"
    if (args.defer_sends or args.compare_defer_sends) and not args.stream_ordered:
        parser.error("Deferred sends require --stream-ordered")
    if args.defer_sends:
        os.environ["FQ_MPS_DEFER_SENDS"] = "1"
    if (args.direct_p2p or args.compare_direct_p2p) and not args.stream_ordered:
        parser.error("Direct P2P requires --stream-ordered")
    if args.direct_p2p:
        os.environ["FQ_MPS_DIRECT_P2P"] = "1"
    if args.stream_ordered and (not args.planned_exchange or args.device != "cuda"):
        parser.error("--stream-ordered requires --planned-exchange and CUDA")
    if args.grouped_residual:
        if args.device != "cuda":
            parser.error("--grouped-residual requires CUDA")
        os.environ["FQ_MPS_GROUPED_RESIDUAL"] = "1"
    if args.reuse_forward_schedule and not args.planned_exchange:
        parser.error("--reuse-forward-schedule requires --planned-exchange")
    if args.packed_forward_reports and not args.fused_report:
        parser.error("--packed-forward-reports requires --fused-report")
    if args.reuse_forward_reports and not args.fused_report:
        parser.error("--reuse-forward-reports requires --fused-report")
    if args.fused_report:
        os.environ["FQ_MPS_FUSED_REPORT"] = "1"
    if args.planned_exchange:
        os.environ["FQ_MPS_PLANNED_EXCHANGE"] = "1"
    if args.exact_controls and args.triton:
        os.environ["FQ_TRITON_MPS_CONTROLLED"] = "1"
    if args.structural_rank:
        os.environ["FQ_MPS_STRUCTURAL_RANK"] = "1"
    if args.validation_sites and not (
        args.cases
        and len(set(args.cases)) == len(args.cases)
        and args.frozen_inputs
        and args.balanced_reference
        and args.cycle_rank
        and not args.check_cuquantum
        and args.device == "cpu"
    ):
        parser.error(
            "--validation-sites requires CPU frozen capped cycle cases without inline cuQuantum"
        )
    if args.cuq_cycle and not (
        args.check_cuquantum and args.frozen_inputs and args.cycle_rank and args.cases
    ):
        parser.error(
            "--cuq-cycle requires --check-cuquantum --frozen-inputs --cycle-rank --cases"
        )
    if args.check_cuquantum and args.device != "cuda":
        parser.error("--check-cuquantum requires CUDA")
    if args.boundary_buckets:
        if not args.buckets:
            parser.error("--boundary-buckets requires --buckets")
        os.environ["FQ_MPS_BOUNDARY_BUCKETS"] = "1"
    if args.shard_svd_stats:
        if not args.triton:
            parser.error("--shard-svd-stats requires --triton")
        os.environ["FQ_MPS_SHARD_SVD_STATS"] = "1"
    if args.chain_graphs:
        if not (args.streams and args.inward and args.planned_exchange):
            parser.error(
                "--chain-graphs requires --streams --inward --planned-exchange"
            )
        os.environ["FQ_MPS_CHAIN_GRAPHS"] = "1"
    if args.half_projection:
        if not (args.partial_projection and args.buckets and args.triton):
            parser.error(
                "--half-projection requires --partial-projection --buckets --triton"
            )
        os.environ["FQ_MPS_HALF_PROJECTION"] = "1"
    if args.partial_projection:
        if not args.streams:
            parser.error("--partial-projection requires --streams")
        os.environ["FQ_MPS_SHARD_PARTIAL_PROJECTION"] = "1"
    if (args.refine_projection or args.compare_refine_projection) and not (
        args.planned_exchange and args.projection_graphs and args.structural_rank
    ):
        parser.error(
            "Refinement requires --planned-exchange --projection-graphs --structural-rank"
        )
    if (args.linked_projection or args.compare_linked_projection) and not (
        args.refine_projection and args.gram_graphs
    ):
        parser.error("Linked projection requires --refine-projection and --gram-graphs")
    if args.linked_projection:
        os.environ["FQ_MPS_LINKED_PROJECTION"] = "1"
    if args.refine_projection:
        os.environ["FQ_MPS_REFINE_PROJECTION"] = "1"
    if args.narrow_jacobi:
        if not args.streams:
            parser.error("--narrow-jacobi requires --streams")
        os.environ["FQ_MPS_NARROW_JACOBI"] = "1"
    if args.controlled_projection:
        if not args.streams:
            parser.error("--controlled-projection requires --streams")
        os.environ["FQ_MPS_CONTROLLED_PROJECTION"] = "1"
    if (args.fast_sweep or args.compare_fast_sweep) and not args.chain_graphs:
        parser.error("Fast sweep requires --chain-graphs")
    if args.fast_sweep:
        os.environ["FQ_MPS_FAST_SWEEP"] = "1"
    if (args.deferred_sweep or args.compare_deferred_sweep) and not args.fast_sweep:
        parser.error("--deferred-sweep requires --fast-sweep")
    if args.deferred_sweep:
        os.environ["FQ_MPS_DEFERRED_SWEEP"] = "1"
    if (args.long_sweep or args.compare_long_sweep) and not args.fast_sweep:
        parser.error("--long-sweep requires --fast-sweep")
    if args.long_sweep:
        os.environ["FQ_MPS_LONG_SWEEP"] = "1"
    if (args.narrow_sweep or args.compare_narrow_sweep) and not args.fast_sweep:
        parser.error("--narrow-sweep requires --fast-sweep")
    if args.extended_prefix:
        if not (args.narrow_sweep and args.long_sweep):
            parser.error("--extended-prefix requires --long-sweep and --narrow-sweep")
        os.environ["FQ_MPS_EXTENDED_PREFIX"] = "1"
    if args.polar_pipeline:
        os.environ["FQ_MPS_POLAR_PIPELINE"] = "1"
    if args.long_polar:
        if not (args.polar_sweep and args.narrow_sweep and args.long_sweep):
            parser.error(
                "--long-polar requires --polar-sweep, --narrow-sweep and --long-sweep"
            )
        os.environ["FQ_MPS_LONG_POLAR"] = "1"
    if args.polar_sweep:
        if not (args.exact_controls and args.fast_sweep and args.planned_exchange):
            parser.error(
                "--polar-sweep requires --exact-controls, --fast-sweep and --planned-exchange"
            )
        os.environ["FQ_MPS_POLAR_SWEEP"] = "1"
    if args.wide_prefix:
        if not args.extended_prefix:
            parser.error("--wide-prefix requires --extended-prefix")
        os.environ["FQ_MPS_WIDE_PREFIX"] = "1"
    if args.narrow_sweep:
        os.environ["FQ_MPS_NARROW_SWEEP"] = "1"
    if (
        args.compact_gates or args.compare_compact_gates
    ) and not args.controlled_projection:
        parser.error("--compact-gates requires --controlled-projection")
    if args.compact_gates:
        os.environ["FQ_MPS_COMPACT_GATES"] = "1"
    if (args.edge_layers or args.compare_edge_layers) and not args.edge_graphs:
        parser.error("Edge layers require --edge-graphs")
    if args.edge_layers:
        os.environ["FQ_MPS_EDGE_LAYERS"] = "1"
    if args.packed_sites:
        if not args.streams:
            parser.error("--packed-sites requires --streams")
        os.environ["FQ_MPS_PACKED_SITES"] = "1"
    if args.bucket_graphs:
        if not args.streams:
            parser.error("--bucket-graphs requires --streams")
        os.environ["FQ_MPS_BUCKET_GRAPHS"] = "1"
    if args.edge_graphs:
        if not args.streams:
            parser.error("--edge-graphs requires --streams")
        os.environ["FQ_MPS_EDGE_GRAPHS"] = "1"
    if args.gram_graphs:
        if not args.streams:
            parser.error("--gram-graphs requires --streams")
        os.environ["FQ_MPS_GRAM_GRAPHS"] = "1"
    if args.full_balance:
        if not args.streams:
            parser.error("--full-balance requires --streams")
        os.environ["FQ_MPS_FULL_BALANCE"] = "1"
    if args.batch_single_eigh:
        if not args.streams:
            parser.error("--batch-single-eigh requires --streams")
        os.environ["FQ_MPS_BATCH_SINGLE_EIGH"] = "1"
    if args.projection_graphs:
        if not args.streams:
            parser.error("--projection-graphs requires --streams")
        os.environ["FQ_MPS_PROJECTION_GRAPHS"] = "1"
    if args.streams:
        if not args.buckets:
            parser.error("--streams requires --buckets")
        os.environ["FQ_MPS_SHARD_STREAMS"] = "1"
    if args.expansion_graphs:
        if not (args.expansion_buckets and args.reuse_forward_schedule):
            parser.error(
                "--expansion-graphs requires --expansion-buckets and --reuse-forward-schedule"
            )
        os.environ["FQ_MPS_EXPANSION_GRAPHS"] = "1"
    if args.expansion_buckets:
        if not (args.buckets and args.exact_controls and args.planned_exchange):
            parser.error(
                "--expansion-buckets requires --buckets, --exact-controls and --planned-exchange"
            )
        os.environ["FQ_MPS_EXPANSION_BUCKETS"] = "1"
    if args.buckets:
        if not args.triton:
            parser.error("--buckets requires --triton")
        os.environ["FQ_MPS_SHARD_BUCKETS"] = "1"
    if args.triton:
        if args.device != "cuda":
            parser.error("--triton requires CUDA")
        os.environ["FQ_TRITON_MPS_SHARDED"] = "1"
    device = torch.device(args.device)
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        if args.stream_ordered:
            dist.init_process_group("nccl", device_id=device, timeout=_p2p_timeout())
        else:
            dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
    try:
        rows = []
        placements = {}
        profiles: dict[str, dict[str, Any]] = {}
        if plan_path:
            from benchmarks.mps_forward_routing import replay_names

            identities = all_gather_json(_rank_identity(device))
            with _validation_phase():
                modes = dict(
                    placement="factorization" if args.weighted else "uniform",
                    cost_floor=args.cost_floor,
                    boundary_waves=args.waves,
                    overlap_boundary_work=args.overlap,
                    inward_canonicalization=args.inward,
                    planned_exchange=args.planned_exchange,
                    structural_rank=args.structural_rank,
                    sharded_triton=args.triton,
                    shard_buckets=args.buckets,
                    shard_streams=args.streams,
                    boundary_buckets=args.boundary_buckets,
                )
                if args.exact_controls:
                    modes["exact_controls"] = True
                if args.outward_splits:
                    modes["outward_splits"] = True
                if args.saturated_cuts:
                    modes["saturated_cuts"] = True
                if args.stagger_cuts:
                    modes["stagger_cuts"] = True
                if args.shard_svd_stats:
                    modes["shard_svd_stats"] = True
                if args.stream_ordered:
                    modes["stream_ordered"] = True
                if args.chain_graphs:
                    modes["chain_graphs"] = True
                if args.half_projection:
                    modes["half_projection"] = True
                if args.projection_graphs:
                    modes["projection_graphs"] = True
                if args.batch_single_eigh:
                    modes["batch_single_eigh"] = True
                if args.grouped_residual:
                    modes["grouped_residual"] = True
                if args.reuse_forward_schedule:
                    modes["reuse_forward_schedule"] = True
                if args.packed_forward_reports:
                    modes["packed_forward_reports"] = True
                if args.reuse_forward_reports:
                    modes["reuse_forward_reports"] = True
                if args.fused_report:
                    modes["fused_report"] = True
                if args.refine_projection:
                    modes["refine_projection"] = True
                if args.narrow_jacobi:
                    modes["narrow_jacobi"] = True
                if args.controlled_projection:
                    modes["controlled_projection"] = True
                if args.fast_sweep:
                    modes["fast_sweep"] = True
                if args.deferred_sweep:
                    modes["deferred_sweep"] = True
                if args.long_sweep:
                    modes["long_sweep"] = True
                if args.extended_prefix:
                    modes["extended_prefix"] = True
                if args.expansion_graphs:
                    modes["expansion_graph"] = True
                if args.expansion_buckets:
                    modes["expansion_buckets"] = True
                if args.polar_sweep:
                    modes["polar_sweep"] = True
                if args.polar_pipeline:
                    modes["polar_pipeline"] = True
                if args.long_polar:
                    modes["long_polar"] = True
                if args.wide_prefix:
                    modes["wide_prefix"] = True
                if args.narrow_sweep:
                    modes["narrow_sweep"] = True
                if args.compact_gates:
                    modes["compact_gates"] = True
                if args.edge_graphs:
                    modes["edge_graphs"] = True
                if args.edge_layers:
                    modes["edge_layers"] = True
                if args.packed_sites:
                    modes["packed_sites"] = True
                if args.bucket_graphs:
                    modes["bucket_graphs"] = True
                if args.linked_projection:
                    modes["linked_projection"] = True
                if args.defer_sends:
                    modes["defer_sends"] = True
                if args.direct_p2p:
                    modes["direct_p2p"] = True
                if args.gram_graphs:
                    modes["gram_graphs"] = True
                if args.full_balance:
                    modes["full_balance"] = True
                content = plan_path.read_bytes()
                digest = hashlib.sha256(content).hexdigest()
                if args.overlap_plan:
                    from benchmarks.mps_overlap_routing import (
                        deployment_mode,
                        load_profiles,
                    )

                    modes.update(
                        cpu_double_svd=args.cpu_double_svd, cycle_rank=args.cycle_rank
                    )
                    profiles = load_profiles(
                        json.loads(content),
                        args.cases,
                        list(identities),
                        modes,
                        cpu=device.type == "cpu",
                        local_world=int(os.environ["LOCAL_WORLD_SIZE"]),
                    )
                elif args.placement_plan:
                    from benchmarks.mps_shard_placement import replay_placements

                    plan = json.loads(content)
                    placements = replay_placements(
                        plan, list(identities), modes, frozen_inputs=args.frozen_inputs
                    )
                    if args.compare_polar_pipeline and plan["version"] != 3:
                        raise ValueError(
                            "Polar pipeline comparison requires an exact edge plan"
                        )
                    if plan["version"] == 3 and (
                        not args.balanced_reference
                        or not set(args.cases) <= placements.keys()
                    ):
                        raise ValueError(
                            "Exact edge replay requires calibrated cases and --balanced-reference"
                        )
                else:
                    args.cases = replay_names(
                        json.loads(content),
                        list(identities),
                        modes,
                        cpu=device.type == "cpu",
                    )
            if len(set(all_gather_json(digest))) != 1:
                raise ValueError("Mismatched plans across ranks")
        if comparison:
            from benchmarks.mps_strong_scaling import CASES as FIXED_CASES

            if dist.get_world_size() < 2:
                raise ValueError("Comparison requires multiple ranks")
            args.cases = [c.name for c in FIXED_CASES]
        selected = (
            weak_cases(dist.get_world_size())
            if args.weak
            else tuple(CASES[name] for name in args.cases)
        )
        if args.sweep_exact_edges:
            from benchmarks.mps_shard_placement import check_exact_edges

            for case in selected:
                check_exact_edges(case.name, dist.get_world_size())
        for case in selected:
            overlap = args.overlap
            if profiles:
                source = profiles[case.name]
                mode = deployment_mode(
                    source["overlap_selection"],
                    dist.get_world_size(),
                    len(source["samples_ms"]),
                )
                overlap = mode != "off"
                os.environ["FQ_MPS_WIRE_LOOKAHEAD"] = "1" if mode == "wire" else "0"
            default = (args.cost_floor, 0)
            chosen = placements.get(case.name, default)
            levels = (chosen,)
            if calibrating:
                from benchmarks.mps_shard_placement import placement_sweep

                levels = placement_sweep(args.sweep_edges, exact=args.sweep_exact_edges)
            elif args.compare_polar_pipeline:
                levels = (chosen,) * 4
            elif args.compare_placement:
                levels = (default, chosen, chosen, default)
            elif comparison:
                levels = (default,) * 4
            blocks = []
            for index, (floor, edge) in enumerate(levels):
                if args.compare_polar_pipeline:
                    os.environ["FQ_MPS_POLAR_PIPELINE"] = (
                        "1" if index in (1, 2) else "0"
                    )
                if comparison:
                    os.environ["FQ_MPS_" + comparison[0].upper()] = (
                        "1" if index in (1, 2) else "0"
                    )
                with (
                    (
                        _reuse_forward_schedule()
                        if args.reuse_forward_schedule
                        else nullcontext()
                    ),
                    (
                        _forward_report_stats(packed=True)
                        if args.packed_forward_reports
                        else nullcontext()
                    ),
                    (
                        _reuse_forward_reports()
                        if args.reuse_forward_reports
                        else nullcontext()
                    ),
                ):
                    row = measure(
                        case,
                        device,
                        args.repeats,
                        weighted=args.weighted,
                        waves=args.waves,
                        overlap=overlap,
                        auto_overlap=args.auto_overlap,
                        inward=args.inward,
                        stream_ordered=args.stream_ordered,
                        check_cuquantum=args.check_cuquantum,
                        cuq_cycle=args.cuq_cycle,
                        validation_sites=args.validation_sites,
                        balanced_reference=args.balanced_reference,
                        frozen_inputs=args.frozen_inputs,
                        verify_replays=args.frozen_inputs
                        and (args.weak or args.balanced_reference),
                        exact_controls=args.exact_controls,
                        cost_floor=floor,
                        stagger_cuts=args.stagger_cuts,
                        saturated_cuts=args.saturated_cuts,
                        outward_splits=args.outward_splits,
                        edge_sites=edge,
                    )
                if len(levels) > 1:
                    with _validation_phase():
                        if row is not None:
                            if args.compare_polar_pipeline:
                                print(
                                    case.name,
                                    "pipeline",
                                    index,
                                    row["median_ms"],
                                    row["transport_ok"],
                                    row["passed"],
                                    flush=True,
                                )
                            if not row["passed"]:
                                raise ValueError(
                                    f"Failed block validation for {case.name} at {floor}"
                                )
                            if comparison:
                                key, off, on = comparison
                                row["implementation"] = on if row[key] else off
                            if args.sweep_exact_edges:
                                print(
                                    case.name,
                                    "edge",
                                    edge,
                                    row["median_ms"],
                                    row["passed"],
                                    flush=True,
                                )
                            blocks.append(row)
            # Rank zero may fail to write or format a report. Propagate that
            # failure before peers enter the next circuit's timed barriers.
            with _validation_phase():
                if row is not None:
                    if profiles:
                        from benchmarks.mps_strong_scaling import _check

                        row.update(
                            overlap_selection=source["overlap_selection"],
                            overlap_plan_sha256=digest,
                            overlap_plan_repeats=len(source["samples_ms"]),
                        )
                        if row["gate_sha256"] != source["gate_sha256"] or [
                            r["sites"] for r in row["rank_ownership"]
                        ] != [r["sites"] for r in source["rank_ownership"]]:
                            raise ValueError("Overlap plan input or partition changed")
                        _check(
                            row,
                            case,
                            dist.get_world_size(),
                            rows[0] if rows else row,
                            parity_only=True,
                            cpu_diagnostic=device.type == "cpu",
                        )
                    if args.route_plan:
                        row["route_plan_sha256"] = digest
                    if calibrating:
                        row = dict(blocks[-1], series=blocks)
                        if args.sweep_exact_edges:
                            row["exact_edge_sweep"] = True
                    if (
                        args.compare_placement
                        or args.compare_polar_pipeline
                        or comparison
                    ):
                        row = dict(blocks[1], paired=blocks)
                    if args.placement_plan:
                        row.update(
                            placement_plan_sha256=digest,
                            requested_cost_floor=args.cost_floor,
                            placement_calibrated=case.name in placements,
                        )
                    rows.append(row)
                    args.output.write_text(
                        json.dumps(rows, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                    print(
                        case.name,
                        row["median_ms"],
                        row["fidelity_vs_local"],
                        row["passed"],
                        flush=True,
                    )
        if not all(r["passed"] for r in rows):
            raise SystemExit(1)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
