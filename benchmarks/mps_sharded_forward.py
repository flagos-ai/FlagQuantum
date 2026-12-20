"""Measure one MPS circuit across real torchrun ranks, with untimed validation."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

import flagquantum as fq
from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    STRESS,
    SUITE,
    Case,
    Gate,
    dense,
    expanded,
    fidelity,
    flatten,
    gates_for,
    inner,
)
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)
from flagquantum.runtime.executors.mps.metadata_transport import all_gather_json
from flagquantum.runtime.executors.mps.state import (
    gate_aligned_cost_aware_mps_ownership,
    initial_mps_ownership,
)
from flagquantum.runtime.executors.mps.transport import (
    mps_p2p_stats,
    reset_mps_p2p_stats,
)
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.forward_plan import cap_may_bind

CASES = {c.name: c for c in (*SUITE, *STRESS)}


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


def ownership_check(rows: list[dict[str, Any]], wires: int, gates: list[Gate]) -> bool:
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
                messages[peer] += 2
    return all(
        r["local_gates"] == local[i]
        and r["boundary_gates"] == boundaries
        and r["boundary_messages"] == messages[i]
        and (r["boundary_bytes"] > 0) == (messages[i] > 0)
        for i, r in enumerate(rows)
    )


def make_circuit(case: Case, gates: list[Gate], device: torch.device) -> fq.Circuit:
    circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex64)
    for wires, matrix in gates:
        circuit.any(*wires, matrix=matrix.to(device), name="prebuilt")
    return circuit


def plan_sites(
    case: Case, gates: list[Gate], world_size: int
) -> tuple[tuple[int, ...], ...]:
    """Estimate final bond shapes without inspecting numerical tensor values."""
    widths = [1] * (case.wires + 1)
    for pair, _ in gates:
        if len(pair) == 1:
            continue
        left, right = sorted(pair)
        if right != left + 1:
            raise ValueError("Site planning requires adjacent gates")
        widths[right] = min(case.cap, 2 * widths[left], 2 * widths[right + 1])
    return gate_aligned_cost_aware_mps_ownership(widths, world_size, alignment=1)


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


@torch.no_grad()
def measure(
    case: Case,
    device: torch.device,
    repeats: int,
    *,
    weighted: bool = False,
    waves: bool = False,
    overlap: bool = False,
) -> dict[str, Any] | None:
    original = gates_for(case)
    source = make_circuit(case, original, device)
    centered = cap_may_bind(source.to_ir(), (1,) * (case.wires - 1), case.cap)
    gates = routed(original, centered=centered)
    ownership = plan_sites(case, gates, dist.get_world_size()) if weighted else None
    if waves:
        gates = boundary_waves(
            gates, ownership or initial_mps_ownership(case.wires, dist.get_world_size())
        )
    ir = make_circuit(case, gates, device).to_ir()
    samples = []
    for iteration in range(repeats + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        reset_mps_p2p_stats()
        dist.barrier()
        start = time.perf_counter()
        result = execute_torch_distributed_mps_forward(
            ir,
            device=device,
            dtype=torch.complex64,
            max_bond=case.cap,
            rebalance_threshold=float("inf"),
            site_ownership=ownership,
            overlap_boundary_work=overlap,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        duration = torch.tensor(
            (time.perf_counter() - start) * 1000, device=device, dtype=torch.float64
        )
        dist.all_reduce(duration, op=dist.ReduceOp.MAX)
        if iteration:
            samples.append(duration.item())
        if iteration < repeats:
            del result
    state = result.shard_state
    rows = list(
        all_gather_json(
            dict(
                rank=state.rank,
                sites=sorted(state.local_tensors),
                bytes=sum(
                    x.numel() * x.element_size() for x in state.local_tensors.values()
                ),
                p2p=mps_p2p_stats(),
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
    # Validation deliberately reconstructs the state outside timed execution.
    gathered = gather_mps_for_validation(result)
    if state.rank:
        return None
    assert gathered is not None
    actual = [t[0] for t in gathered.tensors]
    local = run_mps(source, device=device, max_bond=case.cap)
    baseline = [t[0] for t in local.tensors]
    overlap_score = fidelity(actual, baseline)
    norm = inner(actual, actual).real
    norm_delta = abs(norm - inner(baseline, baseline).real)
    if case.wires <= 12:
        ref = dense(case.wires, original).to(device)
        score = float(
            torch.vdot(ref, flatten(actual)).abs().square()
            / (norm * torch.vdot(ref, ref).real)
        )
    else:
        score = fidelity(actual, expanded(case.wires, original, device))
    ownership_ok = ownership_check(rows, case.wires, gates)
    # Both participants report the two boundary payloads. The transport
    # counts each send once, plus one QR transfer per cut in the final sweep.
    transfers = sum(r["boundary_messages"] for r in rows) // 2
    sends = sum(r["p2p"]["logical_tensor_count"] for r in rows)
    transport_ok = sends == transfers + state.world_size - 1
    exact = (
        case.family == "ghz"
        or case.cap >= 2 ** (case.wires // 2)
        or (case.family == "brickwork" and case.cap >= 2**case.depth)
    )
    passed = (
        ownership_ok
        and transport_ok
        and abs(overlap_score - 1) <= FIDELITY_TOL
        and norm_delta <= NORM_TOL
        and (
            not exact or (abs(score - 1) <= FIDELITY_TOL and abs(norm - 1) <= NORM_TOL)
        )
    )
    info = result.summary()
    return dict(
        case=asdict(case),
        boundary_waves=waves,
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
        memory=dict(tensor_bytes_by_rank=result.rank_tensor_bytes),
        communication=dict(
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
        fidelity_vs_local=overlap_score,
        norm2=norm,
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
    parser.add_argument("--cases", nargs="+", choices=list(CASES), required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--waves", action="store_true")
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Positive repetitions required")
    for key in list(os.environ):
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[key]
    os.environ["FQ_MPS_BALANCED_SVD"] = "auto"
    device = torch.device(args.device)
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
    try:
        rows = []
        for name in args.cases:
            row = measure(
                CASES[name],
                device,
                args.repeats,
                weighted=args.weighted,
                waves=args.waves,
                overlap=args.overlap,
            )
            if row is not None:
                rows.append(row)
                args.output.write_text(
                    json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                print(
                    name,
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
