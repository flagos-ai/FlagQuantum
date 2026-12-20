"""Paired pure forward diagnostic for bounded native CX circuits.

Run under torchrun. Both paths use identical IR and gates. This is separate
from the cuQuantum certification suite and cannot establish a release claim.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

import flagquantum as fq
from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    Case,
    Gate,
    fidelity,
    gates_for,
    inner,
)
from benchmarks.mps_sharded_forward import (
    _validation_phase,
    boundary_waves,
    plan_sites,
)
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)
from flagquantum.runtime.executors.mps.metadata_transport import all_gather_json
from flagquantum.runtime.executors.mps.transport import (
    forward_sends_by_peer,
    reset_mps_p2p_stats,
)
from flagquantum.simulation.mps import run_mps


def rotations(case: Case) -> list[Gate]:
    """Same seeded angles as gates_for, with one final rounding to complex64."""
    rng = torch.Generator().manual_seed(case.seed)
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    gates = []
    for layer in range(case.depth):
        for i in range(case.wires):
            a, z = (torch.randn(2, generator=rng) / 2).double()
            ry = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()]).reshape(2, 2)
            rz = torch.diag(torch.stack([(-1j * z).exp(), (1j * z).exp()]))
            gates.append(((i,), (rz @ ry.to(torch.complex128)).to(torch.complex64)))
        gates.extend(((q, q + 1), cx) for q in range(layer % 2, case.wires - 1, 2))
    return gates


def spectral_reference(case: Case, gates: list[Gate]) -> list[torch.Tensor]:
    """Expand CX as I ⊗ |+><+| + Z ⊗ |-><-|, independently of control slicing."""
    zero = torch.tensor([1, 0], dtype=torch.complex128)
    sites = [zero.reshape(1, 2, 1)] * case.wires
    z = torch.diag(torch.tensor([1, -1], dtype=zero.dtype))
    plus = torch.ones(2, 2, dtype=zero.dtype) * 0.5
    minus = z @ plus @ z
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    for wires, matrix in gates:
        q = wires[0]
        site = sites[q]
        if len(wires) == 1:
            sites[q] = torch.einsum("ij,ljr->lir", matrix.to(z.dtype), site)
        else:
            if wires != (q, q + 1) or not torch.equal(matrix, cx):
                raise ValueError("Expected forward adjacent CX")
            sites[q] = torch.cat((site, torch.einsum("ij,ljr->lir", z, site)), 2)
            sites[q + 1] = torch.cat(
                [torch.einsum("ij,ljr->lir", m, sites[q + 1]) for m in (plus, minus)], 0
            )
    return sites


@torch.no_grad()
def measure(case: Case, device: torch.device, precise: bool, repeats: int) -> dict:
    rank, world = dist.get_rank(), dist.get_world_size()
    gates = rotations(case) if precise else gates_for(case)
    plan = plan_sites(case, gates, world, cost_floor=0.35)
    source = fq.Circuit(case.wires, device=device, dtype=torch.complex64)
    for wires, gate in boundary_waves(gates, plan):
        if len(wires) == 2:
            source.cx(*wires)
        else:
            source.any(*wires, matrix=gate.to(device), name="prebuilt")
    ir = source.to_ir()
    times = [[], []]
    local_times = [[], []]
    report = {}
    outputs = []
    # Each path runs once more outside timing to gather the state and counters.
    for pair in range(repeats + 2):
        validate = pair == repeats + 1
        for active in [0, 1] if validate or pair % 2 else [1, 0]:
            os.environ["FQ_MPS_CONTROLLED_EXPANSION"] = str(active)
            reset_mps_p2p_stats()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dist.barrier()
            start = time.perf_counter()
            if world == 1:
                state = run_mps(source, device=device, max_bond=case.cap)
            else:
                result = execute_torch_distributed_mps_forward(
                    ir,
                    device=device,
                    dtype=torch.complex64,
                    max_bond=case.cap,
                    rebalance_threshold=float("inf"),
                    site_ownership=plan,
                    overlap_boundary_work=True,
                    inward_canonicalization=True,
                    controlled_expansion=bool(active),
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = (time.perf_counter() - start) * 1000
            if not validate:
                duration = torch.tensor(elapsed, device=device, dtype=torch.float64)
                dist.all_reduce(duration, op=dist.ReduceOp.MAX)
                if pair:
                    times[active].append(duration.item())
                    local_times[active].append(elapsed)
                if world == 1:
                    del state
                else:
                    del result
                continue
            peers = all_gather_json(forward_sends_by_peer())
            samples = all_gather_json(local_times[active])
            if world > 1:
                state = gather_mps_for_validation(result)
            with _validation_phase():
                if rank == 0:
                    assert state is not None
                    sites = [t[0].cpu() for t in state.tensors]
                    outputs.append(sites)
                    sends = sum(v[0] for peer in peers for v in peer.values())
                    expected = (world - 1) * (1 if active else case.depth + 1)
                    if sends != expected or times[active] != list(
                        map(max, zip(*samples, strict=True))
                    ):
                        raise ValueError("Unexpected send count or rank timing")
                    methods = {}
                    if world > 1:
                        for r in result.truncation_records:
                            methods[r["method"]] = methods.get(r["method"], 0) + 1
                        count = sum(len(w) == 2 for w, _ in gates)
                        if (
                            sum(methods.values()) != count
                            or methods.get("controlled_expansion", 0) != count * active
                        ):
                            raise ValueError("Unexpected number of controlled updates")
                    else:
                        count = sum(len(w) == 2 for w, _ in gates)
                        if state.controlled_expansion_count != count * active:
                            raise ValueError("Local controlled update count mismatch")
                        methods["controlled_expansion"] = (
                            state.controlled_expansion_count
                        )
                    report["expanded" if active else "standard"] = dict(
                        median_ms=statistics.median(times[active]),
                        samples_ms=times[active],
                        per_rank_ms=samples,
                        methods=methods,
                        sends_by_peer=peers,
                        tensor_sends=sends,
                        payload_bytes=sum(
                            v[1] for peer in peers for v in peer.values()
                        ),
                        output_bytes=sum(t.nbytes for t in sites),
                        canonical_residual=result.canonicalization.residual
                        if world > 1
                        else None,
                    )
            del state
            if world > 1:
                del result
    with _validation_phase():
        if rank == 0:
            reference = spectral_reference(case, gates)
            ref_norm = inner(reference, reference).real
            for name, sites in zip(("standard", "expanded"), outputs, strict=True):
                norm = inner(sites, sites).real
                score = fidelity(sites, reference)
                row = report[name]
                row.update(
                    norm2=norm,
                    fidelity=score,
                    accuracy_passed=abs(norm - 1) <= NORM_TOL
                    and abs(ref_norm - 1) <= NORM_TOL
                    and abs(score - 1) <= FIDELITY_TOL
                    and (world == 1 or row["canonical_residual"] <= FIDELITY_TOL),
                )
            report.update(
                case=case.name,
                world_size=world,
                device=str(device),
                backend=str(dist.get_backend()),
                torch_version=str(torch.__version__),
                input_mode="rounded_once" if precise else "fixed",
                reference_norm2=ref_norm,
                mutual_fidelity=fidelity(*outputs),
                raw_time_ratio=report["standard"]["median_ms"]
                / report["expanded"]["median_ms"],
                release_gate_allowed=False,
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--wires", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 6 or args.repeats % 2 or args.wires < 10:
        parser.error("Use at least 10 wires and an even number of pairs >=6")
    for key in list(os.environ):
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[key]
    os.environ["FQ_MPS_BALANCED_SVD"] = "auto"
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    try:
        rows = []
        for precise in [False, True]:
            row = measure(
                Case("brickwork", args.wires, 10, 32, 302),
                device,
                precise,
                args.repeats,
            )
            with _validation_phase():
                if dist.get_rank() == 0:
                    rows.append(row)
                    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False))
                    print(
                        row["case"],
                        row["input_mode"],
                        row["raw_time_ratio"],
                        row["standard"]["accuracy_passed"],
                        row["expanded"]["accuracy_passed"],
                        flush=True,
                    )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
