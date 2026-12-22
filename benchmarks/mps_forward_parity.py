"""Paired local MPS forward benchmark with independent accuracy checks.

Run from the repository root with python -m benchmarks.mps_forward_parity.
No gradients, sampling, Hamiltonian evaluation or gate creation in timing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps

Gate = tuple[tuple[int, ...], torch.Tensor]
Sites = list[torch.Tensor]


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


SUITE = (
    Case("ghz", 64, 1, 2),
    Case("qft", 10, 1, 32),
    Case("swap", 10, 6, 32),
    Case("random", 10, 8, 32),
    Case("qaoa", 12, 3, 64),
    Case("tfim", 12, 4, 64),
    Case("brickwork", 32, 5, 32),
    Case("brickwork", 32, 14, 32),
    Case("brickwork", 64, 16, 64),
)
STRESS = (
    Case("brickwork", 32, 14, 16, 302),
    Case("brickwork", 48, 12, 16, 777),
    Case("brickwork", 32, 14, 32, 777),
    Case("brickwork", 24, 10, 13, 123),
    Case("random", 10, 8, 8, 777),
    Case("qaoa", 12, 5, 8, 123),
    Case("tfim", 12, 6, 8, 777),
)
LONG = (
    Case("brickwork", 512, 10, 16, 302),
    Case("brickwork", 512, 12, 32, 777),
    Case("brickwork", 1024, 10, 16, 302),
)
SUITES = {"core": SUITE, "stress": STRESS, "long": LONG}
# Each pair changes only the cap. The larger cap holds every CX expansion.
PRECISION_CASES = (
    Case("brickwork", 512, 10, 16, 302),
    Case("brickwork", 512, 10, 32, 302),
    Case("brickwork", 512, 12, 32, 777),
    Case("brickwork", 512, 12, 64, 777),
)
# The precision pairs overlap LONG. Keep them outside the pooled cohort.
SWEEP_CASES = tuple(
    Case("sweep", wires, 4, 8, seed) for wires in (8, 10, 12) for seed in (4101, 4102)
)
# Keep the exact-routing study separate from the original 19-case cohort.
ROUTING_CASES = tuple(
    Case("random", wires, 8, 1 << (wires // 2), seed)
    for wires in range(8, 13)
    for seed in (933, 934, 935)
)
TRIALS = {
    **SUITES,
    "precision": PRECISION_CASES,
    "sweep": SWEEP_CASES,
    "routing": ROUTING_CASES,
}
DRIVERS = ("gesvd", "gesvdj", "gesvdp")
FIDELITY_TOL = 1e-5
NORM_TOL = 1e-4


def gates_for(case: Case, *, double: bool = False) -> list[Gate]:
    """Construct CPU gates directly at the requested precision."""
    dtype = torch.complex128 if double else torch.complex64
    real = torch.float64 if double else torch.float32
    rng = torch.Generator().manual_seed(case.seed)
    n = case.wires
    if case.family == "sweep":
        # Householder reflections give dense, non-diagonal two-site gates.
        # Only the traversal direction changes. Wire order remains ascending.
        gates: list[Gate] = []
        for layer in range(case.depth):
            bonds = range(n - 1)
            for left in bonds if layer % 2 == 0 else reversed(bonds):
                parts = torch.randint(-31, 32, (4, 2), generator=rng).double()
                v = torch.view_as_complex(parts)
                norm = parts.square().sum()
                if norm == 0:
                    raise ValueError("Empty reflection vector")
                gate = torch.eye(4, dtype=v.dtype) - 2 * torch.outer(v, v.conj()) / norm
                gates.append(((left, left + 1), gate.to(dtype)))
        return gates
    h = torch.tensor([[1, 1], [1, -1]], dtype=dtype) / math.sqrt(2)
    x = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    eye = torch.eye(2, dtype=dtype)
    cx = torch.block_diag(eye, x)
    swap = torch.eye(4, dtype=dtype)[[0, 2, 1, 3]]
    result: list[Gate] = []
    if case.family == "ghz":
        return [((0,), h)] + [((q, q + 1), cx) for q in range(n - 1)]
    if case.family == "qft":
        result.append(((0,), x))
        for q in range(n):
            result.append(((q,), h))
            for j in range(q + 1, n):
                phase = torch.tensor(
                    [0.0, 0.0, 0.0, math.pi / (2 ** (j - q))], dtype=real
                )
                result.append(((q, j), torch.diag((1j * phase).exp())))
        return result + [((q, n - 1 - q), swap) for q in range(n // 2)]
    if case.family in ("qaoa", "tfim"):
        result.extend(((q,), h) for q in range(n))
        for _ in range(case.depth):
            a, b = torch.randn(2, generator=rng, dtype=real)
            zz = torch.diag(
                (-1j * a * torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=real)).exp()
            )
            rx = b.cos() * eye - 1j * b.sin() * x
            result.extend(((q, q + 1), zz) for q in range(n - 1))
            if case.family == "qaoa":
                result.append(((0, n - 1), zz))
            result.extend(((q,), rx) for q in range(n))
        return result
    if case.family not in ("swap", "random", "brickwork"):
        raise ValueError("Unknown circuit family")
    for layer in range(case.depth):
        for i in range(n):
            a, b = torch.randn(2, generator=rng, dtype=real) / 2
            ry = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()]).reshape(2, 2)
            rz = torch.diag(torch.stack([(-1j * b).exp(), (1j * b).exp()]))
            result.append(((i,), rz @ ry.to(dtype)))
        order = (
            torch.randperm(n, generator=rng).tolist()
            if case.family == "random"
            else list(range(n))
        )
        for i in range(layer % 2, n - 1, 2):
            result.append(
                ((order[i], order[i + 1]), swap if case.family == "swap" else cx)
            )
    return result


def gate_digest(gates: list[Gate]) -> str:
    """Bind capped comparisons to the ordered CPU complex64 inputs."""
    digest = hashlib.sha256()
    for wires, matrix in gates:
        if matrix.dtype != torch.complex64 or matrix.shape != (2 ** len(wires),) * 2:
            raise ValueError("Expected prebuilt complex64 gate matrices")
        digest.update(json.dumps(wires, separators=(",", ":")).encode("ascii"))
        digest.update(
            matrix.detach()
            .cpu()
            .resolve_conj()
            .numpy()
            .astype("<c8", copy=False)
            .tobytes()
        )
    return digest.hexdigest()


def dense(n: int, gates: list[Gate]) -> torch.Tensor:
    """Independent small-circuit reference, never used for timing."""
    if n > 12:
        raise ValueError("Dense reference restricted to 12 wires")
    state = torch.zeros([2] * n, dtype=torch.complex128)
    state.flatten()[0] = 1
    for wires, gate in gates:
        axes = list(wires) + [q for q in range(n) if q not in wires]
        updated = gate.to(torch.complex128) @ state.permute(axes).reshape(
            2 ** len(wires), -1
        )
        state = updated.reshape([2] * n).permute([axes.index(q) for q in range(n)])
    return state.flatten()


def expanded(n: int, gates: list[Gate], device: torch.device) -> Sites:
    """Uncompressed exact CX expansion. Reject any other two-site gate."""
    zero = torch.tensor([1, 0], device=device, dtype=torch.complex128)
    sites = [zero.reshape(1, 2, 1)] * n
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    for wires, gate in gates:
        q = wires[0]
        left = sites[q]
        if len(wires) == 1:
            sites[q] = torch.einsum(
                "ij,ljr->lir", gate.to(device=device, dtype=left.dtype), left
            )
        else:
            if wires != (q, q + 1) or not torch.equal(gate, cx):
                raise ValueError("Large reference requires adjacent oriented CX")
            right = sites[q + 1]
            sites[q] = torch.cat(
                [left * zero[:, None], left * zero.flip(0)[:, None]], 2
            )
            sites[q + 1] = torch.cat([right, right.flip(1)], 0)
    return sites


def flatten(sites: Sites) -> torch.Tensor:
    if len(sites) > 12:
        raise ValueError("No large statevector materialization")
    state = sites[0].to(torch.complex128)
    for site in sites[1:]:
        state = torch.tensordot(state, site.to(torch.complex128), dims=([-1], [0]))
    return state.flatten()


def inner(a: Sites, b: Sites) -> complex:
    env = torch.ones(1, 1, device=a[0].device, dtype=torch.complex128)
    for x, y in zip(a, b, strict=True):
        x, y = x.to(env.dtype), y.to(env.dtype)
        env = x[:, 0].mH @ env @ y[:, 0] + x[:, 1].mH @ env @ y[:, 1]
    return complex(env.item())


def fidelity(a: Sites, b: Sites) -> float:
    denom = inner(a, a).real * inner(b, b).real
    if not math.isfinite(denom) or denom <= 0:
        raise ValueError("Invalid MPS norm")
    return abs(inner(a, b)) ** 2 / denom


def stamp() -> float:
    torch.cuda.synchronize()
    return time.perf_counter() * 1000


@torch.no_grad()
def run_cuquantum(
    case: Case,
    operands: list[tuple[list[int], torch.Tensor]],
    name: str,
    check: bool,
    *,
    initial: Sites | None = None,
    abs_cutoff: float | None = None,
    double: bool = False,
) -> tuple[float, Sites]:
    """Compute NetworkState MPS on visible device zero from prebuilt gates."""
    from cuquantum import tensornet
    from cuquantum.tensornet.experimental import MPSConfig, NetworkState

    # Earlier cuTensorNet NetworkState releases select the device through
    # NetworkOptions. Both paths compute the same MPS on visible device zero.
    options: dict[str, Any] = {"blocking": "auto"}
    execution: dict[str, Any] = {}
    if hasattr(tensornet, "ExecutionCUDA"):
        execution["execution"] = tensornet.ExecutionCUDA(device_id=0)
    else:
        options["device_id"] = 0
    network = NetworkState(
        [2] * case.wires,
        dtype="complex128" if double else "complex64",
        config=MPSConfig(
            max_extent=case.cap,
            algorithm=name,
            canonical_center=None,
            abs_cutoff=abs_cutoff,
            rel_cutoff=None,
            discarded_weight_cutoff=None,
        ),
        options=tensornet.NetworkOptions(**options),
        **execution,
    )
    try:
        if initial is not None:
            network.set_initial_mps(
                [initial[0].squeeze(0), *initial[1:-1], initial[-1].squeeze(-1)]
            )
        for targets, matrix in operands:
            network.apply_tensor_operator(targets, matrix, unitary=True, gradient=False)
        start = stamp()
        result = network.compute_output_state()
        end = stamp()
        return end - start, [
            a.reshape(1 if i == 0 else a.shape[0], 2, -1).clone()
            for i, a in enumerate(result)
        ] if check else []
    finally:
        network.free()


def cycle_stop(case: Case, gates: list[Gate]) -> int | None:
    """Choose a prefix from the original gate bytes before inspecting results."""
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.mps.controlled import diagonal_cycle_closure

    if case.cap <= 4 or requires_unit_fidelity(case):
        return None
    prefix = []
    for wires, matrix in gates:
        prefix.append(Instruction("prebuilt", wires, matrix=matrix))
        if len(wires) == 2 and abs(wires[0] - wires[1]) > 1:
            closure = diagonal_cycle_closure(tuple(prefix), case.wires)
            return None if closure is None else closure + 1
    return None


def comparison_drivers(stop: int | None) -> tuple[str, ...]:
    """Keep ordinary solvers in contention even when rank bounds apply."""
    return DRIVERS if stop is None else (*DRIVERS, *("cycle_" + d for d in DRIVERS))


@torch.no_grad()
def evaluate(
    case: Case,
    gates: list[Gate],
    repeats: int,
    *,
    native_controlled: bool = False,
    check_capped: bool = False,
    cuq_cycle: bool = False,
) -> dict[str, Any]:
    if cuq_cycle and not check_capped:
        raise ValueError("Cycle comparison requires independent capped checks")
    stop = cycle_stop(case, gates) if cuq_cycle else None
    drivers = comparison_drivers(stop)
    anchor = "cycle_gesvd" if stop is not None else "gesvd"
    device = torch.device("cuda:0")
    circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex64)
    operands = []
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    for wires, gate in gates:
        matrix = gate.to(device).contiguous()
        if native_controlled and len(wires) == 2 and torch.equal(gate, cx):
            circuit.cx(*wires)
        else:
            circuit.any(*wires, matrix=matrix, name="prebuilt")
        operands.append((list(wires), matrix.reshape([2] * (2 * len(wires)))))

    diagnostics: dict[str, int] = {}

    def run(name: str, check: bool) -> tuple[float, Sites]:
        if name == "fq":
            if check:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                allocated = torch.cuda.memory_allocated(device)
            start = stamp()
            state = run_mps(circuit, max_bond=case.cap, device=device, cutoff=0.0)
            end = stamp()
            if check:
                diagnostics.update(
                    torch_peak_delta_bytes=torch.cuda.max_memory_allocated(device)
                    - allocated,
                    output_bytes=sum(
                        x.numel() * x.element_size() for x in state.tensors
                    ),
                    max_bond=state.max_bond,
                    triton_two_site_regions=state.triton_two_site_regions,
                    eager_two_site_regions=state.eager_two_site_regions,
                    spatial_one_buckets=state.spatial_one_site_bucket_count,
                    spatial_one_gates=state.spatial_one_site_bucketed_gate_count,
                    triton_one_site_regions=state.triton_one_site_regions,
                    spatial_buckets=state.spatial_two_site_bucket_count,
                    swaps=state.local_swap_count,
                    saved_swaps=state.saved_routing_swaps,
                    grouped_swaps=state.grouped_swap_count,
                    grouped_adjacent=state.grouped_adjacent_count,
                    controlled_expansions=state.controlled_expansion_count,
                    structural_splits=state.structural_rank_count,
                    cycle_splits=state.cycle_rank_count,
                )
            return end - start, [a[0] for a in state.tensors] if check else []
        if stop is not None and name.startswith("cycle_"):
            driver = name.removeprefix("cycle_")
            first, sites = run_cuquantum(
                replace(case, cap=4), operands[:stop], driver, True
            )
            second, out = run_cuquantum(
                case, operands[stop:], driver, check, initial=sites
            )
            return first + second, out
        return run_cuquantum(case, operands, name, check)

    ref = (
        dense(case.wires, gates).to(device)
        if case.wires <= 12
        else expanded(case.wires, gates, device)
    )
    capped = None
    capped_norm2 = None
    if check_capped:
        from benchmarks.mps_balanced_reference import checked_sites

        capped = checked_sites(case, gates)
        capped_norm2 = inner(capped, capped).real
        if not math.isfinite(capped_norm2) or capped_norm2 <= 0:
            raise ValueError("Invalid independent capped norm")
    checks: dict[str, dict[str, float]] = {}
    errors: dict[str, str] = {}
    outputs: dict[str, Sites] = {}
    for name in (anchor, "fq", *(d for d in drivers if d != anchor)):
        try:
            _, out = run(name, True)
            norm = inner(out, out).real
            if isinstance(ref, torch.Tensor):
                score = float(
                    (
                        torch.vdot(ref, flatten(out)).abs().square()
                        / (norm * torch.vdot(ref, ref).real)
                    ).item()
                )
            else:
                score = fidelity(out, ref)
            strict = fidelity(out, outputs.get(anchor, out))
            if not all(math.isfinite(x) for x in (norm, score, strict)):
                raise ValueError("Nonfinite validation metric")
            metrics = dict(norm2=norm, reference=score, strict=strict)
            if capped is not None:
                overlap = fidelity([x.cpu() for x in out], capped)
                if not math.isfinite(overlap):
                    raise ValueError("Nonfinite capped overlap")
                metrics["capped"] = overlap
            checks[name] = metrics
            outputs[name] = out
        except (RuntimeError, ValueError) as exc:
            errors[name] = str(exc)
    qualified = [
        name
        for name in checks
        if qualifies(checks, name, case, capped_norm2=capped_norm2, anchor=anchor)
    ]
    times: dict[str, list[float]] = {name: [] for name in qualified}
    for i in range(repeats + 1):
        for name in (
            qualified[i % len(qualified) :] + qualified[: i % len(qualified)]
            if qualified
            else []
        ):
            ms, _ = run(name, False)
            if i:
                times[name].append(ms)
    medians = {name: statistics.median(samples) for name, samples in times.items()}
    best = min(
        (k for k in drivers if k in medians), key=medians.__getitem__, default=None
    )
    return dict(
        case=asdict(case),
        gates=len(gates),
        metrics=checks,
        **(
            {"capped_norm2": capped_norm2, "gate_sha256": gate_digest(gates)}
            if check_capped
            else {}
        ),
        **({"cuq_cycle_stop": stop, "accuracy_anchor": anchor} if cuq_cycle else {}),
        fq_validation=diagnostics,
        errors=errors,
        qualified=qualified,
        samples_ms=times,
        median_ms=medians,
        fastest_cuq=best,
        speedup=medians[best] / medians["fq"] if best and "fq" in medians else None,
    )


def requires_unit_fidelity(case: Case) -> bool:
    """Require exact-state checks whenever the ideal circuit fits the cap."""
    # Each cut in the alternating brickwork sees at most ceil(depth / 2)
    # CX gates. Each has operator Schmidt rank two. A large enough cap
    # guarantees representability, even if a solver still loses accuracy.
    return (
        case.family == "ghz"
        or case.cap >= 2 ** (case.wires // 2)
        or (case.family == "brickwork" and case.cap >= 2 ** ((case.depth + 1) // 2))
    )


def qualifies(
    checks: dict[str, dict[str, float]],
    name: str,
    case: Case,
    *,
    capped_norm2: float | None = None,
    anchor: str = "gesvd",
) -> bool:
    if anchor not in ("gesvd", "cycle_gesvd") or (
        anchor == "cycle_gesvd" and capped_norm2 is None
    ):
        return False
    if anchor not in checks or name not in checks:
        return False
    base = checks[anchor]
    value = checks[name]
    if capped_norm2 is not None:
        if type(capped_norm2) not in (int, float) or not 0 < capped_norm2 < math.inf:
            return False
        for result in (base, value):
            overlap = result.get("capped")
            if (
                type(overlap) not in (int, float)
                or not abs(overlap - 1) <= FIDELITY_TOL
                or not abs(result["norm2"] - capped_norm2) <= NORM_TOL
            ):
                return False
    if requires_unit_fidelity(case):
        if any(
            abs(c["norm2"] - 1) > NORM_TOL or abs(c["reference"] - 1) > FIDELITY_TOL
            for c in (base, value)
        ):
            return False
    return (
        abs(value["strict"] - 1) <= FIDELITY_TOL
        and abs(value["reference"] - base["reference"]) <= FIDELITY_TOL
        and abs(value["norm2"] - base["norm2"]) <= NORM_TOL
    )


def summary(
    results: list[dict[str, Any]], suite: tuple[Case, ...] = SUITE
) -> dict[str, Any]:
    ratios = [r["speedup"] for r in results if r.get("speedup") is not None]
    complete = [r["case"] for r in results] == [asdict(case) for case in suite] and len(
        ratios
    ) == len(suite)
    mean = statistics.geometric_mean(ratios) if complete else None
    return dict(
        qualified_cases=len(ratios),
        complete=complete,
        geomean=mean,
        target_met=mean is not None and mean >= 1.5,
    )


def capped_evidence(data: dict[str, Any], row: dict[str, Any]) -> float | None:
    """Reject mixed evidence, including a dropped or partial reference."""
    active = data.get("check_capped", False)
    if type(active) is not bool or ("capped_norm2" in row) != active:
        raise ValueError("Inconsistent capped reference mode")
    if ("gate_sha256" in row) != active or (
        active
        and (
            not isinstance(row["gate_sha256"], str)
            or not re.fullmatch("[a-f0-9]{64}", row["gate_sha256"])
        )
    ):
        raise ValueError("Invalid capped gate digest")
    for metrics in row["metrics"].values():
        if ("capped" in metrics) != active:
            raise ValueError("Missing or unexpected capped overlap")
        if active and (
            type(metrics["capped"]) not in (int, float)
            or not 0 <= metrics["capped"] <= 1 + FIDELITY_TOL
        ):
            raise ValueError("Invalid capped overlap")
    if not active:
        return None
    norm = row["capped_norm2"]
    if type(norm) not in (float, int) or not 0 < norm < math.inf:
        raise ValueError("Invalid capped norm")
    return norm


def regression(report: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Compare like-for-like median forward latencies for all fixed cases."""
    for key in (
        "schema",
        "device",
        "torch_version",
        "cuquantum_version",
        "flags",
        "fidelity_tolerance",
        "norm_squared_tolerance",
    ):
        if report[key] != baseline[key]:
            raise ValueError(f"Baseline mismatch: {key}")
    if report.get("input_archive_sha256") != baseline.get("input_archive_sha256"):
        raise ValueError("Baseline mismatch: input archive")
    if report.get("check_capped", False) is not baseline.get("check_capped", False):
        raise ValueError("Baseline mismatch: capped reference")
    # Older snapshots have only the model name. Keep those comparisons
    # available while distinguishing them from same-device evidence.
    current = report.get("device_token")
    previous = baseline.get("device_token")
    for token in (current, previous):
        if token is not None and (
            not isinstance(token, str) or not re.fullmatch("[a-f0-9]{64}", token)
        ):
            raise ValueError("Invalid device token")
    identified = current is not None and previous is not None
    if identified and current != previous:
        raise ValueError("Baseline mismatch: physical device")
    name = report.get("suite", "core")
    if name not in TRIALS:
        raise ValueError("Unknown baseline suite")
    suite = TRIALS[name]
    if report.get("suite", "core") != baseline.get("suite", "core"):
        raise ValueError("Baseline suite mismatch")
    ratios = {}
    for data in (baseline, report):
        if not summary(data["results"], suite)["complete"]:
            raise ValueError("Regression comparison requires two complete suites")
    for case, old, new in zip(
        suite, baseline["results"], report["results"], strict=True
    ):
        if old.get("gate_sha256") != new.get("gate_sha256"):
            raise ValueError(f"Baseline mismatch: gate digest for {case.name}")
        for data, row in ((baseline, old), (report, new)):
            capped_norm = capped_evidence(data, row)
            anchor = "gesvd"
            if data["flags"].get("cuq_cycle") == "1":
                from benchmarks.mps_frozen_inputs import SHA256, trial_gates

                frozen = trial_gates(case)
                if (
                    capped_norm is None
                    or data.get("input_archive_sha256") != SHA256
                    or row["gate_sha256"] != gate_digest(frozen)
                ):
                    raise ValueError("Invalid capped cycle comparison input")
                stop = cycle_stop(case, frozen)
                anchor = "cycle_gesvd" if stop is not None else "gesvd"
                if (
                    row.get("accuracy_anchor") != anchor
                    or "cuq_cycle_stop" not in row
                    or type(row["cuq_cycle_stop"]) is not type(stop)
                    or row["cuq_cycle_stop"] != stop
                ):
                    raise ValueError("Invalid cycle comparison metadata")
            if not qualifies(
                row["metrics"], "fq", case, capped_norm2=capped_norm, anchor=anchor
            ):
                raise ValueError(f"Accuracy failed: {case.name}")
            samples = row["samples_ms"]["fq"]
            if len(samples) < 5 or not all(math.isfinite(t) and t > 0 for t in samples):
                raise ValueError(f"Invalid timing samples: {case.name}")
        ratios[case.name] = statistics.median(
            new["samples_ms"]["fq"]
        ) / statistics.median(old["samples_ms"]["fq"])
    failed = [name for name, ratio in ratios.items() if ratio > 1.05]
    return dict(
        latency_ratio=ratios,
        failed=failed,
        passed=not failed,
        same_device_verified=identified,
    )


@torch.no_grad()
def main() -> None:
    import cuquantum

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--defaults",
        action="store_true",
        help="Clear MPS overrides and exercise the default run_mps path.",
    )
    parser.add_argument(
        "--native-controlled",
        action="store_true",
        help="Encode verified CX matrices as native CX and enable bounded expansion. Use matching baseline flags.",
    )
    parser.add_argument(
        "--check-capped",
        action="store_true",
        help="Also require each ranked output and GESVD to match an independent high-precision CPU balanced trajectory.",
    )
    parser.add_argument(
        "--cuq-cycle",
        action="store_true",
        help="Compare original and rank-bounded cuQuantum MPS profiles on frozen inputs.",
    )
    parser.add_argument(
        "--cycle-rank",
        action="store_true",
        help="Bound the first diagonal cycle closure. Requires --check-capped.",
    )
    parser.add_argument(
        "--frozen-inputs",
        action="store_true",
        help="Use the checked-in complex64 gates with --check-capped instead of regenerating angles.",
    )
    parser.add_argument("--suite", choices=tuple(TRIALS), default="core")
    parser.add_argument(
        "--triton-controlled",
        action="store_true",
        help="Enable the experimental controlled endpoint kernel with --native-controlled.",
    )
    parser.add_argument(
        "--structural-rank",
        action="store_true",
        help="Bound balanced splits for adjacent native controls.",
    )
    parser.add_argument(
        "--spatial-one-site",
        action="store_true",
        help="Pack disjoint equal-shape sites in the tuned forward path.",
    )
    args = parser.parse_args()
    if args.cuq_cycle and (args.defaults or not args.frozen_inputs):
        parser.error("--cuq-cycle requires tuned execution and --frozen-inputs")
    if args.spatial_one_site and (
        args.defaults or not args.check_capped or not args.frozen_inputs
    ):
        parser.error(
            "--spatial-one-site requires tuned execution, --frozen-inputs and --check-capped"
        )
    if args.suite == "routing" and (not args.frozen_inputs or args.cuq_cycle):
        parser.error("Routing trials require --frozen-inputs and a fixed comparator")
    if args.suite == "sweep" and (not args.frozen_inputs or args.cuq_cycle):
        parser.error("Dense sweeps require --frozen-inputs and a fixed comparator")
    if args.suite == "precision" and not args.frozen_inputs:
        parser.error("Precision pairs require --frozen-inputs")
    if args.frozen_inputs and not args.check_capped:
        parser.error("--frozen-inputs requires --check-capped")
    if args.cycle_rank and (not args.check_capped or args.defaults):
        parser.error("--cycle-rank requires --check-capped and tuned execution")
    if args.structural_rank and not args.native_controlled:
        parser.error("--structural-rank requires --native-controlled")
    if args.triton_controlled and not args.native_controlled:
        parser.error("--triton-controlled requires --native-controlled")
    if args.defaults and args.native_controlled:
        parser.error("--defaults requires unmodified matrix gates and no tuning flags")
    suite = TRIALS[args.suite]
    if args.baseline and args.baseline.resolve() == args.output.resolve():
        parser.error("Use separate baseline and output files")
    baseline = (
        json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    )
    if args.repeats < 1:
        parser.error("Expected positive repetitions")
    for key in list(os.environ):
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[key]
    if not args.defaults:
        os.environ.update(
            FQ_MPS_AUTO="1",
            FQ_MPS_GROUP_SWAP_REPORTS="auto",
            FQ_MPS_GROUP_ADJACENT_REPORTS="auto",
            FQ_TRITON_MPS_TWO_SITE="1",
            FQ_MPS_BALANCED_SVD="auto",
            FQ_TRITON_MPS_QR="1",
            FQ_TRITON_MPS_GATE_QR="1",
            FQ_MPS_SVD_STATS="1",
        )
    if args.spatial_one_site:
        os.environ["FQ_MPS_SPATIAL_ONE_SITE"] = "1"
    if args.cycle_rank:
        os.environ["FQ_MPS_CYCLE_RANK"] = "1"
    elif not args.defaults:
        # Never enable a rank bound in a trial without an independent oracle.
        os.environ["FQ_MPS_CYCLE_RANK"] = "auto" if args.check_capped else "0"
    if args.structural_rank:
        os.environ["FQ_MPS_STRUCTURAL_RANK"] = "1"
    if args.native_controlled:
        os.environ["FQ_MPS_CONTROLLED_EXPANSION"] = "1"
    if args.triton_controlled:
        os.environ["FQ_TRITON_MPS_CONTROLLED"] = "1"
    results: list[dict[str, Any]] = []
    uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    report = dict(
        device_token=hashlib.sha256(str(uuid).encode()).hexdigest() if uuid else None,
        schema="mps-forward-parity-v1",
        suite=args.suite,
        check_capped=args.check_capped,
        device=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        cuquantum_version=cuquantum.__version__,
        benchmark_evidence_class="local",
        release_gate_allowed=False,
        scalability_claim_allowed=False,
        distribution_semantics="single_device_fast_path",
        flags={
            k: v
            for k, v in os.environ.items()
            if k
            in {
                "FQ_MPS_AUTO",
                "FQ_MPS_GROUP_SWAP_REPORTS",
                "FQ_MPS_GROUP_ADJACENT_REPORTS",
                "FQ_TRITON_MPS_TWO_SITE",
                "FQ_MPS_BALANCED_SVD",
                "FQ_TRITON_MPS_QR",
                "FQ_TRITON_MPS_GATE_QR",
                "FQ_MPS_SVD_STATS",
                "FQ_MPS_CONTROLLED_EXPANSION",
                "FQ_MPS_STRUCTURAL_RANK",
                "FQ_MPS_SPATIAL_ONE_SITE",
                "FQ_MPS_CYCLE_RANK",
                "FQ_TRITON_MPS_CONTROLLED",
            }
        },
        fidelity_tolerance=FIDELITY_TOL,
        norm_squared_tolerance=NORM_TOL,
        results=results,
    )
    if args.cuq_cycle:
        report["flags"]["cuq_cycle"] = "1"
    inputs = gates_for
    if args.frozen_inputs:
        from benchmarks.mps_frozen_inputs import archive_digest, trial_gates

        report["input_archive_sha256"] = archive_digest(args.suite)
        inputs = trial_gates
    for case in suite:
        try:
            result = evaluate(
                case,
                inputs(case),
                args.repeats,
                native_controlled=args.native_controlled,
                check_capped=args.check_capped,
                cuq_cycle=args.cuq_cycle,
            )
        except Exception as exc:
            result = dict(case=asdict(case), error=str(exc), speedup=None)
        results.append(result)
        print(case.name, result.get("speedup"), result.get("error"), flush=True)
        report["summary"] = summary(results, suite)
        if baseline is not None and len(results) == len(suite):
            try:
                report["regression"] = regression(report, baseline)
            except (ValueError, KeyError, TypeError) as exc:
                report["regression"] = dict(passed=False, error=str(exc))
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if not summary(results, suite)["target_met"] or (
        baseline is not None and not report["regression"]["passed"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
