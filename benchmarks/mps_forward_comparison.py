"""Run both single-device engines on the distributed forward suite's primary case."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from benchmarks import mps_cuquantum_forward as local
from benchmarks import mps_forward_scaling_core as core

MANIFEST = Path(__file__).with_name("manifests") / "mps_forward_strong_scaling_v1.json"


def normalize_sites(
    raw: Sequence[Any], case: core.CircuitCase
) -> tuple[torch.Tensor, ...]:
    """Restore open boundary dimensions without forming a dense state."""
    if len(raw) != case.wires:
        raise ValueError("unexpected MPS site count")
    sites = []
    bond = 1
    for i, value in enumerate(raw):
        tensor = local._as_cpu_tensor(value)
        if i == 0 and tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        if i == case.wires - 1 and tensor.ndim == 2:
            tensor = tensor.unsqueeze(-1)
        if tensor.ndim != 3 or tensor.shape[:2] != (bond, 2):
            raise ValueError(f"invalid MPS dimensions at site {i}")
        bond = tensor.shape[2]
        if not 1 <= bond <= case.cap:
            raise ValueError(f"invalid bond at site {i}")
        sites.append(tensor)
    if bond != 1:
        raise ValueError("right boundary is not closed")
    return tuple(sites)


def qualified_median(
    samples: list[float], iterations: int, checks: list[dict[str, Any]]
) -> float | None:
    if (
        len(samples) != iterations
        or len(checks) != 2
        or not all(c["passed"] for c in checks)
        or not all(math.isfinite(x) and x > 0 for x in samples)
    ):
        return None
    return statistics.median(samples)


@torch.no_grad()
def measure(revision: str, device: torch.device) -> dict[str, Any]:
    import cuquantum

    manifest, digest = core.load_manifest(MANIFEST)
    case = core.primary_case(manifest)
    gates = core.gates_for(case)
    reference = core.compute_reference_state(case, gates, cutoff=manifest["cutoff"])
    config = local.Case(case.family, case.wires, case.depth, case.cap, case.seed)
    circuit, operands = local.prepare_execution(
        config, [local.Gate(targets, matrix) for targets, matrix in gates], device
    )
    warmup = int(manifest["timing"]["warmup"])
    iterations = int(manifest["timing"]["iterations"])
    engines = ["flagquantum", *local.DRIVERS]
    results: dict[str, dict[str, Any]] = {
        key: {"samples_ms": [], "checks": []} for key in engines
    }
    for step in range(-warmup, iterations):
        for key in local._rotated(engines, step + warmup):
            row = results[key]
            if "error" in row:
                continue
            try:
                if key == "flagquantum":
                    elapsed, state = local.timed_flagquantum(circuit, case.cap, device)
                else:
                    elapsed, state = local.timed_cuquantum(
                        config, operands, key, device
                    )
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("invalid forward timing")
                if step >= 0:
                    row["samples_ms"].append(elapsed)
                if step in (-1, iterations - 1):
                    raw = (
                        [t[0] for t in state.tensors]
                        if key == "flagquantum"
                        else list(state)
                    )
                    sites = normalize_sites(raw, case)
                    check = core.compare_candidate_to_reference(
                        candidate_tensors=sites,
                        reference=reference,
                        fidelity_tolerance=manifest["tolerances"][
                            "large_workload_fidelity_error"
                        ],
                        norm_squared_tolerance=manifest["tolerances"][
                            "large_workload_norm_squared_error"
                        ],
                    )
                    row["checks"].append(check)
                    del raw, sites
                del state
            except (RuntimeError, ValueError, TypeError, ImportError) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
    medians = {}
    for key, row in results.items():
        value = qualified_median(row["samples_ms"], iterations, row["checks"])
        row["qualified_median_ms"] = value
        if key != "flagquantum" and value is not None:
            medians[key] = value
    best = min(medians, key=lambda k: medians[k]) if medians else None
    fq_ms = results["flagquantum"]["qualified_median_ms"]
    return dict(
        schema_version="flagquantum.mps_forward_comparison.v1",
        source_revision=revision,
        environment=local._environment_record(),
        device_token=local._device_record(device)[1],
        device_uuid=str(torch.cuda.get_device_properties(device).uuid),
        cuquantum_version=str(cuquantum.__version__),
        manifest_sha256=digest,
        name=case.name,
        gate_count=len(gates),
        gate_digest_sha256=core.gate_digest(gates),
        dtype=manifest["dtype"],
        cutoff=manifest["cutoff"],
        cap=case.cap,
        reference=core.reference_metadata(reference),
        timing=manifest["timing"] | {"order": "cyclic_rotation"},
        timing_scope="full one-device forward including engine setup, excluding reference and input preparation",
        world_size=1,
        node_count=1,
        local_world_size=1,
        communication_bytes=0,
        distribution_semantics="single_device",
        scalability_claim_allowed=False,
        engines=results,
        best_qualified_driver=best,
        cuquantum_over_flagquantum=medians[best] / fq_ms if best and fq_ms else None,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    revision = local.validate_source_revision(args.source_revision)
    flags = local.configure_environment("default", "auto", [])
    result = measure(revision, torch.device("cuda:0"))
    result["flags"] = flags
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return 0 if result["cuquantum_over_flagquantum"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
