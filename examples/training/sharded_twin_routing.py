"""Train a sharded statevector, then select an offline CZ route on rank zero."""

from __future__ import annotations

import argparse
import json
import sys

import flagquantum as fq
from flagquantum.compiler import CouplingMap
from flagquantum.compute.remote.package import CloudBackendProfile
from flagquantum.runtime.distributed import (
    destroy_torch_distributed,
    init_torch_distributed,
)
from flagquantum.runtime.unified import Workflow


def training_workflow() -> Workflow:
    circuit = (
        fq.Circuit(3, device="cpu")
        .ry(0, fq.Parameter("theta"))
        .ry(1, fq.Parameter("phi"))
        .cx(0, 2)
        .cx(1, 2)
    )
    return Workflow(circuit, fq.Z(2))


def synthetic_twin() -> fq.twin.QPUDigitalTwin:
    chip = {
        "calibration_time": "2026-08-14 10:30:00",
        "basis_gates": ["h", "x", "rx", "ry", "rz", "cz"],
        "qubits_info": {
            f"Q{i}": {"T1": 40.0, "T2": 60.0, "fidelity": 1.0, "length": 6.4e-8}
            for i in range(3)
        },
        "couplers_info": {
            f"C{i}": {"qubits_index": [i, i + 1], "fidelity": f, "length": 2.24e-7}
            for i, f in enumerate((0.95, 0.99))
        },
    }
    return fq.twin.from_quafu_chip_info(chip, target="quafu:fixture", qubits=(0, 1, 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "flagos", "cuda"), default="cpu")
    args = parser.parse_args()
    job = training_workflow()
    context = init_torch_distributed(device=args.device, timeout_seconds=60)
    try:
        print(f"rank={context.rank} training on {context.device}", flush=True)
        fit = job.train_sharded(
            context, initial={"theta": 0.4, "phi": 0.2}, steps=4, lr=0.1
        )
        # Keep the newline in the same write when ranks share a pipe.
        sys.stdout.write(
            json.dumps(
                {
                    "rank": context.rank,
                    "device": fit.device,
                    "backend": fit.backend,
                    "steps": fit.report.completed_steps,
                    "losses": fit.report.losses,
                    "values": fit.values,
                    "energy": fit.energy,
                    "local_state_bytes": fit.report.local_state_bytes,
                    "communication_events": fit.report.communication_events,
                }
            )
            + "\n"
        )
        sys.stdout.flush()
    finally:
        destroy_torch_distributed()
    if context.rank != 0:
        return
    backend = CloudBackendProfile(
        provider="quafu", name="fixture", n_qubits=3, coupling_map=CouplingMap.line(3)
    )
    result = job.run(fit=fit, backend=backend, twin=synthetic_twin(), twin_routing=True)
    assert result.selected_route is not None
    print(
        json.dumps(
            {
                "winner": result.selected_route.strategy,
                "verified_energy": result.energy,
                "fidelity": result.fidelity,
                "world_size": result.package.metadata["sharded_training"]["world_size"],
                "parameters": result.package.metadata["optimized_parameters"],
                "scores": {r.strategy: r.total_variation for r in result.route_scores},
                "methods": list(result.verification),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
