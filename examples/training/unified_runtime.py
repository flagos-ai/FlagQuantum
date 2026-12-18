"""Train, route and verify a VQE package alongside a calibrated memory study."""

from __future__ import annotations

import json

import flagquantum as fq
from examples.training._unified_args import arguments
from examples.training.sharded_twin_routing import training_workflow
from flagquantum.compiler import CouplingMap
from flagquantum.compute.remote.package import CloudBackendProfile
from flagquantum.experimental.workflows import (
    CircuitPauli,
    MemoryPlan,
    SparsePlan,
    UnifiedRuntime,
)


def calibration_views(
    width: int,
) -> tuple[fq.twin.QPUDigitalTwin, fq.twin.QPUDigitalTwin]:
    chip = {
        "calibration_time": "2026-08-14 10:30:00",
        "basis_gates": ["h", "x", "rx", "ry", "rz", "cz"],
        "qubits_info": {
            f"Q{i}": {"T1": 32.0 + i, "T2": 46.0, "fidelity": 1.0, "length": 6.4e-8}
            for i in range(width)
        },
        "couplers_info": {
            f"C{i}": {"qubits_index": [i, i + 1], "fidelity": f, "length": 2.24e-7}
            for i, f in enumerate((0.95, 0.99))
        },
    }
    readout = []
    for i in range(width):
        p = 0.012 + 0.001 * i
        readout.append(((1 - p, p), (p + 0.004, 1 - p - 0.004)))

    def view(n: int) -> fq.twin.QPUDigitalTwin:
        return fq.twin.from_quafu_chip_info(
            chip,
            target="quafu:fixture",
            qubits=tuple(range(n)),
            readout_confusion_matrices=readout[:n],
        )

    return view(3), view(width)


def main() -> None:
    from contextlib import nullcontext

    parser = arguments()
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    options = {
        key.removeprefix("sparse_"): value
        for key, value in vars(args).items()
        if key.startswith("sparse_") and value is not None
    }
    if options and "distance" not in options:
        parser.error("--sparse-distance is required for sparse options")
    sparse = SparsePlan(**options) if options else None
    plan = MemoryPlan(
        distance=args.distance,
        rounds=args.rounds,
        bond=args.bond,
        shots=args.shots,
        pilot_shots=args.pilot_shots,
        max_discarded_mass=args.max_discarded_mass,
    )
    plan.validate(1)
    route, memory = calibration_views(2 * plan.distance**2 - 1)
    backend = CloudBackendProfile(
        provider="quafu", name="fixture", n_qubits=3, coupling_map=CouplingMap.line(3)
    )
    runtime = UnifiedRuntime(args.device)
    with runtime.session() if args.repeat > 1 else nullcontext(runtime) as runner:
        for index in range(args.repeat):
            output = args.output
            if output and args.repeat > 1:
                output = output / str(index)
            result = runner.run(
                training_workflow(),
                initial={"theta": 0.4, "phi": 0.2},
                steps=4,
                backend=backend,
                twin=route,
                memory_twin=memory,
                memory=plan,
                sparse=sparse,
                logical=args.logical,
                circuit_pauli=CircuitPauli() if args.circuit_pauli else None,
            )
            if result is not None:
                text = json.dumps(result.report, indent=2, allow_nan=False)
                if output:
                    output.mkdir(parents=True, exist_ok=True)
                    (output / "report.json").write_text(text + "\n")
                    (output / "verified.qasm").write_text(
                        result.deployment.package.qasm
                    )
                    if sparse is not None:
                        for basis, row in result.report["sparse_memory"][
                            "bases"
                        ].items():
                            (output / f"sparse_{basis}.stim").write_text(row["circuit"])
                    if args.circuit_pauli:
                        for basis, row in result.report["circuit_pauli"][
                            "bases"
                        ].items():
                            (output / f"memory_{basis}.stim").write_text(row["circuit"])
                print(text)


if __name__ == "__main__":
    main()
