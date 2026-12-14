"""Train, route and verify a VQE package alongside a calibrated memory study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import flagquantum as fq
from examples.training.sharded_twin_routing import training_workflow
from flagquantum.compiler import CouplingMap
from flagquantum.compute.remote.package import CloudBackendProfile
from flagquantum.runtime.unified import (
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--bond", type=int, default=32)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--pilot-shots", type=int, default=1024)
    parser.add_argument("--max-discarded-mass", type=float, default=0.0)
    parser.add_argument(
        "--logical",
        action="store_true",
        help="Replay the trained parity circuit on three CSS patches",
    )
    parser.add_argument(
        "--circuit-pauli",
        action="store_true",
        help="Compare Pauli memory decoders in both bases",
    )
    parser.add_argument(
        "--sparse-distance",
        type=int,
        choices=(3, 5, 7, 9, 11),
        help="Enable a separate sharded circuit-level memory study",
    )
    parser.add_argument("--sparse-rounds", type=int)
    parser.add_argument("--sparse-shots", type=int)
    parser.add_argument(
        "--sparse-autotune",
        action="store_true",
        default=None,
        help="Probe safe BP sizes before decoding",
    )
    parser.add_argument(
        "--sparse-tuning-cache",
        help="Directory for reusing autotune measurements across runs",
    )
    parser.add_argument(
        "--sparse-adaptive",
        action="store_true",
        default=None,
        help="Monitor live workspace and refresh stale autotune measurements",
    )
    parser.add_argument(
        "--sparse-balance",
        action="store_true",
        default=None,
        help="Reassign remaining sparse blocks using measured rank speeds",
    )
    parser.add_argument(
        "--sparse-balance-interval",
        type=lambda value: value if value == "auto" else int(value),
        metavar="N|auto",
        help="Repeat balancing every 8 to 64 blocks per rank or choose auto (requires --sparse-balance)",
    )
    parser.add_argument("--sparse-workspace-mib", type=int)
    parser.add_argument(
        "--sparse-batch-size",
        type=int,
        help="BP limit 1 to 256, automatic per rank when omitted",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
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
    result = UnifiedRuntime(args.device).run(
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
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "report.json").write_text(text + "\n")
            (args.output / "verified.qasm").write_text(result.deployment.package.qasm)
            if sparse is not None:
                for basis, row in result.report["sparse_memory"]["bases"].items():
                    (args.output / f"sparse_{basis}.stim").write_text(row["circuit"])
            if args.circuit_pauli:
                for basis, row in result.report["circuit_pauli"]["bases"].items():
                    (args.output / f"memory_{basis}.stim").write_text(row["circuit"])
        print(text)


if __name__ == "__main__":
    main()
