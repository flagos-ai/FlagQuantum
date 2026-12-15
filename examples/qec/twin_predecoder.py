"""Train and compare a neural predecoder on a synthetic or saved Twin."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from flagquantum.qec import RepetitionCode, RotatedSurfaceCode
from flagquantum.runtime.distributed import (
    destroy_torch_distributed,
    init_torch_distributed,
)
from flagquantum.runtime.qec_workflow import train_twin_predecoder
from flagquantum.twin import QPUDigitalTwin, from_quafu_chip_info, load_twin


def synthetic_twin(width: int) -> QPUDigitalTwin:
    """Provide synthetic T1 and readout variation in local wire order."""
    chip = {
        "calibration_time": "2026-08-14 10:30:00",
        "basis_gates": ["h", "rx", "ry", "rz", "cz"],
        "qubits_info": {
            f"Q{i}": {"T1": 32.0 + i, "T2": 46.0, "fidelity": 1.0, "length": 6.4e-8}
            for i in range(width)
        },
        "couplers_info": {},
    }
    readout = []
    for i in range(width):
        rate = 0.012 + 0.001 * i
        readout.append(((1 - rate, rate), (rate + 0.004, 1 - rate - 0.004)))
    return from_quafu_chip_info(
        chip,
        target="quafu:synthetic",
        qubits=tuple(range(width)),
        readout_confusion_matrices=readout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--code", choices=("repetition", "surface"), default="repetition"
    )
    parser.add_argument("--twin", type=Path)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--validation-shots", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--round-seconds", type=float, default=2e-6)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    code = RepetitionCode(3) if args.code == "repetition" else RotatedSurfaceCode(3)
    twin = (
        load_twin(args.twin)
        if args.twin
        else synthetic_twin(code.num_data_qubits + code.num_ancilla_qubits)
    )
    context = (
        init_torch_distributed(device="cpu", timeout_seconds=90)
        if args.distributed
        else None
    )
    try:
        result = train_twin_predecoder(
            twin,
            code,
            round_seconds=args.round_seconds,
            steps=args.steps,
            shots=args.shots,
            validation_shots=args.validation_shots,
            threshold=args.threshold,
            seed=args.seed,
            context=context,
        )
    finally:
        if context is not None and context.initialized_by_flagquantum:
            destroy_torch_distributed()
    if context is None or context.rank == 0:
        if args.save:
            torch.save(
                {
                    "model": result.model.state_dict(),
                    "dem": result.model.dem_text,
                    "report": result.report,
                },
                args.save,
            )
        print(json.dumps(result.report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
