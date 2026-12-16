"""Check dense algorithm states on a required device with no CPU fallback."""

import argparse
import json
from typing import Literal

import torch

import flagquantum as fq
from benchmarks.synthesis.algorithm_states import WIDTHS, build, reference


def check_dense(
    name: str,
    device: Literal["cpu", "flagos", "cuda"],
    precision: Literal["complex64", "complex128"],
) -> dict[str, object]:
    bound = build(name).to_device(device, precision=precision)
    result = fq.run(bound)
    readout = "passed"
    try:
        bound.probabilities(result, registers=tuple(bound.registers))
    except ValueError as exc:
        if not str(exc).startswith("statevector is not normalized"):
            raise
        readout = "rejected_normalization"
    state = result.statevector()
    if state.device.type != device or state.dtype != getattr(torch, precision):
        raise ValueError("unexpected device or precision")
    actual = state.detach().cpu().reshape(-1).to(torch.complex128)
    expected = torch.tensor(reference(name, False), dtype=torch.complex128)
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=1e-5 if precision == "complex64" else 1e-10
    )
    return {
        "algorithm": name,
        "named_readout": readout,
        "mass_error": float(actual.abs().square().sum() - 1),
        "device": str(state.device),
        "precision": precision,
        "max_amplitude_error": float((actual - expected).abs().max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "flagos", "cuda"))
    parser.add_argument(
        "--precision", required=True, choices=("complex64", "complex128")
    )
    args = parser.parse_args()
    rows = [check_dense(name, args.device, args.precision) for name in WIDTHS]
    print(json.dumps(rows, indent=2, allow_nan=False))
    if any(row["named_readout"] != "passed" for row in rows):
        raise SystemExit("named readout rejected an algorithm state")


if __name__ == "__main__":
    main()
