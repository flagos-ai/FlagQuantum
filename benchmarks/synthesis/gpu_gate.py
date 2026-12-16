"""Development-only single-GPU checks for the sparse Synth path."""

import argparse
import json
import math
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from benchmarks.synthesis.algorithm_states import WIDTHS, check
from benchmarks.synthesis.dense_algorithms import check_dense
from benchmarks.synthesis.sparse_batch import check_kernel, measure

MAX_RATIO = 1.10
_CASES = {40: 448, 50: 3073}


def evaluate(cases: list[dict[str, object]]) -> dict[int, float]:
    """Recompute paired medians from six raw observations per path."""
    if len(cases) != len(_CASES):
        raise ValueError("expected both sparse widths")
    ratios: dict[int, float] = {}
    for case in cases:
        width = case.get("width")
        if type(width) is not int or width not in _CASES or width in ratios:
            raise ValueError("unexpected or repeated width")
        if case.get("path") != "sparse" or case.get("keys") != _CASES[width]:
            raise ValueError("unexpected execution path or marginal size")
        samples = case.get("samples_ms")
        if not isinstance(samples, Mapping) or set(samples) != {"0", "1"}:
            raise ValueError("both mask implementations are required")
        times = []
        for mode in ("0", "1"):
            values = samples[mode]
            if (
                not isinstance(values, list)
                or len(values) != 6
                or any(
                    type(t) not in (int, float) or not math.isfinite(t) or t <= 0
                    for t in values
                )
            ):
                raise ValueError("expected six finite positive timings")
            times.append(median(values))
        ratios[width] = times[1] / times[0]
    return ratios


def regressions(ratios: Mapping[int, float]) -> list[int]:
    return [width for width, ratio in ratios.items() if ratio > MAX_RATIO]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or find_spec("triton") is None:
        raise SystemExit("exactly one visible CUDA device and Triton required")
    from flagquantum.simulation.kernels.triton.statevector import sparse_labels

    check_kernel()
    algorithms = [check(name, "cuda", False) for name in WIDTHS]
    dense = [check_dense(name, "cuda", "complex64") for name in WIDTHS]
    if any(row["named_readout"] != "passed" for row in dense):
        raise RuntimeError("CUDA single-precision named readout failed")
    cases = []
    for x, y in ((5, 5), (6, 7)):
        with patch.object(
            sparse_labels, "apply_masks", wraps=sparse_labels.apply_masks
        ) as launcher:
            case = measure(x, y)
        if launcher.call_count < 7:
            raise RuntimeError("missing sparse kernel dispatch in paired probe")
        case["launch_count"] = launcher.call_count
        cases.append(case)
    ratios = evaluate(cases)
    failures = regressions(ratios)
    report = {
        "scope": "single_gpu_development",
        "hardware_certification": False,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "algorithms": algorithms,
        "dense_algorithms": dense,
        "cases": cases,
        "max_ratio": MAX_RATIO,
        "ratios": ratios,
        "failed_widths": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, allow_nan=False))
    if failures:
        raise SystemExit(f"sparse performance regression at widths {failures}")


if __name__ == "__main__":
    main()
