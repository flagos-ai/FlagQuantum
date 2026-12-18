"""Compare automatic calibration against disabled probing in alternating pairs."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from examples.training._unified_args import arguments
from examples.training.placement_gate import Limits, audit
from examples.training.scheduled_runtime import OBJECTIVES


def measure(
    root: Path,
    history: Path,
    pairs: int,
    workflow: list[str],
    cost: float | None,
    objective: str = "latency",
) -> None:
    """Create an exclusive trace and never update the source history."""
    if objective not in OBJECTIVES:
        raise ValueError("unknown placement objective")
    if not 2 <= pairs <= 1_000_000:
        raise ValueError("expected 2 to 1000000 pairs")
    if cost is not None and not 0 < cost <= 86400:
        raise ValueError("invalid probe cost")
    args = arguments().parse_args(workflow)
    if (
        args.repeat != 1
        or args.output
        or args.device != "auto"
        or args.sparse_distance is None
    ):
        raise ValueError(
            "expected one sparse workflow without output or device overrides"
        )
    seeds = list(history.glob("*/receipt.json"))
    if not seeds or history.resolve() in root.resolve().parents:
        raise ValueError("supply a history with receipts outside the new trace")
    root.mkdir(parents=True, exist_ok=False)
    arms = ("auto", "off")
    for arm in arms:
        for seed in seeds:
            directory = root / arm / seed.parent.name
            directory.mkdir(parents=True)
            shutil.copyfile(seed, directory / seed.name)
    times = []
    for index in range(pairs):
        for arm in (arms if index % 2 == 0 else arms[::-1]):
            folder = root / arm
            before = set(folder.iterdir())
            horizon = pairs - index
            command = [
                sys.executable,
                "-m",
                "examples.training.scheduled_runtime",
                "--runs",
                str(folder),
                "--objective",
                objective if arm == "auto" else "latency",
                "--probe",
                arm,
                "--expected-runs",
                str(horizon),
            ]
            if cost is not None:
                command.extend(["--probe-cost-seconds", str(cost)])
            start = time.perf_counter()
            subprocess.run([*command, "--", *workflow], check=True)
            elapsed = time.perf_counter() - start
            (created,) = set(folder.iterdir()) - before
            row = json.loads((created / "receipt.json").read_text())
            times.append([arm, horizon, row["width"], elapsed])
            temp = root / "times.tmp"
            temp.write_text(json.dumps(times, allow_nan=False))
            temp.replace(root / "times.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objective", choices=tuple(OBJECTIVES), default="latency")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--probe-cost-seconds", type=float)
    parser.add_argument("workflow", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    if opts.workflow[:1] != ["--"]:
        parser.error("supply workflow arguments after --")
    try:
        measure(
            opts.output,
            opts.history,
            opts.pairs,
            opts.workflow[1:],
            opts.probe_cost_seconds,
            opts.objective,
        )
        result = audit(opts.output, "auto", "off", Limits())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
