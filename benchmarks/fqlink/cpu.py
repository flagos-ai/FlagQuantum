"""Sample Linux CPU load and interrupt counters outside the RPC loop."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def interrupts(table: str, *, devices: bool) -> dict[int, int]:
    lines = iter(table.splitlines())
    labels = next(lines, "").split()
    if any(not label.startswith("CPU") for label in labels):
        raise ValueError("invalid interrupt header")
    cpus = [int(label.removeprefix("CPU")) for label in labels]
    if not cpus or len(set(cpus)) != len(cpus):
        raise ValueError("invalid interrupt header")
    totals = dict.fromkeys(cpus, 0)
    for line in lines:
        name, _, values = line.partition(":")
        if devices and not name.strip().isdigit():
            continue
        for cpu, value in zip(cpus, values.split()[: len(cpus)], strict=True):
            totals[cpu] += int(value)
    return totals


def snapshot() -> dict[int, tuple[int, int, int, int]]:
    hard = interrupts(Path("/proc/interrupts").read_text(), devices=True)
    soft = interrupts(Path("/proc/softirqs").read_text(), devices=False)
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if not line.startswith("cpu") or not line[3:4].isdigit():
            continue
        label, *fields = line.split()
        cpu = int(label[3:])
        ticks = list(map(int, fields[:8]))
        result[cpu] = (sum(ticks), ticks[3], hard[cpu], soft[cpu])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=3)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("positive sample interval required")
    if not hasattr(os, "sched_getaffinity"):
        parser.error("Linux CPU affinity support required")
    allowed = sorted(os.sched_getaffinity(0))
    start = time.monotonic_ns()
    before = snapshot()
    time.sleep(args.seconds)
    after = snapshot()
    elapsed = time.monotonic_ns() - start
    rows = []
    busy = {}
    for cpu, values in after.items():
        total, idle, irq, softirq = [
            a - b for a, b in zip(values, before[cpu], strict=True)
        ]
        if total <= 0 or min(idle, irq, softirq) < 0 or idle > total:
            raise ValueError("inconsistent CPU counters")
        busy[cpu] = 1 - idle / total
        if cpu in allowed:
            rows.append(dict(cpu=cpu, busy=busy[cpu], irq=irq, softirq=softirq))
    for row in rows:
        cpu_id = int(row["cpu"])
        siblings = Path(
            f"/sys/devices/system/cpu/cpu{cpu_id}/topology/thread_siblings"
        ).read_text()
        mask = int(siblings.replace(",", ""), 16)
        row["core_busy"] = max(load for i, load in busy.items() if mask & (1 << i))
    print(json.dumps(dict(elapsed_ns=elapsed, cpus=rows)))


if __name__ == "__main__":
    main()
