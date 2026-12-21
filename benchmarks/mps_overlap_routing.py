"""Select a sharded overlap mode and measure a separate paired replay."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.runtime.executors.mps.metadata_transport import all_gather_json
from flagquantum.runtime.executors.mps.routing import (
    OVERLAP_ORDER,
    select_forward_overlap,
)
from flagquantum.runtime.executors.mps.schedule import _reuse_forward_schedule
from flagquantum.runtime.executors.mps.transport import reset_mps_p2p_stats

Row = dict[str, Any]


def _times(block: Row, world: int, repeats: int) -> list[float]:
    ranks = block["ranks"]
    if (
        not isinstance(ranks, list)
        or len(ranks) != world
        or any(
            type(r["rank"]) is not int
            or r["rank"] != i
            or not isinstance(r["ms"], list)
            or type(r["equivalent"]) is not bool
            or len(r["ms"]) != repeats
            or any(type(x) not in (int, float) or not 0 < x < math.inf for x in r["ms"])
            for i, r in enumerate(ranks)
        )
    ):
        raise ValueError("Invalid overlap rank samples")
    return [max(values) for values in zip(*(r["ms"] for r in ranks), strict=True)]


def _choose(blocks: list[Row], world: int, repeats: int) -> str:
    if tuple(b["mode"] for b in blocks) != OVERLAP_ORDER:
        raise ValueError("Invalid overlap calibration order")
    return select_forward_overlap(
        [_times(b, world, repeats) for b in blocks],
        equivalent=[all(r["equivalent"] for r in b["ranks"]) for b in blocks],
    )


def verify_overlap(data: Row, world: int, repeats: int, *, skip: bool) -> str:
    """Recompute the decision without using any replay timings."""
    if repeats < 5 or world < 1 or not isinstance(data, dict):
        raise ValueError("Invalid overlap experiment")
    if skip:
        if data.get("skipped") is not True or data != {
            "selected": "off",
            "skipped": True,
        }:
            raise ValueError("Expected no gate exchange")
        return "off"
    selected = _choose(data["calibration"], world, repeats)
    cost = data["calibration_ms"]
    if (
        "skipped" in data
        or type(cost) not in (int, float)
        or not max(
            sum(sum(b["ranks"][r]["ms"]) for b in data["calibration"])
            for r in range(world)
        )
        <= cost
        < math.inf
    ):
        raise ValueError("Invalid calibration cost")
    if data["selected"] != selected:
        raise ValueError("Incorrect overlap selection")
    replay = data["replay"]
    if [b["mode"] for b in replay] != ["off", selected, selected, "off"]:
        raise ValueError("Invalid held-out overlap order")
    times = [statistics.median(_times(b, world, repeats)) for b in replay]
    if not all(r["equivalent"] for b in replay for r in b["ranks"]):
        raise ValueError("Overlap replay changed rank output")
    expected = statistics.geometric_mean([times[1] / times[0], times[2] / times[3]])
    if type(data["latency_ratio"]) not in (int, float) or not math.isclose(
        data["latency_ratio"], expected, rel_tol=1e-12
    ):
        raise ValueError("Invalid overlap replay ratio")
    return selected


def calibrate_overlap(
    run: Callable[[str], Any],
    device: torch.device,
    repeats: int,
    *,
    reuse: bool,
    skip: bool,
) -> Row:
    """Keep the reference on each owner and never gather state for tuning."""
    if skip:
        return {"selected": "off", "skipped": True}
    world = dist.get_world_size()
    reference = None

    def block(mode: str) -> Row:
        nonlocal reference
        samples = []
        equivalent = True
        with _reuse_forward_schedule() if reuse else nullcontext():
            for i in range(repeats + 1):
                reset_mps_p2p_stats()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dist.barrier()
                start = time.perf_counter()
                result = run(mode)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = 1000 * (time.perf_counter() - start)
                if i:
                    samples.append(elapsed)
                sites = result.shard_state.local_tensors
                if reference is None:
                    reference = (
                        {q: x.clone() for q, x in sites.items()},
                        result.truncation_records,
                    )
                tensors, records = reference
                equivalent = (
                    equivalent
                    and records == result.truncation_records
                    and tensors.keys() == sites.keys()
                    and all(torch.equal(tensors[q], x) for q, x in sites.items())
                )
                del result, sites
        ranks = all_gather_json(
            dict(rank=dist.get_rank(), ms=samples, equivalent=equivalent)
        )
        return dict(mode=mode, ranks=list(ranks))

    start = time.perf_counter()
    calibration = [block(mode) for mode in OVERLAP_ORDER]
    selected = _choose(calibration, world, repeats)
    cost = max(all_gather_json(1000 * (time.perf_counter() - start)))
    replay = [block(mode) for mode in ("off", selected, selected, "off")]
    times = [statistics.median(_times(b, world, repeats)) for b in replay]
    data = dict(
        selected=selected,
        calibration=calibration,
        calibration_ms=cost,
        replay=replay,
        latency_ratio=statistics.geometric_mean(
            [times[1] / times[0], times[2] / times[3]]
        ),
    )
    verify_overlap(data, world, repeats, skip=False)
    return data
