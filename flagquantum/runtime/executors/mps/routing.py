"""Pre-launch sizing for repeated MPS forward workloads."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence


def select_forward_world(
    qualified: Mapping[int, Sequence[float]], *, available: int
) -> int:
    """Choose from already validated measurements for one workload and placement.

    The caller checks identity, precision, memory eligibility and ownership.
    Use inclusive quartiles of slowest-rank times. Require even the larger
    group's upper quartile to improve on the incumbent's lower quartile by
    at least five percent. Never resize a running process group.
    """
    if type(available) is not int or available < 1:
        raise ValueError("Expected a positive available rank count")
    if any(type(w) is not int or w < 1 for w in qualified):
        raise ValueError("Invalid MPS world size")
    selected = None
    lower = math.inf
    for world in sorted(qualified):
        if world > available:
            continue
        samples = qualified[world]
        if len(samples) < 5 or any(
            type(x) not in (int, float) or not 0 < x < math.inf for x in samples
        ):
            raise ValueError("Expected at least five positive finite forward times")
        q1, _, q3 = statistics.quantiles(samples, n=4, method="inclusive")
        if selected is None or q3 <= 0.95 * lower:
            selected = world
            lower = q1
    if selected is None:
        raise ValueError("No qualified MPS route fits the allocation")
    return selected


OVERLAP_ORDER = ("off", "layer", "wire", "wire", "layer", "off")


def select_forward_overlap(
    blocks: Sequence[Sequence[float]], *, equivalent: Sequence[bool]
) -> str:
    """Choose a repeated forward mode using opposite-order calibration only.

    Times must be maxima across ranks for each iteration. Prefer the simpler
    method unless the challenger saves 5% in both orders and its nearest-rank
    P90 increases by at most 5%. A failed reference cannot support selection.
    """
    if (
        len(blocks) != len(OVERLAP_ORDER)
        or len(equivalent) != len(blocks)
        or any(type(x) is not bool for x in equivalent)
        or any(
            len(b) < 5
            or len(b) != len(blocks[0])
            or any(type(v) not in (int, float) or not 0 < v < math.inf for v in b)
            for b in blocks
        )
    ):
        raise ValueError("Invalid forward overlap calibration")
    if not (equivalent[0] and equivalent[-1]):
        raise ValueError("Inconsistent no-overlap reference")
    median = [statistics.median(b) for b in blocks]
    tail = [sorted(b)[math.ceil(0.9 * len(b)) - 1] for b in blocks]
    best = 0
    for candidate in (1, 2):
        if all(
            equivalent[j]
            and median[j] <= 0.95 * median[i]
            and tail[j] <= 1.05 * tail[i]
            for i, j in ((best, candidate), (-1 - best, -1 - candidate))
        ):
            best = candidate
    return OVERLAP_ORDER[best]
