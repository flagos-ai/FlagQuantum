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
