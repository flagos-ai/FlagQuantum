"""Offline Z-memory on a calibrated linear chain with concurrent readout."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from flagquantum.qec.adapters.stim import memory_to_stim_text
from flagquantum.qec.circuits.memory import build_memory_circuit
from flagquantum.qec.codes import RepetitionCode
from flagquantum.qec.noise import PhenomenologicalNoise


@dataclass(frozen=True)
class DeviceMemory:
    physical_order: tuple[int, ...]
    reference: str
    experiment: str


def _number(x: float, limit: float = math.inf) -> float:
    if type(x) not in (int, float) or not math.isfinite(x) or not 0 < x < limit:
        raise ValueError("invalid calibration or noise parameter")
    return float(x)


def _idle(q: dict[str, Any], ns: float, qubit: int) -> list[str]:
    """Independent Pauli factors of the twirled thermal channel."""
    t1 = _number(q["t1_us"]) * 1000
    t2 = _number(q["t2_us"]) * 1000
    if t2 > 2 * t1:
        raise ValueError("T2 exceeds twice T1")
    xy = -math.expm1(-ns / (2 * t1)) / 2
    z = -math.expm1(-ns * (1 / t2 - 1 / (2 * t1))) / 2
    return [
        f"{axis}_ERROR({rate}) {qubit}"
        for axis, rate in (("X", xy), ("Y", xy), ("Z", z))
        if rate
    ]


def device_memory(
    snapshot: dict[str, Any],
    distance: int,
    *,
    burst: float = 0.0,
    independent: bool = False,
) -> DeviceMemory:
    """Schedule two disjoint CX layers and one readout window per round."""
    if type(distance) is not int or distance not in (3, 5):
        raise ValueError("supported repetition distances are 3 and 5")
    if type(burst) not in (float, int) or not 0 <= burst < 0.5:
        raise ValueError("burst must be a probability below 0.5")
    if type(independent) is not bool or (independent and not burst):
        raise ValueError("independent control requires a positive injection rate")
    width = 2 * distance - 1
    order = tuple(range(0, width, 2)) + tuple(range(1, width, 2))
    q = snapshot["qubits"]
    if [row["wire"] for row in q[:width]] != list(range(width)):
        raise ValueError("calibration requires consecutive physical wires")
    links = {tuple(link["pair"]): link["error"] for link in snapshot["cz"]}
    if len(links) != len(snapshot["cz"]) or any(
        (i, i + 1) not in links for i in range(width - 1)
    ):
        raise ValueError("missing or duplicate CZ link")
    checks = range(distance, width)
    window = max(_number(q[order[a]]["readout_ns"]) for a in checks)
    clean = memory_to_stim_text(
        build_memory_circuit(RepetitionCode(distance), rounds=3),
        noise=PhenomenologicalNoise(data_flip=0.0, measurement_flip=0.0),
    )
    annotations = [
        line
        for line in clean.splitlines()
        if line.startswith(("DETECTOR", "OBSERVABLE_INCLUDE"))
    ]
    if len(annotations) != 4 * (distance - 1) + 1:
        raise ValueError("unexpected detector layout")

    def measure(i: int) -> str:
        p = _number(q[order[i]]["readout_error"], 0.5)
        return f"M({p}) {i}"

    body = []
    for offset in (0, 1):
        for i, a in enumerate(checks):
            data = i + offset
            pair = tuple(sorted((order[data], order[a])))
            cz = _number(links[pair], 0.5) * 5 / 4
            sx = _number(q[order[a]]["sx_error"], 0.5) * 3 / 2
            h = [f"H {a}", f"DEPOLARIZE1({sx}) {a}"]
            body.extend([*h, f"CZ {data} {a}", f"DEPOLARIZE2({cz}) {data} {a}", *h])
    body.extend(measure(a) for a in checks)
    body.extend(f"R {a}" for a in checks)
    for i in range(distance):
        body.extend(_idle(q[order[i]], window, i))
    tail = [*(measure(i) for i in range(distance)), *annotations]
    reference = "\n".join(body * 3 + tail)
    injection = [f"CORRELATED_ERROR({burst}) X0 X2"] if burst else []
    if independent:
        injection = [f"X_ERROR({burst}) 0 2"]
    return DeviceMemory(order, reference, "\n".join((body + injection) * 3 + tail))
