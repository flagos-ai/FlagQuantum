"""Generate and decode odd-distance Bell preparation by two lattice surgeries."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flagquantum.qec._surgery.decoding.distance import _Check as _Check
from flagquantum.qec._surgery.decoding.distance import (
    _decoded_batches as _decoded_batches,
)
from flagquantum.qec._surgery.decoding.distance import _extractor as _extractor
from flagquantum.qec._surgery.decoding.distance import _geometry as _geometry

if TYPE_CHECKING:
    import stim


def _bell(d: int, basis: str, p: float) -> stim.Circuit:
    """Measure one Bell stabilizer, retaining its CSS detector sector."""
    import stim

    if type(d) is not int or d < 3 or d % 2 == 0:
        raise ValueError("distance must be an odd integer at least three")
    if basis not in ("X", "Z") or not 0 <= p < 0.5:
        raise ValueError("require X or Z and noise in [0, 0.5)")
    c = stim.Circuit()
    n = d * d
    bridge = range(3 * n, 3 * n + d)
    anc = bridge.stop
    previous: dict[int, list[int]] = {}
    logical: list[int] = []
    count = 0

    def reset(axis: str, wires: range) -> None:
        c.append("RX" if axis == "X" else "R", wires)
        c.append("Z_ERROR" if axis == "X" else "X_ERROR", wires, p)

    def refs(bits: list[int]) -> list[stim.GateTarget]:
        end = count
        return [stim.target_rec(i - end) for i in bits]

    extract = _extractor(anc, p)

    reset("X", range(2 * n))
    reset("Z", range(2 * n, 3 * n))
    patches, _ = _geometry(d, "")
    # Prepare |+,+,0>, merge control/auxiliary, split, then merge
    # auxiliary/target and split. Keep the spectator under extraction.
    for merge in ("", "Z", "", "X", ""):
        checks, seams = _geometry(d, merge)
        opposite = "X" if merge == "Z" else "Z"
        if merge:
            reset(opposite, bridge)
        for _ in range(d):
            for i, (axis, wires) in enumerate(checks + seams):
                c += extract(axis, wires)
                bit = count
                count += 1
                if axis != basis:
                    continue
                if i in previous:
                    c.append("DETECTOR", refs(previous[i] + [bit]))
                elif i < len(checks) and axis == ("X" if wires[0] < 2 * n else "Z"):
                    c.append("DETECTOR", refs([bit]))
                previous[i] = [bit]
            c.append("TICK")
        if merge == basis:
            for i in range(len(checks), len(checks) + len(seams)):
                logical.extend(previous.pop(i))
        if merge:
            start = count
            c.append("MX" if opposite == "X" else "M", bridge, p)
            count += d
            if opposite == basis:
                # The split returns each extended check times its bridge parity.
                for i, (axis, wires) in enumerate(checks):
                    if axis == basis:
                        previous[i].extend(
                            start + q - 3 * n for q in wires if q >= 3 * n
                        )
                logical.append(start)
    start = count
    for base, axis in ((0, basis), (n, "Z"), (2 * n, basis)):
        c.append("MX" if axis == "X" else "M", range(base, base + n), p)
    count += 3 * n
    for i, (axis, wires) in enumerate(patches):
        if axis == basis and (basis == "Z" or wires[0] // n != 1):
            c.append("DETECTOR", refs(previous[i] + [start + q for q in wires]))
    # ZZ needs the auxiliary Z outcome. XX uses only the two outputs.
    # Both include the matching seam and the conjugate split endpoint.
    if basis == "Z":
        for base in (n - d, n, 2 * n):
            logical.extend(start + base + j for j in range(d))
    else:
        for base in (0, 2 * n + d - 1):
            logical.extend(start + base + j * d for j in range(d))
    c.append("OBSERVABLE_INCLUDE", refs(logical), 0)
    return c


def _wilson(failures: int, shots: int) -> tuple[float, float]:
    z = 1.959963984540054
    center = failures + z * z / 2
    radius = z * (failures * (1 - failures / shots) + z * z / 4) ** 0.5
    return (center - radius) / (shots + z * z), (center + radius) / (shots + z * z)


def _decode(
    c: stim.Circuit, shots: int, seed: int, *, decompose: bool = False
) -> dict[str, object]:
    raw = failures = 0
    for predicted, actual in _decoded_batches(c, shots, seed, decompose=decompose):
        failures += int((predicted != actual).sum())
        raw += int(actual.sum())
    return dict(
        shots=shots,
        seed=seed,
        detectors=c.num_detectors,
        physical_qubits=c.num_qubits,
        raw_flips=raw,
        failures=failures,
        rate=failures / shots,
        wilson95=_wilson(failures, shots),
    )


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    import stim

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--noise", type=float, default=0.002)
    parser.add_argument("--shots", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if not 0 < args.noise < 0.5 or args.shots < 1:
        parser.error("require positive shots and noise in (0, 0.5)")
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
    for i, d in enumerate(args.distances):
        for j, basis in enumerate("XZ"):
            c = _bell(d, basis, args.noise)
            if args.export:
                c.to_file(args.export / f"bell-{basis}{basis}-d{d}.stim")
            result = _decode(c, args.shots, args.seed + 2 * i + j)
            print(
                json.dumps(
                    dict(
                        distance=d,
                        observable=basis * 2,
                        noise=args.noise,
                        stim=stim.__version__,
                        decoder="sparse_blossom",
                        shortest_graphlike_error=len(c.shortest_graphlike_error()),
                        **result,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
