"""Generate and decode odd-distance Bell preparation by two lattice surgeries."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import cache
from typing import TYPE_CHECKING

from flagquantum.qec import RotatedSurfaceCode

if TYPE_CHECKING:
    import stim
    import torch

_Check = tuple[str, tuple[int, ...]]


def _geometry(d: int, merge: str) -> tuple[list[_Check], list[_Check]]:
    """Keep patch check indices fixed while extending the two facing boundaries."""
    n = d * d
    code = RotatedSurfaceCode(distance=d)
    patches: list[_Check] = []
    seams: list[_Check] = []
    dual = merge == "X"
    first = n if dual else 0

    def wire(base: int, i: int) -> int:
        return base + (d * (i % d) + d - 1 - i // d if dual else i)

    extensions = {}
    if merge:
        for side in (0, 1):
            base = first + side * n
            edge = 0 if side else n - d
            for i in range(side, d, 2):
                pair = [i, i + 1] if i + 1 < d else [i]
                seam = tuple(q for j in pair for q in (wire(base, edge + j), 3 * n + j))
                seams.append((merge, seam))
            if side:
                seams.append((merge, (wire(base, edge), 3 * n)))
            for i in range(1 - side, d - 1, 2):
                data = (wire(base, edge + i), wire(base, edge + i + 1))
                extensions[frozenset(data)] = (*data, 3 * n + i, 3 * n + i + 1)
    for base in (0, n, 2 * n):
        for check in code.stabilizers:
            axis = "X" if check.x_qubits else "Z"
            data = tuple(base + i for i in check.x_qubits or check.z_qubits)
            if axis == "Z":
                data = tuple(sorted(data, key=lambda q: (q % d, q // d)))
            patches.append((axis, extensions.get(frozenset(data), data)))
    return patches, seams


def _extractor(anc: int, p: float) -> Callable[[str, tuple[int, ...]], stim.Circuit]:
    import stim

    @cache
    def extract(axis: str, wires: tuple[int, ...]) -> stim.Circuit:
        # Order the first two interactions across the logical string to
        # prevent a single ancilla fault from advancing along that string.
        fragment = stim.Circuit()
        fragment.append("RX" if axis == "X" else "R", [anc])
        fragment.append("Z_ERROR" if axis == "X" else "X_ERROR", [anc], p)
        for q in wires:
            pair = (anc, q) if axis == "X" else (q, anc)
            fragment.append("CX", pair)
            fragment.append("DEPOLARIZE2", pair, p)
        fragment.append("MX" if axis == "X" else "M", [anc], p)
        return fragment

    return extract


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


def _decoded_batches(
    c: stim.Circuit, shots: int, seed: int, *, decompose: bool = False
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    import torch

    from flagquantum.qec import DetectorErrorModel
    from flagquantum.qec.adapters.stim import stim_circuit_to_dem_text
    from flagquantum.qec.decoders.sparse_blossom import SparseBlossomDecoder
    from flagquantum.qec.dem.graph import DecodingGraph

    if shots < 1:
        raise ValueError("shots must be positive")
    text = stim_circuit_to_dem_text(str(c), decompose_errors=decompose)
    model = DetectorErrorModel.from_stim_text(text, use_decomp_suggestions=decompose)
    if decompose:
        # Approximate cross-sector correlations only in the matching weights.
        model = model.merge_duplicate_mechanisms()
    graph = DecodingGraph.from_detector_error_model(model)
    decoder = SparseBlossomDecoder(graph)
    sampler = c.compile_detector_sampler(seed=seed)
    for offset in range(0, shots, 2048):
        events, actual = sampler.sample(
            shots=min(2048, shots - offset), separate_observables=True, bit_packed=True
        )
        predicted = decoder.decode_packed_batch(torch.from_numpy(events))
        yield predicted, torch.from_numpy(actual)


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
