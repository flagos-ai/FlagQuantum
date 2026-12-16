"""Generate and decode odd-distance Bell preparation by two lattice surgeries."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import TYPE_CHECKING

from flagquantum.qec import RotatedSurfaceCode

if TYPE_CHECKING:
    import stim
    import torch


def _product(axis: str, wires: tuple[int, ...]) -> str:
    return "*".join(f"{axis}{wire}" for wire in wires)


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

    extensions: dict[frozenset[int], tuple[int, ...]] = {}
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
                extended = (wire(base, edge + i), wire(base, edge + i + 1))
                extensions[frozenset(extended)] = (*extended, 3 * n + i, 3 * n + i + 1)
    for base in (0, n, 2 * n):
        for check in code.stabilizers:
            axis = "X" if check.x_qubits else "Z"
            data: tuple[int, ...] = tuple(
                base + i for i in check.x_qubits or check.z_qubits
            )
            if axis == "Z":
                data = tuple(sorted(data, key=lambda q: (q % d, q // d)))
            patches.append((axis, extensions.get(frozenset(data), data)))
    return patches, seams


@lru_cache(maxsize=12)
def _extractor(anc: int, p: float) -> Callable[[str, tuple[int, ...]], stim.Circuit]:
    import stim

    @lru_cache(maxsize=4096)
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
