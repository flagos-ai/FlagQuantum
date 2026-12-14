"""Round-by-round encoded reference probes for the patch instruction VM."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec import DetectorErrorModel
from flagquantum.qec._surgery.channel import _channel
from flagquantum.qec._surgery.stream import _Stream
from flagquantum.qec.adapters.stim import stim_circuit_to_dem_text
from flagquantum.qec.dem.graph import DecodingGraph

if TYPE_CHECKING:
    import stim

_Bits = NDArray[np.uint8]


class _Program:
    """Compile one gate channel. Keep fault injection out of the matching graph."""

    @classmethod
    def gate(cls, gate: str, distance: int, noise: float) -> _Program:
        return cls(_channel(gate, distance, noise or 0.001), noise)

    def __init__(self, c: stim.Circuit, noise: float) -> None:
        text = stim_circuit_to_dem_text(str(c), decompose_errors=True)
        model = DetectorErrorModel.from_stim_text(
            text, use_decomp_suggestions=True
        ).merge_duplicate_mechanisms()
        self.graph = DecodingGraph.from_detector_error_model(model)
        flat = (c if noise else c.without_noise()).flattened()
        start = 0
        self.rounds = []
        for i, op in enumerate(flat):
            if op.name == "TICK":
                self.rounds.append(flat[start : i + 1])
                start = i + 1
        self.tail = flat[start:]


class _Probe:
    """Detector decisions use only the observed prefix and the compiled graph."""

    def __init__(
        self,
        program: _Program,
        shots: int,
        seed: int,
        window: int,
        commit: int,
        counts: Counter[str],
    ) -> None:
        import stim

        self.program = program
        self.sim = stim.FlipSimulator(batch_size=shots, seed=seed)
        self.decoder = _Stream(program.graph, shots, window, commit)
        self.offset = 0
        self.counts = counts

    def _push(self, fragment: stim.Circuit) -> None:
        before = self.sim.num_detectors
        self.sim.do(fragment)
        if self.sim.num_detectors > before:
            events = np.stack(
                [
                    self.sim.get_detector_flips(detector_index=i)
                    for i in range(before, self.sim.num_detectors)
                ],
                axis=1,
            )
            self.counts["detection_events"] += int(events.sum())
            self.decoder.push(events.astype(np.uint8))

    def advance(self, rounds: int, faults: dict[int, list[tuple[str, int]]]) -> None:
        import stim

        for i in range(rounds):
            self._push(self.program.rounds[self.offset])
            self.offset += 1
            for pauli, q in faults.get(i, ()):
                self.sim.do(stim.Circuit(f"{pauli}_ERROR(1) {q}"))
                self.counts["injected_paulis"] += 1

    def finish(self) -> tuple[_Bits, _Bits]:
        if self.offset != len(self.program.rounds):
            raise ValueError("incomplete syndrome history")
        self._push(self.program.tail)
        self.counts["commits_before_flush"] += self.decoder.decisions
        predicted = self.decoder.finish()
        actual = self.sim.get_observable_flips().T.astype(np.uint8)
        self.counts["peak_buffered_rounds"] = max(
            self.counts["peak_buffered_rounds"], self.decoder.peak_rounds
        )
        self.counts["decoded_blocks"] += len(actual)
        self.counts["nonzero_predictions"] += int(predicted.any(axis=1).sum())
        self.counts["residual_blocks"] += int((predicted ^ actual).any(axis=1).sum())
        return actual, predicted
