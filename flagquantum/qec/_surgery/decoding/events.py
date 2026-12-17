"""Nominal decoding for externally sampled detector events."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.decoding.probe import _Program
from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache
from flagquantum.qec._surgery.execution.parallel import _Parallel

if TYPE_CHECKING:
    import stim
_Bits = NDArray[np.uint8]


def _circuit(program: _Program) -> stim.Circuit:
    import stim

    circuit = stim.Circuit()
    for fragment in program.rounds:
        circuit += fragment
    circuit += program.tail
    return circuit


def _model(program: _Program) -> stim.DetectorErrorModel:
    return _circuit(program).detector_error_model().flattened()


class _DecodingVM(_Parallel):
    """Decode supplied events and return them to the normal frame dispatcher."""

    def _predict(
        self, program: _Program, events: _Bits, packed: bool, replay_cache: _WindowCache
    ) -> _Bits:
        decoder = _Stream(
            program.graph,
            len(events),
            self.window,
            self.commit,
            cache=replay_cache,
            backend=program.backend,
        )
        if packed:
            return decoder.decode_packed_record(events, program.detector_widths)
        start = 0
        for width in program.detector_widths:
            decoder.push(events[:, start : start + width])
            start += width
        return decoder.finish()

    def _decode_events(
        self,
        program: _Program,
        local: list[_Row],
        wires: tuple[int, ...],
        rows: Any,
        inject: bool,
        events: _Bits,
        actual: _Bits,
        *,
        packed: bool = False,
        replay_cache: _WindowCache | None = None,
    ) -> Future[Any]:
        # Use the nominal decoder even on tilted trajectories.
        if replay_cache is None:
            replay_cache = (
                program.cache
                if program.backend == "pymatching"
                else program.cache.fork(None)
            )
        predicted = self._predict(program, events, packed, replay_cache)
        return self._complete_decode(local, wires, rows, inject, actual, predicted)

    def _complete_decode(
        self,
        local: list[_Row],
        wires: tuple[int, ...],
        rows: Any,
        inject: bool,
        actual: _Bits,
        predicted: _Bits,
    ) -> Future[Any]:
        # Hand a completed job back to the normal frame and feedback dispatcher.
        self.counts["probes"] += 1
        cycles = local[-1]["end"] - local[0]["start"]
        job: Future[Any] = Future()
        job.set_result(
            (
                (actual, predicted),
                Counter(extraction_shot_cycles=cycles * len(rows)),
                [],
            )
        )
        if not inject:
            self.jobs[self.counts["probes"]] = (wires, rows, job)
        return job
