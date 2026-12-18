"""Joint encoded histories for serial timed patch plans."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.decoding.channel import _window
from flagquantum.qec._surgery.decoding.probe import _Probe, _Program, _programs
from flagquantum.qec._surgery.execution.vm import _Machine

if TYPE_CHECKING:
    import stim

    from flagquantum.qec._surgery.execution.program import _Register


class _Continuous(_Machine):
    """Delay the joint output Pauli channel until the next classical decision."""

    def __init__(
        self, plan: _Row, *args: Any, faults: Iterable[_Row], **kwargs: Any
    ) -> None:
        local = []
        self.timed: dict[int, list[tuple[str, int]]] = {}
        for item in faults:
            if not isinstance(item, dict) or "cycle" not in item:
                local.append(item)
                continue
            cycle, wire, site, axis = (
                item.get(k) for k in ("cycle", "wire", "site", "pauli")
            )
            n = plan["distance"] ** 2
            if (
                len(item) != 4
                or type(cycle) is not int
                or not 0 <= cycle < plan["cycles"]
                or type(wire) is not int
                or not 0 <= wire < plan["logical_qubits"]
                or type(site) is not int
                or not 0 <= site < n
                or axis not in ("X", "Y", "Z")
            ):
                raise ValueError("invalid timed data fault")
            self.timed.setdefault(cycle, []).append((axis, wire * n + site))
        kwargs["faults"] = local
        super().__init__(plan, *args, **kwargs)
        self.clock = 0
        self.pending: list[_Row] = []

    def _compile(self, events: list[_Row], wire: int | None, width: int) -> _Program:
        # Match exactly the inputs consumed by schedule(). Absolute cycles,
        # fault addresses, shot counts and seeds belong to the new probe.
        key = (
            "lane",
            self.d,
            self.noise,
            self.matching_backend,
            width,
            wire,
            tuple(
                (
                    e["op"],
                    tuple(e.get("wires", ())),
                    e.get("stage"),
                    e.get("patch"),
                    e.get("steps"),
                    e["end"] - e["start"],
                )
                for e in events
            ),
        )
        data = tuple(range(width))

        def schedule(r: _Register, ideal: stim.Circuit) -> None:
            r.watch = data
            for e in events:
                op = e["op"]
                if op == "syndrome":
                    if e["stage"] == "rotate":
                        r.single(e["wires"][0], "h")
                        ideal.append("H", e["wires"])
                    elif e["stage"] == "prepare":
                        if len(e["wires"]) == 2:
                            q, t = e["wires"]
                        else:
                            q, t = e["wires"][0], width
                            r.watch = (*data, t)
                        r.cx(q, t)
                        ideal.append("CX", [q, t])
                elif op == "move":
                    q = e["wires"][0]
                    if e["patch"] == "resource":
                        q = width
                        r.watch = (*data, q)
                    # Relabel the destination. Discarding the vacated SWAP
                    # half leaves 12 of 15 nonidentity pairs on the payload.
                    for _ in range(e["steps"]):
                        r.c.append(
                            "DEPOLARIZE1", range(q * r.n, (q + 1) * r.n), 0.8 * r.p
                        )
                        r.rounds(r.watch)
                else:
                    r.rounds(data, cycles=e["end"] - e["start"])

        def build() -> _Program:
            c = _window(
                width, (), self.d, self.noise or 0.001, inject=wire, schedule=schedule
            )
            return _Program(
                c, self.noise, native=self.d >= 9, backend=self.matching_backend
            )

        return _programs.get(key, build, backend=self.matching_backend)

    def _decode(
        self,
        events: list[_Row],
        wires: tuple[int, ...],
        wire: int | None,
        shots: int,
        number: int,
    ) -> tuple[Any, Counter[str], list[_Row]]:
        # Remap absolute fault addresses to this independent encoded register.
        timed: dict[int, list[tuple[str, int]]] = {}
        for cycle, errors in self.timed.items():
            for axis, address in errors:
                q, site = divmod(address, self.d**2)
                if q in wires:
                    timed.setdefault(cycle, []).append(
                        (axis, wires.index(q) * self.d**2 + site)
                    )
        counts: Counter[str] = Counter()
        history: list[_Row] = []
        program = self._compile(events, wire, len(wires))
        probe = _Probe(
            program,
            shots,
            self.seed + number,
            self.window,
            self.commit,
            counts,
        )
        for e in events:
            duration = e["end"] - e["start"]
            before = counts["detection_events"]
            decisions = probe.decoder.decisions
            faults = {}
            if e["op"] == "syndrome":
                offset = e["wires"][0] * self.d**2
                local = self.forced.get((e["gate_index"], e["register"]), {})
                faults = {k: [(a, offset + i) for a, i in v] for k, v in local.items()}
            for cycle, errors in timed.items():
                if e["start"] <= cycle < e["end"]:
                    faults.setdefault(cycle - e["start"], []).extend(errors)
                    counts["timed_fault_shots"] += shots * len(errors)
            probe.advance(duration, faults)
            counts["extraction_shot_cycles"] += duration * shots
            if self.trace:
                history.append(
                    dict(
                        probe=number,
                        gate=e.get("gate_index"),
                        register=e.get("register", e["op"]),
                        start=e["start"],
                        end=e["end"],
                        active=shots,
                        detections=counts["detection_events"] - before,
                        decisions=probe.decoder.decisions - decisions,
                        peak_rounds=probe.decoder.peak_rounds,
                    )
                )
        before = counts["detection_events"]
        decoded = probe.finish()
        if self.trace:
            # Attribute final parity checks to the last event without adding
            # an extra cycle to the reserved timeline.
            tail = counts["detection_events"] - before
            history[-1]["boundary_detections"] = tail
            history[-1]["detections"] += tail
        return decoded, counts, history

    def _merge_stats(self, counts: Counter[str], history: list[_Row]) -> None:
        peak = counts.pop("peak_buffered_rounds", 0)
        self.counts["peak_buffered_rounds"] = max(
            self.counts["peak_buffered_rounds"], peak
        )
        self.counts.update(counts)
        self.history.extend(history)

    def _run(self, events: list[_Row], ctx: _Row, wire: int | None = None) -> None:
        rows = ctx["rows"]
        if not events or not len(rows):
            return
        self.counts["probes"] += 1
        ctx["decoded"], counts, history = self._decode(
            events, tuple(range(self.n)), wire, len(rows), self.counts["probes"]
        )
        self._merge_stats(counts, history)
        for q in range(self.n):
            if q != wire:
                self._correct(ctx, q, 2 * q)
        if wire is not None:
            # Present the control and consumed resource to the VM readout.
            indices = [2 * wire, 2 * wire + 1, 2 * self.n, 2 * self.n + 1]
            ctx["decoded"] = tuple(bits[:, indices] for bits in ctx["decoded"])

    def _syndrome(self, e: _Row, ctx: _Row) -> None:
        self.pending.append(e)
        self.counts["syndrome_rounds"] += len(ctx["rows"]) * e["rounds"]

    def _decode_cx(self, ctx: _Row, q: int, target: int) -> None:
        self._cx(q, target)

    def _read(self, e: _Row, ctx: _Row, q: int) -> None:
        self._run(self.pending, ctx, q)
        self.pending.clear()
        super()._read(e, ctx, q)

    def dispatch(self, e: _Row) -> None:
        start, end = e["start"], e["end"]
        if start < self.clock:
            raise CapabilityError(
                "continuous mode requires a serial plan with parallelism=(1,)"
            )
        if start > self.clock:
            self.pending.append(dict(op="idle", start=self.clock, end=start))
            self.counts["idle_cycles"] += start - self.clock
        self.clock = end
        if e["op"] == "prepare_y" and e["guard"]:
            ctx = self.contexts[e["slot"]]
            active = ctx[e["guard"]]
            skipped = np.setdiff1d(self.rows, active, assume_unique=True)
            # Inactive shots store all data for the reserved Y surgery.
            duration = 5 * self.d
            idle = dict(op="skipped_y", start=start, end=start + duration)
            self._run([*self.pending, idle], dict(rows=skipped))
            self.counts["skipped_y_shot_cycles"] += duration * len(skipped)
            if not len(active):
                self.pending.clear()
        super().dispatch(e)
        if end > start and e["op"] in ("feedback", "move", "pauli_frame"):
            # Reserved feedback time also elapses on a skipped branch.
            self.pending.append(e)
            self.counts[e["op"] + "_cycles"] += end - start

    def result(self) -> _Row:
        self._run(self.pending, dict(rows=self.rows))
        if self.counts["extraction_shot_cycles"] != self.shots * self.clock:
            raise RuntimeError("incomplete continuous history")
        return super().result()
