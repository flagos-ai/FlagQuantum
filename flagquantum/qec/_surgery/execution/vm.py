"""Shot-batched patch execution with logical trajectories and online frame tracking."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from itertools import zip_longest
from typing import TYPE_CHECKING, Literal

import numpy as np

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.decoding.probe import _Probe, _Program, _programs
from flagquantum.qec._surgery.execution.controller import _Timing
from flagquantum.qec._surgery.execution.feedback import _fault
from flagquantum.qec._surgery.planning.schedule import iter_surgery_instructions

if TYPE_CHECKING:
    from flagquantum.qec._surgery.execution.hybrid import _Hybrid


def _instructions(plan: _Row, events: Iterable[_Row] | None) -> Iterator[_Row]:
    expected = iter_surgery_instructions(plan)
    if events is None:
        yield from expected
        return
    for i, (ref, event) in enumerate(zip_longest(expected, events)):
        if ref is None or ref != event:
            raise ValueError(f"instruction stream mismatch at event {i}")
        yield ref


def _faults(
    plan: _Row, faults: Iterable[_Row], control: bool
) -> tuple[
    dict[tuple[int, str], dict[int, list[tuple[str, int]]]], set[tuple[int, str]]
]:
    operations = {op["index"]: op for op in plan["operations"]}
    forced: dict[tuple[int, str], dict[int, list[tuple[str, int]]]] = {}
    flips = set()
    for item in faults:
        if not isinstance(item, dict):
            raise ValueError("invalid fault address")
        index = item.get("gate")
        register = item.get("register")
        if (
            type(index) is not int
            or index not in operations
            or not isinstance(register, str)
        ):
            raise ValueError("invalid fault address")
        template = plan["templates"][operations[index]["template"]]
        key = (index, register)
        if (
            set(item) == {"gate", "register", "flip"}
            and item["flip"] is True
            and register in ("A.raw", "Y.raw")
            and any(e.get("register") == register for e in template)
        ):
            if key in flips:
                raise ValueError("duplicate readout fault")
            flips.add(key)
            continue
        site, step, axis = item.get("site"), item.get("round"), item.get("pauli")
        if (
            control
            or set(item) != {"gate", "register", "site", "round", "pauli"}
            or type(site) is not int
            or not 0 <= site < plan["distance"] ** 2
            or type(step) is not int
            or not 0 <= step < plan["distance"]
            or axis not in ("X", "Y", "Z")
            or not any(
                e["op"] == "syndrome" and e["register"] == register for e in template
            )
        ):
            raise ValueError("invalid control-patch fault")
        forced.setdefault(key, {}).setdefault(step, []).append((axis, site))
    return forced, flips


class _Machine:
    """Keep simulated output faults separate from the decoder's Pauli frame."""

    def __init__(
        self,
        plan: _Row,
        shots: int,
        seed: int,
        noise: float,
        window: int,
        commit: int,
        control: bool,
        faults: Iterable[_Row],
        trace: bool,
        hybrid: _Hybrid | None = None,
    ) -> None:
        self.locations = plan["homes"].copy()
        self.homes = plan["homes"]
        self.n = int(plan["logical_qubits"])
        self.d = int(plan["distance"])
        self.shots = int(shots)
        self.control = control
        self.trace = trace
        self.noise = noise
        self.seed = seed
        self.window = window
        self.commit = commit
        self.rng = np.random.default_rng(seed)
        self.frame = np.zeros((self.n, shots), dtype=np.uint8)
        self.rows = np.arange(shots)
        self.programs: dict[str, _Program] = {}
        self.contexts: dict[int, _Row] = {}
        self.counts: Counter[str] = Counter()
        self.log: list[_Row] = []
        self.history: list[_Row] = []
        self.forced, self.flips = _faults(plan, faults, control)
        self.matching_backend = "pymatching"
        self.resource_errors: dict[int, np.ndarray] = {}
        self.hybrid = hybrid
        if not control and hybrid is None:
            self.cols = np.arange(1 << self.n)
            self.state = np.zeros((shots, len(self.cols)), dtype=np.complex128)
            self.state[:, 0] = 1

    def _mask(self, q: int) -> int:
        return 1 << (self.n - 1 - q)

    def _hadamard(self, q: int) -> None:
        f = self.frame[q]
        self.frame[q] = (f >> 1) | ((f & 1) << 1)
        if self.hybrid is not None:
            self.hybrid.h(q)
        elif not self.control:
            mask = self._mask(q)
            self.state = (
                self.state[:, self.cols ^ mask]
                + self.state * np.where(self.cols & mask, -1, 1)
            ) / np.sqrt(2)

    def _cx(self, q: int, t: int) -> None:
        self.frame[t] ^= self.frame[q] & 2
        self.frame[q] ^= self.frame[t] & 1
        if self.hybrid is not None:
            self.hybrid.cx(q, t)
        elif not self.control:
            cols = self.cols ^ np.where(self.cols & self._mask(q), self._mask(t), 0)
            self.state = self.state[:, cols]

    def _correct(self, ctx: _Row, q: int, offset: int = 0) -> None:
        if self.control:
            return
        rows = ctx["rows"]
        actual, predicted = ctx["decoded"]
        self.frame[q, rows] ^= predicted[:, offset] + 2 * predicted[:, offset + 1]
        errors = actual[:, offset] + 2 * actual[:, offset + 1]
        if self.hybrid is not None:
            self.hybrid.pauli(q, rows, errors)
            return
        block = self.state[rows]
        _fault(block, self._mask(q), errors)
        self.state[rows] = block

    def _gate_program(self, e: _Row) -> _Program:
        kind = (
            "h"
            if e["stage"] == "rotate"
            else ("cx" if len(e["wires"]) == 2 else "inject")
        )
        if kind not in self.programs:
            self.programs[kind] = _programs.get(
                ("gate", kind, self.d, self.noise),
                lambda: _Program.gate(kind, self.d, self.noise),
                backend="pymatching",
            )
        return self.programs[kind]

    def _syndrome(self, e: _Row, ctx: _Row) -> None:
        rows = ctx["rows"]
        self.counts["syndrome_rounds"] += len(rows) * e["rounds"]
        if self.control:
            return
        if e["stage"] in ("rotate", "prepare"):
            program = self._gate_program(e)
            self.counts["probes"] += 1
            ctx["probe"] = _Probe(
                program,
                len(rows),
                self.seed + self.counts["probes"],
                self.window,
                self.commit,
                self.counts,
            )
        probe = ctx["probe"]
        before = self.counts["detection_events"]
        decisions = probe.decoder.decisions
        probe.advance(
            e["rounds"], self.forced.get((e["gate_index"], e["register"]), {})
        )
        if e["stage"] in ("rotate", "split_xx"):
            ctx["decoded"] = probe.finish()
            del ctx["probe"]
            if e["stage"] == "rotate":
                self._correct(ctx, e["wires"][0])
        if self.trace:
            self.history.append(
                dict(
                    gate=e["gate_index"],
                    register=e["register"],
                    end=e["end"],
                    active=len(rows),
                    detections=self.counts["detection_events"] - before,
                    decisions=probe.decoder.decisions - decisions,
                    peak_rounds=probe.decoder.peak_rounds,
                )
            )

    def _read(self, e: _Row, ctx: _Row, q: int) -> None:
        # The equatorial A/Y resource makes both Kraus outcomes equiprobable.
        # A pending control X inverts which phase is seen in the logical frame.
        rows = ctx["rows"]
        one = self.rng.integers(2, size=len(rows), dtype=np.uint8)
        raw = one.copy()
        correction = self.frame[q, rows] >> 1
        if not self.control:
            if self.hybrid is not None:
                self.hybrid.phase(q, rows, one, e["register"] == "A.raw")
                if self.resource_errors and e["register"] == "A.raw":
                    # Z on the injected target propagates to the control.
                    self.hybrid.pauli(
                        q, rows, self.resource_errors[e["gate_index"]][rows]
                    )
            else:
                angle = np.pi / (4 if e["register"] == "A.raw" else 2)
                phase = np.exp(1j * angle * np.where(one, -1, 1))
                columns = self.cols[self.cols & self._mask(q) != 0]
                self.state[np.ix_(rows, columns)] *= phase[:, None]
            actual, predicted = ctx["decoded"]
            raw ^= actual[:, 3]
            correction ^= predicted[:, 3]
            self._correct(ctx, q)
        if (e["gate_index"], e["register"]) in self.flips:
            raw ^= 1
            self.counts["readout_flips"] += len(rows)
        ctx["raw"] = raw
        ctx["correction"] = correction

    def _feedback(self, e: _Row, ctx: _Row) -> None:
        rows = ctx["rows"]
        bits = ctx["raw"] ^ ctx["correction"]
        selected = rows[bits != 0]
        ctx[e["output"]] = selected
        ctx["ready"][e["output"]] = e["end"]
        self.counts["feedback_events"] += len(rows)
        self.counts[e["output"]] += len(selected)
        if self.trace:
            self.log.append(
                dict(
                    gate=e["gate_index"],
                    ready=e["end"],
                    output=e["output"],
                    active=len(rows),
                    raw_ones=int(ctx["raw"].sum()),
                    true=len(selected),
                )
            )

    def _decode_cx(self, ctx: _Row, q: int, target: int) -> None:
        self._cx(q, target)
        self._correct(ctx, q)
        self._correct(ctx, target, 2)

    def dispatch(self, e: _Row) -> None:
        i, slot, name = e["gate_index"], e["slot"], e["op"]
        ctx = self.contexts.get(slot)
        if ctx is None or ctx["gate"] != i:
            ctx = dict(gate=i, rows=self.rows, ready={})
            self.contexts[slot] = ctx
        self.counts["events"] += 1
        if e["guard"]:
            if ctx["ready"][e["guard"]] > e["start"]:
                raise ValueError("guard precedes feedback")
            ctx["rows"] = ctx[e["guard"]]
            self.counts["skipped_shot_events"] += self.shots - len(ctx["rows"])
            if not len(ctx["rows"]):
                return
        q = e["wires"][0]
        if name == "pauli_frame":
            self.frame[q] ^= {"i": 0, "x": 2, "y": 3, "z": 1}[e["pauli"]]
        elif name == "transversal_h_rotate":
            self._hadamard(q)
        elif name == "syndrome":
            self._syndrome(e, ctx)
        elif name == "decode_frame":
            if e["target"] == "target":
                target = e["wires"][1]
                self._decode_cx(ctx, q, target)
        elif name == "read_z":
            if e["patch"] == "resource":
                self._read(e, ctx, q)
        elif name == "feedback":
            self._feedback(e, ctx)
        elif name == "frame_z":
            if ctx["ready"][e["condition"]] > e["start"]:
                raise ValueError("condition precedes feedback")
            self.frame[q, ctx[e["condition"]]] ^= 1
        elif name == "move":
            if e["patch"] == "control":
                if self.locations[q] != e["origin"]:
                    raise ValueError("control patch location mismatch")
                self.locations[q] = e["destinations"][-1]
            else:
                if ctx.get("resource") != e["origin"]:
                    raise ValueError("resource location mismatch")
                ctx["resource"] = e["destinations"][-1]
            self.counts["transfer_steps"] += len(ctx["rows"]) * e["steps"]
        elif name == "take_magic":
            ctx["resource"] = "bus"
            self.counts["magic_states"] += self.shots
        elif name not in ("prepare_plus", "prepare_y"):
            raise ValueError(f"unsupported instruction {name}")

    def execute(self, events: Iterable[_Row], workers: int) -> _Row:
        for event in events:
            self.dispatch(event)
        return self.result()

    def result(self) -> _Row:
        if self.locations != self.homes:
            raise ValueError("unreturned control patch")
        out = dict(
            syndrome_trace=self.history,
            counts=dict(self.counts),
            feedback=self.log,
            frame_x_counts=(self.frame >> 1).sum(axis=1).tolist(),
            frame_z_counts=(self.frame & 1).sum(axis=1).tolist(),
        )
        if self.hybrid is not None:
            out.update(self.hybrid.result(self.frame))
        elif not self.control:
            for q, f in enumerate(self.frame):
                _fault(self.state, self._mask(q), f)
            probabilities = np.abs(self.state) ** 2
            if not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-9):
                raise RuntimeError("logical trajectory lost normalization")
            mean = probabilities.mean(axis=0)
            out["probabilities"] = {
                format(i, f"0{self.n}b"): float(p) for i, p in enumerate(mean)
            }
        return out


def _validate_decoder(
    plan: _Row,
    mode: str,
    matching_backend: str,
    shots: int,
    seed: int,
    window: int,
    commit: int,
    noise: float,
) -> None:
    if matching_backend not in ("pymatching", "native", "fused") or (
        matching_backend in ("native", "fused") and mode != "hybrid"
    ):
        raise ValueError("native or fused matching_backend requires hybrid mode")
    if mode not in ("statevector", "control", "continuous", "parallel", "hybrid"):
        raise ValueError("unknown VM mode")
    if any(type(v) is not int for v in (shots, seed, window, commit)) or not (
        1 <= shots <= 100000 and 0 <= seed < 2**63 and 1 <= commit < window
    ):
        raise ValueError("invalid shot count, seed or decoder window")
    if (
        type(noise) not in (int, float)
        or not 0 <= noise < 0.01
        or (mode == "control" and noise)
    ):
        raise ValueError("invalid noise for VM mode")
    if mode not in ("control", "hybrid") and (
        plan["logical_qubits"] > 10 or shots * (1 << plan["logical_qubits"]) > 2**21
    ):
        raise CapabilityError(
            "statevector VM supports up to ten wires and 2**21 amplitudes across shots"
        )


def run_surgery_vm(
    plan: _Row,
    events: Iterable[_Row] | None = None,
    *,
    shots: int = 64,
    seed: int = 42,
    noise: float = 0.0,
    window: int = 9,
    commit: int = 3,
    mode: Literal[
        "statevector", "control", "continuous", "parallel", "hybrid"
    ] = "statevector",
    workers: int = 4,
    max_bond: int = 64,
    factory_noise: float | None = None,
    pooled: bool = False,
    elastic: bool = False,
    controller_latency: int = 0,
    decoder_rounds_per_cycle: int | None = None,
    feedback_deadline: int | None = None,
    decoder_count: int = 1,
    streaming: bool = False,
    decoder_profile: _Row | None = None,
    matching_backend: str = "pymatching",
    faults: Iterable[_Row] = (),
    trace: bool = False,
) -> _Row:
    """Execute a patch plan or verify and execute its absolute instruction stream.

    Statevector mode runs Stim detector probes and sliding PyMatching per
    logical operation. Continuous mode uses a joint register for serial
    plans and independent decoder lanes for overlapping plans. Parallel
    mode always uses lanes with up to workers threads. Control mode
    replays ideal branches and frames only. Hybrid mode uses parallel
    histories with stabilizer and bounded MPS components. It returns
    sample_counts and one_probabilities in qubit order.
    Set factory_noise for A supply in hybrid mode. Set pooled to
    dispatch accepted outputs across lanes at fixed batch deadlines.
    Elastic execution pools across batches and retimes independent gates.
    It requires hybrid mode, a factory rate and a plan with magic demand.
    Optional controller timing reserves serial decode service at readout
    and a fixed response latency. Deadlines include queueing and service.
    Streaming releases incremental work at window boundaries. Decoder count
    models independent service lanes. Pass a measured decoder_profile in
    place of decoder_rounds_per_cycle for distance-specific segment timing.
    Set matching_backend="native" in hybrid mode to use bundled Sparse
    Blossom. The "fused" backend also runs Stim extraction inside the
    native loop and requires the optional embedded Stim build.
    Output samples are conditional on completing every delivery.
    Fault addresses use lowered gate indices and gate-local register names.
    """
    _validate_decoder(plan, mode, matching_backend, shots, seed, window, commit, noise)
    if type(workers) is not int or not 1 <= workers <= 10:
        raise ValueError("workers must be between 1 and 10")
    if type(pooled) is not bool or (pooled and factory_noise is None):
        raise ValueError("pooled requires factory_noise and a boolean flag")
    timing = _Timing(
        controller_latency,
        decoder_rounds_per_cycle,
        feedback_deadline,
        decoder_count,
        streaming,
        decoder_profile,
        window,
        commit,
    )
    timing.validate(elastic)
    if type(elastic) is not bool or (
        elastic and (events is not None or factory_noise is None)
    ):
        raise ValueError(
            "elastic execution requires factory_noise and no fixed event stream"
        )
    requested = shots
    supply = None
    errors: dict[int, np.ndarray] = {}
    if factory_noise is not None:
        if (
            mode != "hybrid"
            or type(factory_noise) not in (int, float)
            or not 0 <= factory_noise < 0.01
        ):
            raise ValueError(
                "factory_noise requires hybrid mode and a rate in [0, 0.01)"
            )
    engine: type[_Machine] = _Machine
    hybrid = None
    if mode == "hybrid":
        from flagquantum.qec._surgery.execution.hybrid import _Hybrid

        if type(max_bond) is not int or max_bond < 1:
            raise ValueError("max_bond must be a positive integer")
        if factory_noise is not None:
            from flagquantum.qec._surgery.execution.factory import _sample_factory
            from flagquantum.qec._surgery.planning.schedule import (
                validate_surgery_execution,
            )

            validate_surgery_execution(plan)
            if elastic:
                from flagquantum.qec._surgery.execution.elastic import _run_elastic

                return _run_elastic(
                    plan,
                    shots,
                    seed,
                    noise,
                    factory_noise,
                    window,
                    commit,
                    workers,
                    max_bond,
                    list(faults),
                    trace,
                    timing,
                    matching_backend,
                )
            supply, errors = _sample_factory(plan, shots, seed, factory_noise, pooled)
            shots = supply["completed_shots"]
        if shots:
            hybrid = _Hybrid(plan, shots, seed, max_bond)
    parallel = mode in ("parallel", "hybrid") or (
        mode == "continuous" and plan["peak_parallel"] > 1
    )
    if parallel:
        from flagquantum.qec._surgery.execution.parallel import _Parallel

        engine = _Parallel
    elif mode == "continuous":
        from flagquantum.qec._surgery.execution.continuous import _Continuous

        engine = _Continuous
    if shots:
        machine = engine(
            plan,
            shots,
            seed,
            noise,
            window,
            commit,
            mode == "control",
            hybrid=hybrid,
            faults=faults,
            trace=trace,
        )
        if matching_backend in ("native", "fused"):
            machine.matching_backend = matching_backend
        machine.resource_errors = errors
        result = machine.execute(_instructions(plan, events), workers)
    else:
        _faults(plan, faults, False)
        for _ in _instructions(plan, events):
            pass
        result = dict(
            sample_counts={},
            one_probabilities=None,
            counts={},
            feedback=[],
            syndrome_trace=[],
            workers=workers,
        )
    if matching_backend in ("native", "fused"):
        result["matching_backend"] = matching_backend
    if supply is not None:
        result["factory"] = supply
    return dict(
        mode=mode,
        shots=requested,
        seed=seed,
        noise=noise,
        window=window,
        commit=commit,
        cycles=plan["cycles"],
        schedule_identity=plan["schedule_identity"],
        scope=(
            "Ideal control replay without syndrome sampling or output probabilities."
            if mode == "control"
            else (
                "Parallel wire histories with joint CX decoding and ideal boundaries at CX entry, CX exit and resource readouts."
                if parallel
                else (
                    "Serial continuous extraction through Clifford gates, storage and transfers. Ideal resource inputs and reference boundaries at destructive readouts."
                    if mode == "continuous"
                    else "Independent encoded probes per gate. Ideal transfers, idle periods, raw resources and reference boundaries."
                )
            )
        ),
        **result,
    )
