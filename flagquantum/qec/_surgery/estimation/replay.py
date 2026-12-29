"""Execution state and replay for budgeted fault-count strata."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec._surgery._arrays import _Bits, _Floats
from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.accelerators.device_sampling import _DeviceSampler
from flagquantum.qec._surgery.accelerators.effect_lookup import _Batch, _Lookup
from flagquantum.qec._surgery.cache.graph_cache import _NativeGraph
from flagquantum.qec._surgery.cache.preparation import _prepare
from flagquantum.qec._surgery.certification.fifth_order import _Five
from flagquantum.qec._surgery.certification.fourth_order import _Four
from flagquantum.qec._surgery.certification.sixth_order import _Six
from flagquantum.qec._surgery.decoding.events import _DecodingVM, _model
from flagquantum.qec._surgery.decoding.precompile import _LanePlan
from flagquantum.qec._surgery.decoding.probe import _Program
from flagquantum.qec._surgery.decoding.stream import _decode_ranges
from flagquantum.qec._surgery.sampling.directed_sampling import _draw_batches
from flagquantum.qec._surgery.sampling.wide_sampling import _WideLaw

if TYPE_CHECKING:
    import stim

    from flagquantum.qec._surgery.accelerators.matching import _AcceleratorReplay
    from flagquantum.qec._surgery.accelerators.multi_device import _DeviceGroup
    from flagquantum.qec._surgery.accelerators.scheduling import _Route
    from flagquantum.qec._surgery.decoding.stream import _WindowCache


def _interval(hits: int, n: int, alpha: float) -> tuple[float, float]:
    """Equal-tailed Clopper-Pearson limits, including the endpoints."""
    from scipy.special import betainccinv, betaincinv

    lo = float(betaincinv(hits, n - hits + 1, alpha / 2)) if hits else 0.0
    hi = float(betainccinv(hits + 1, n - hits, alpha / 2)) if hits < n else 1.0
    return lo, hi


def _probabilities(models: Iterable[stim.DetectorErrorModel]) -> _Floats:
    """Preserve byte-aligned replay offsets, including zero-probability padding."""
    probabilities: list[float] = []
    for model in models:
        probabilities.extend(op.args_copy()[0] for op in model if op.type == "error")
        probabilities.extend([0.0] * (-model.num_errors % 8))
    p = np.asarray(probabilities, dtype=float)
    if np.any(p >= 1):
        raise ValueError("stratification requires mechanism probabilities below one")
    return p


def _lane_inputs(program: _Program) -> tuple[stim.DetectorErrorModel, _Floats]:
    model = _model(program)
    p = _probabilities((model,))
    p.setflags(write=False)
    return model, p


class _Layout(_LanePlan):
    """Collect one independent model per execution, including repeated lanes."""

    ideal: stim.Circuit
    models: list[tuple[_Program, stim.DetectorErrorModel]]

    lane_programs: list[_Program]
    replay_caches: dict[_Program, _WindowCache]
    decoder_pool: ThreadPoolExecutor | None
    decoder_workers: int
    accelerators: dict[_Program, _AcceleratorReplay] | None = None
    decoder_device: str = "cpu"

    group: _DeviceGroup | None = None
    route: _Route | None = None
    pipeline: bool = False

    def _warm(self, program: _Program) -> None:
        # Sequential replay batches share compiled windows, never a live
        # syndrome stream or a native matcher from a different experiment.
        if program.backend == "native" and program not in self.replay_caches:
            self.replay_caches[program] = program.cache.fork(None)
        self.lane_programs.append(program)

    def prepare_models(self, reuse_lane: bool) -> _Floats:
        if reuse_lane:
            program = self.lane_programs[0]
            model, p = _prepare(
                ("lane", program.preparation_token),
                lambda: _lane_inputs(program),
                # Stim owns native instructions and target buffers outside Python.
                native_bytes=lambda pair: 128 * len(pair[0]) + len(str(pair[0])),
            )
            self.models = [(program, model.copy())]
            return np.array(p, dtype=np.float64, copy=True)
        self.models = [(lane, _model(lane)) for lane in self.lane_programs]
        return _probabilities(model for _, model in self.models)

    def _hadamard(self, q: int) -> None:
        self.ideal.append("H", [q])

    def _cx(self, q: int, t: int) -> None:
        self.ideal.append("CX", [q, t])

    def _batches(
        self,
        plan: _Row,
        events: list[_Row],
        inputs: Iterable[tuple[_Batch, NDArray[np.int64] | None]],
        checked: list[int],
        packed: bool,
    ) -> Iterator[tuple[_Bits, NDArray[np.int64] | None]]:
        """Keep at most one previous batch outstanding, draining each group."""
        pending = None
        for bits, chosen in inputs:
            finish = self._replay_flips(
                plan, events, bits, checked, packed_effects=packed
            )
            if not self.pipeline:
                yield finish(), chosen
                continue
            if pending is not None:
                yield pending[0](), pending[1]
            pending = finish, chosen
        if pending is not None:
            yield pending[0](), pending[1]

    def _replay_flips(
        self,
        plan: _Row,
        events: list[_Row],
        bits: _Batch,
        checked: list[int],
        *,
        packed_effects: bool = False,
        host: bool = False,
    ) -> Callable[[], _Bits]:
        # Control mode propagates the Pauli frame without a dense logical state.
        vm = _Replay(
            plan,
            len(bits),
            self.seed,
            self.noise,
            self.window,
            self.commit,
            True,
            faults=(),
            trace=False,
        )
        vm.matching_backend = self.matching_backend
        vm.packed_effects = packed_effects
        vm.errors = bits
        vm.models = self.models
        vm.replay_caches = self.replay_caches
        vm.decoder_pool = self.decoder_pool
        vm.decoder_workers = self.decoder_workers
        vm.accelerators = None if host else self.accelerators
        vm.decoder_device = self.decoder_device
        if self.pipeline and not host:
            vm.prepare()

        def finish() -> _Bits:
            for event in events:
                vm.dispatch(event)
            vm.result()
            if vm.cursor != len(self.models) or vm.offset != bits.shape[1]:
                raise RuntimeError("incomplete decoder lane replay")
            result = np.asarray(vm.frame[checked].T >> 1, dtype=np.uint8)
            return result

        return finish


class _Replay(_DecodingVM):
    """Propagate actual and decoded Paulis together through Clifford gates."""

    errors: _Batch
    models: list[tuple[_Program, stim.DetectorErrorModel]]
    replay_caches: dict[_Program, _WindowCache]
    decoder_pool: ThreadPoolExecutor | None
    decoder_workers: int
    accelerators: dict[_Program, _AcceleratorReplay] | None = None
    decoder_device: str = "cpu"
    packed_effects = False
    cursor = 0
    offset = 0

    prepared: list[tuple[_Bits, Callable[[], tuple[_Bits, int]]]] | None = None

    def prepare(self) -> None:
        # Branch-free schedules supply all lane syndromes before frame dispatch.
        self.prepared = []
        for program, model in self.models:
            events, actual = self._records(model)
            finish = _matcher(self, program).submit(
                events, pool=self.decoder_pool, workers=self.decoder_workers
            )
            self.prepared.append((actual, finish))

    def _predict(
        self, program: _Program, events: _Bits, packed: bool, replay_cache: _WindowCache
    ) -> _Bits:
        predict = super()._predict
        return _decode_ranges(
            events,
            lambda rows: predict(program, rows, packed, replay_cache),
            self.decoder_pool,
            self.decoder_workers,
        )

    def _records(self, model: stim.DetectorErrorModel) -> tuple[_Batch, _Bits]:
        if self.packed_effects:
            middle = self.offset + (model.num_detectors + 7) // 8
            end = middle + (model.num_observables + 7) // 8
            events = self.errors[:, self.offset : middle]
            actual = self.errors[:, middle:end]
            if isinstance(actual, torch.Tensor):
                actual = actual.contiguous().cpu().numpy()
        else:
            end = self.offset + (model.num_errors + 7) // 8
            assert isinstance(self.errors, np.ndarray)
            bits = np.ascontiguousarray(self.errors[:, self.offset : end])
            events, actual, _ = model.compile_sampler(seed=0).sample(
                self.shots, bit_packed=True, recorded_errors_to_replay=bits
            )
        self.offset = end
        return events, np.unpackbits(
            actual, axis=1, count=model.num_observables, bitorder="little"
        )

    def _enqueue(
        self, local: list[_Row], wires: tuple[int, ...], rows: Any, inject: bool
    ) -> Future[Any]:
        if inject or len(rows) != self.shots:
            raise RuntimeError("unexpected conditional decoder lane")
        program, model = self.models[self.cursor]
        self.cursor += 1
        if self.prepared is not None:
            actual, finish = self.prepared[self.cursor - 1]
            predicted = finish()[0]
        else:
            events, actual = self._records(model)
            if self.accelerators is None:
                assert isinstance(events, np.ndarray)
                return self._decode_events(
                    program,
                    local,
                    wires,
                    rows,
                    False,
                    events,
                    actual,
                    packed=True,
                    replay_cache=self.replay_caches.get(program),
                )
            predicted = _matcher(self, program).decode(
                events, pool=self.decoder_pool, workers=self.decoder_workers
            )[0]
        return self._complete_decode(
            local,
            wires,
            rows,
            False,
            actual,
            predicted,
        )

    def _correct(self, ctx: _Row, q: int, offset: int = 0) -> None:
        actual, predicted = ctx["decoded"]
        residual = actual[:, offset : offset + 2] ^ predicted[:, offset : offset + 2]
        self.frame[q] ^= residual[:, 0] + 2 * residual[:, 1]


def _matcher(owner: _Layout | _Replay, program: _Program) -> _AcceleratorReplay:
    from flagquantum.qec._surgery.accelerators.matching import (
        _FlagOSReplay,
        _TritonReplay,
    )
    from flagquantum.qec._surgery.accelerators.metal import _MetalReplay

    assert owner.accelerators is not None
    if program not in owner.accelerators:
        graph = program.graph
        if isinstance(graph, _NativeGraph):
            graph = graph.materialize()
        matcher: _MetalReplay | _TritonReplay | _FlagOSReplay
        if owner.decoder_device == "mps":
            matcher = _MetalReplay(
                graph, program.detector_widths, owner.window, owner.commit
            )
        elif owner.decoder_device == "cuda":
            matcher = _TritonReplay(
                graph, program.detector_widths, owner.window, owner.commit
            )
        else:
            matcher = _FlagOSReplay(
                graph, program.detector_widths, owner.window, owner.commit
            )
        owner.accelerators[program] = matcher
    return owner.accelerators[program]


def _directed_count(
    layout: _Layout,
    plan: _Row,
    events: list[_Row],
    bits: _Batch,
    mismatch: int,
    reference: float,
) -> Callable[[], int]:
    # Directed strata have one deterministic qubit and one final lane.
    # The exact no-fault rate includes any scheduled Pauli frame changes.
    host = layout.route is not None and layout.route.bypass(len(bits))
    if host and isinstance(bits, torch.Tensor):
        bits = bits.cpu().numpy()
    if isinstance(bits, torch.Tensor) and layout.accelerators is not None:
        program, model = layout.models[0]
        matcher = _matcher(layout, program)
        if (
            bits.device == matcher.pairs.device
            and model.num_observables == 2
            and reference in (0, 1)
        ):
            return matcher.submit_count(
                bits,
                int(reference),
                pool=layout.decoder_pool,
                workers=layout.decoder_workers,
                defer=layout.pipeline,
            )
    finish = layout._replay_flips(
        plan, events, bits, [0], packed_effects=True, host=host
    )
    return lambda: int(np.count_nonzero(finish()[:, 0] ^ mismatch))


def _law_order(law: _Four | _Five | _Six | _WideLaw) -> int:
    if isinstance(law, _WideLaw):
        return law.order
    return 6 if isinstance(law, _Six) else 5 if isinstance(law, _Five) else 4


def _directed_groups(
    law: _Four | _Five | _Six | _WideLaw,
    reference: float,
    budget: int,
    eight_shots: int | None,
) -> list[tuple[str, int, float]]:
    order = _law_order(law)
    groups = [
        ("shortest" if order == 4 else "path_flip", 0, 1 - reference),
        ("other_visible" if order == 4 else "residual", budget, 0.0),
        ("corrected", 0, reference),
    ]
    if isinstance(law, _Four) and law.eight is not None:
        if eight_shots is None:
            eight_shots = max(1, budget // (4 if law.support is not None else 32))
        groups[1] = ("other_visible", budget - eight_shots, 0.0)
        groups.append(("length_eight", eight_shots, 0.0))

    return groups


def _stratum(
    k: int,
    mass: float,
    n: int,
    hits: int,
    exact: bool,
    packed: bool,
    rate: float,
    lo: float,
    hi: float,
) -> _Row:
    return dict(
        order=k,
        mass=mass,
        shots=n,
        failures=hits,
        exact=exact,
        packed_effects=packed,
        conditional_rate=rate,
        conditional_lower=lo,
        conditional_upper=hi,
        contribution=mass * rate,
        lower=mass * lo,
        upper=mass * hi,
    )


def _count_packed(
    layout: _Layout,
    plan: _Row,
    events: list[_Row],
    packed_batches: Iterable[_Batch],
    mismatch: int,
    reference: float,
) -> int:
    pending = None
    hits = 0
    for bits in packed_batches:
        finish = _directed_count(layout, plan, events, bits, mismatch, reference)
        if pending is not None:
            hits += pending()
        if layout.pipeline:
            pending = finish
        else:
            hits += finish()
    if pending is not None:
        hits += pending()
    return hits


def _sample_directed(
    law: _Four | _Five | _Six | _WideLaw,
    layout: _Layout,
    plan: _Row,
    events: list[_Row],
    lookup: _Lookup,
    mismatch: int,
    reference: float,
    mass: float,
    budget: int,
    batch: int,
    alpha: float,
    pilot: bool,
    stage: int,
    eight_shots: int | None,
    sampling_workers: int,
    sampling_pool: ThreadPoolExecutor | None,
    sampler: _DeviceSampler | None,
    samplers: dict[torch.device, _DeviceSampler],
    queued: dict[tuple[int, ...], Callable[[], int]],
) -> _Row:
    """Replay sampled subgroups with independent per-order streams."""
    order = _law_order(law)
    groups = _directed_groups(law, reference, budget, eight_shots)
    rows: list[_Row] = []
    for i, (name, n, rate) in enumerate(groups):
        hits = 0
        if n:
            key: tuple[int, ...] = (order, 0, i) if pilot else (order, i)
            if stage:
                key = (order, 2, stage, i)
            draw = (
                law.eight.draw
                if isinstance(law, _Four)
                and name == "length_eight"
                and law.eight is not None
                else law.other
            )

            batches = _draw_batches(
                draw, n, batch, layout.seed, key, sampling_workers, sampling_pool
            )
            if key in queued:
                hits = queued.pop(key)()
            elif samplers:
                assert layout.group is not None
                hits = layout.group.submit_device(
                    samplers, n, batch, layout.seed, key, int(reference)
                )()
            elif layout.group is not None:
                hits = layout.group.count(batches, lookup, int(reference))
            else:
                packed_batches = (
                    sampler.batches(n, batch, layout.seed, key)
                    if sampler is not None
                    else (lookup(ids) for ids in batches)
                )
                hits = _count_packed(
                    layout, plan, events, packed_batches, mismatch, reference
                )
            rate = hits / n
        lo, hi = _interval(hits, n, alpha) if n else (rate, rate)
        share = float(law.shares[i])
        rows.append(
            dict(
                name=name,
                share=share,
                mass=mass * share,
                shots=n,
                failures=hits,
                exact=n == 0,
                conditional_rate=rate,
                conditional_lower=lo,
                conditional_upper=hi,
                contribution=mass * share * rate,
                lower=mass * share * lo,
                upper=mass * share * hi,
            )
        )

    def combine(key: str) -> float:
        return math.fsum(row["share"] * row[key] for row in rows)

    rate = combine("conditional_rate")
    lo = combine("conditional_lower")
    hi = combine("conditional_upper")
    return dict(
        order=order,
        mass=mass,
        shots=budget,
        failures=sum(row["failures"] for row in rows),
        exact=False,
        packed_effects=True,
        subgroups=rows,
        **(
            {"cost_margins": list(law.margins)}
            if isinstance(law, _Four) and law.support is not None
            else {}
        ),
        conditional_rate=rate,
        conditional_lower=lo,
        conditional_upper=hi,
        contribution=mass * rate,
        lower=mass * lo,
        upper=mass * hi,
    )
