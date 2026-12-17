"""Defensive importance sampling of detector mechanisms on static surgery plans."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.cache.management import _LanePlan
from flagquantum.qec._surgery.decoding.probe import _Program
from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache
from flagquantum.qec._surgery.execution.hybrid import _Hybrid
from flagquantum.qec._surgery.execution.parallel import _Parallel
from flagquantum.qec._surgery.execution.vm import _validate_decoder
from flagquantum.qec._surgery.planning.optimizer import _lower_bound
from flagquantum.qec._surgery.planning.schedule import (
    _emit_instructions,
    validate_surgery_execution,
)
from flagquantum.qec._surgery.sampling.adaptive import _check_expected, _validate_budget
from flagquantum.qec._surgery.sampling.paths import _Directed

if TYPE_CHECKING:
    import stim

_Bits = NDArray[np.uint8]
_Floats = NDArray[np.float64]
_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
    axis=1, dtype=np.uint8
)


def _tilt(
    model: stim.DetectorErrorModel, multiplier: float
) -> tuple[stim.DetectorErrorModel, float]:
    """Change odds once per independent error, keeping all its joint effects."""
    import stim

    proposal = stim.DetectorErrorModel()
    terms = []
    for op in model:
        if op.type != "error":
            proposal.append(op)
            continue
        p = op.args_copy()[0]
        q = multiplier * p / (1 + (multiplier - 1) * p)
        if p < 1 and q >= 1:
            raise ValueError("odds_multiplier loses numerical support")
        proposal.append("error", q, op.targets_copy())
        terms.append(math.log1p((multiplier - 1) * p))
    return proposal, math.fsum(terms)


def _circuit(program: _Program) -> stim.Circuit:
    import stim

    circuit = stim.Circuit()
    for fragment in program.rounds:
        circuit += fragment
    circuit += program.tail
    return circuit


def _model(program: _Program) -> stim.DetectorErrorModel:
    return _circuit(program).detector_error_model().flattened()


def _candidates(
    plan: _Row, noise: float, backend: str, window: int, commit: int
) -> tuple[float, ...]:
    """Scale the pilot grid by the expected number of active mechanisms."""

    @lru_cache(maxsize=12)
    def exposure(program: _Program) -> float:
        return math.fsum(
            op.args_copy()[0] for op in _model(program) if op.type == "error"
        )

    class Scan(_LanePlan):
        load = 0.0

        def _warm(self, program: _Program) -> None:
            self.load += exposure(program)

    scan = Scan(plan, 2, 0, noise, window, commit, True, faults=(), trace=False)
    scan.matching_backend = backend
    for event in _emit_instructions(plan):
        scan.dispatch(event)
    scan._finish_plan()
    if not scan.load:
        return (1.0,)
    # Both outcomes of a guard contribute to this planning heuristic only.
    shift = max((plan["distance"] + 1) / 2, math.sqrt(scan.load)) / scan.load
    return tuple(
        sorted({min(1e15, 1 + factor * shift) for factor in (0.5, 1.0, 2.0, 4.0)})
    )


class _Law:
    """Proposals share the same detector and observable coordinates."""

    def __init__(
        self,
        program: _Program,
        multiplier: float | tuple[float, ...],
        directed: bool = False,
    ) -> None:
        factors = multiplier if isinstance(multiplier, tuple) else (multiplier,)
        circuit = _circuit(program)
        self.target = circuit.detector_error_model().flattened()
        self.directed = _Directed(circuit, self.target) if directed else None
        proposals = [_tilt(self.target, r) for r in factors]
        self.models = [model for model, _ in proposals]
        self.normalizers = np.array([z for _, z in proposals])
        self.log_odds = np.array([math.log(r) for r in factors])

    def draw(
        self,
        tilted: NDArray[np.int64],
        rng: np.random.Generator,
        path_mask: NDArray[np.bool_] | None = None,
        count_share: float | None = None,
    ) -> tuple[_Bits, _Bits, _Floats]:
        n = len(tilted)
        events = np.empty((n, self.target.num_detectors), dtype=np.uint8)
        actual = np.empty((n, self.target.num_observables), dtype=np.uint8)
        active = np.empty(n)
        path_log = (
            np.zeros(n if count_share is None else (n, 2))
            if path_mask is not None
            else None
        )
        # Sample the nominal group last to preserve seeded single-factor runs.
        for index in (*range(1, len(self.models) + 1), 0):
            model = self.models[index - 1] if index else self.target
            mask = tilted == index
            count = int(mask.sum())
            if not count:
                continue
            sampler = model.compile_sampler(seed=int(rng.integers(2**63)))
            det, obs, errors = sampler.sample(
                count, bit_packed=True, return_errors=True
            )
            active[mask] = _POPCOUNT[errors].sum(axis=1)
            if (
                path_mask is not None
                and self.directed is not None
                and self.directed.paths
            ):
                if index == 0:
                    selected = np.flatnonzero(path_mask[mask])
                    if len(selected):
                        subset = errors[selected]
                        self.directed.force(
                            subset, rng, 0.8 if count_share is None else count_share
                        )
                        errors[selected] = subset
                        det[selected], obs[selected], _ = sampler.sample(
                            len(selected),
                            bit_packed=True,
                            recorded_errors_to_replay=subset,
                        )
                        active[mask] = _POPCOUNT[errors].sum(axis=1)
                assert path_log is not None
                walk, broad = self.directed.component_logs(errors, active[mask])
                if count_share is None:
                    path_log[mask] = np.logaddexp(
                        math.log1p(-0.8) + walk, math.log(0.8) + broad
                    )
                else:
                    path_log[mask] = np.column_stack((walk, broad))
            events[mask] = np.unpackbits(
                det, axis=1, count=events.shape[1], bitorder="little"
            )
            actual[mask] = np.unpackbits(
                obs, axis=1, count=actual.shape[1], bitorder="little"
            )
        # Evaluate every proposal on the same sampled mechanism pattern.
        ratios = active[:, None] * self.log_odds - self.normalizers
        if path_log is not None:
            return events, actual, np.column_stack((ratios, path_log))
        return events, actual, ratios[:, 0] if len(self.models) == 1 else ratios


def _mixture(log_ratios: _Floats, shares: _Floats) -> _Floats:
    """Log of the tilted mixture density relative to the target."""
    if log_ratios.ndim == 1:
        return log_ratios
    return cast(_Floats, np.logaddexp.reduce(log_ratios + np.log(shares), axis=1))


def _adapt(mass: _Floats, failure_ess: float) -> _Floats:
    """Shrink a weighted failure-responsibility update toward equal shares."""
    uniform: _Floats = np.full(len(mass), 1 / len(mass))
    if not mass.sum():
        return uniform
    strength = 0.8 * failure_ess / (failure_ess + 8)
    return (1 - strength) * uniform + strength * mass / mass.sum()


def _fit_strategies(prior: _Floats, second: _Floats, ess: float) -> _Floats:
    """One damped minimum-second-moment update with a defensive floor."""
    if not second.sum():
        return prior.copy()
    # For disjoint supports the optimum scales as sqrt(prior * second).
    # Responsibilities smoothly divide contributions on overlapping supports.
    score = np.sqrt(prior * (second / second.max()))
    strength = 0.6 * ess / (ess + 8)
    return cast(_Floats, (1 - strength) * prior + strength * score / score.sum())


def _weights(log_ratio: _Floats, nominal: float) -> _Floats:
    """Invert the full trajectory mixture, irrespective of its sampled component."""
    if nominal == 1:
        return np.ones_like(log_ratio)
    return np.exp(-np.logaddexp(math.log(nominal), math.log1p(-nominal) + log_ratio))


class _Readout(_Hybrid):
    def result(self, frame: _Bits) -> _Row:
        samples, _ = self._readout(frame)
        return dict(samples=samples)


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


class _WeightedVM(_DecodingVM):
    """Follow the VM's guarded lane schedule while retaining original shot indices."""

    def sample(
        self,
        plan: _Row,
        law: Callable[[_Program], _Law],
        rng: np.random.Generator,
        nominal: float,
        shares: _Floats | None = None,
        path_fraction: float = 0.0,
        count_share: float | None = None,
    ) -> tuple[_Bits, _Floats]:
        self.law = law
        self.sampler_rng = rng
        if shares is None:
            shares = np.ones(1)
        split = nominal + (1 - nominal) * path_fraction
        boundaries = np.r_[split, split + (1 - split) * np.cumsum(shares)[:-1]]
        draws = rng.random(self.shots)
        self.tilted = np.searchsorted(boundaries, draws, side="right")
        self.path_draw = (draws >= nominal) & (draws < split)
        self.directed_shots = 0
        self.path_lengths: set[int] = set()
        self.count_share = count_share
        self.path_log = None
        if path_fraction:
            self.path_wire = rng.integers(self.n, size=self.shots)
            self.path_cycle = rng.integers(self.end, size=self.shots)
            self.path_log = np.full(
                self.shots if count_share is None else (self.shots, 2), -np.inf
            )
            self.coverage = np.zeros(self.shots, dtype=np.int64)
        self.log_ratio = np.zeros(
            self.shots if len(shares) == 1 else (self.shots, len(shares))
        )
        for event in _emit_instructions(plan):
            self.dispatch(event)
        result = self.result()
        mixed = _mixture(self.log_ratio, shares)
        if self.path_log is not None:
            if np.any(self.coverage != self.n * self.end):
                raise RuntimeError("incomplete wire-cycle partition")
            local = (
                self.path_log
                if count_share is None
                else _mixture(self.path_log, np.array([1 - count_share, count_share]))
            )
            mixed = np.logaddexp(
                math.log1p(-path_fraction) + mixed,
                math.log(path_fraction) + local,
            )
        return result["samples"], _weights(mixed, nominal)

    def _enqueue(
        self, local: list[_Row], wires: tuple[int, ...], rows: Any, inject: bool
    ) -> Future[Any]:
        program = self._compile(local, 0 if inject else None, len(wires))
        law = self.law(program)
        if self.path_log is None:
            events, actual, ratio = law.draw(self.tilted[rows], self.sampler_rng)
        else:
            # Uniform qubit-cycle selection is independent of the realized guards.
            # Marginalize over all lanes, even for globally tilted trajectories.
            first, last = local[0]["start"], local[-1]["end"]
            chosen = (
                self.path_draw[rows]
                & np.isin(self.path_wire[rows], wires)
                & (self.path_cycle[rows] >= first)
                & (self.path_cycle[rows] < last)
            )
            if self.count_share is None:
                events, actual, logs = law.draw(
                    self.tilted[rows], self.sampler_rng, chosen
                )
                local_logs = logs[:, -1]
                ratio = logs[:, :-1]
            else:
                events, actual, logs = law.draw(
                    self.tilted[rows], self.sampler_rng, chosen, self.count_share
                )
                local_logs = logs[:, -2:]
                ratio = logs[:, :-2]
            if law.directed is not None and law.directed.paths:
                self.directed_shots += int(chosen.sum())
                self.path_lengths.update(
                    len(path.layers) for path in law.directed.paths
                )
            area = len(wires) * (last - first)
            self.coverage[rows] += area
            self.path_log[rows] = np.logaddexp(
                self.path_log[rows], local_logs + math.log(area / (self.n * self.end))
            )
            if self.log_ratio.ndim == 1:
                ratio = ratio[:, 0]
        self.log_ratio[rows] += ratio
        return self._decode_events(program, local, wires, rows, inject, events, actual)


def estimate_surgery_importance(
    plan: _Row,
    *,
    expected: str,
    noise: float,
    odds_multiplier: float | tuple[float, ...] | None = None,
    pilot_shots: int | None = None,
    shots: int = 8192,
    batch_shots: int = 512,
    nominal_fraction: float = 0.1,
    path_fraction: float | Literal["auto"] = 0.0,
    seed: int = 2026,
    confidence: float = 0.95,
    matching_backend: str = "pymatching",
    window: int = 9,
    commit: int = 3,
    max_bond: int = 64,
) -> _Row:
    """Estimate static hybrid VM output mismatch with a frozen evaluation mixture.

    Args:
        plan: Compiled execution plan with ideal resource inputs.
        expected: Expected bits in qubit order, with '*' for ignored qubits.
        noise: Physical noise defining the target model and decoder.
        odds_multiplier: Single factor, tuple of distinct factors or None for
            automatic selection from the plan's detector error models.
        pilot_shots: Extra trajectories for tuning the mixture. Defaults to
            min(shots, 1024) for automatic factor or strategy selection and
            zero for explicit factors alone. Zero freezes the initial shares.
        shots: Number of evaluation trajectories, excluding pilot samples.
        batch_shots: Maximum number of trajectories in each VM call.
        nominal_fraction: Probability of drawing a whole trajectory from the target.
        path_fraction: Share of non-nominal draws using shortest boundary paths
            and fixed fault counts in one randomly chosen qubit and cycle, in [0, 1).
            Use "auto" to fit global, walk and count shares on pilot data.
        seed: Root seed for batch and detector sampling.
        confidence: Coverage for a single fixed-budget experiment.
        matching_backend: Either pymatching or native.
        window: Decoder window in rounds.
        commit: Committed rounds per decision.
        max_bond: Hybrid simulator bond limit.

    Returns:
        Unnormalized importance estimate, bounded-mean KL interval, sample
        standard error, effective sample sizes and raw proposal failure count.
        The estimate can exceed one. Only the interval is clipped to [0, 1].
    """
    validate_surgery_execution(plan)
    _check_expected(expected, plan["logical_qubits"])
    _validate_budget(shots, batch_shots, seed, confidence)
    _validate_decoder(
        plan, "hybrid", matching_backend, batch_shots, seed, window, commit, noise
    )
    if matching_backend == "fused":
        raise ValueError("importance sampling requires pymatching or native matching")
    if type(max_bond) is not int or max_bond < 1:
        raise ValueError("invalid max_bond")
    requested_path_fraction = path_fraction
    adaptive = (
        type(requested_path_fraction) is str and requested_path_fraction == "auto"
    )
    automatic = odds_multiplier is None or adaptive
    if pilot_shots is None:
        pilot_shots = min(shots, 1024) if automatic else 0
    if type(pilot_shots) is not int or not 0 <= pilot_shots < 2**53:
        raise ValueError("invalid pilot_shots")
    if (
        type(nominal_fraction) not in (float, int)
        or not np.finfo(float).eps <= nominal_fraction <= 1
    ):
        raise ValueError("invalid nominal_fraction")

    if adaptive:
        fraction = 0.9
    else:
        if type(requested_path_fraction) not in (float, int):
            raise ValueError("invalid path_fraction")
        numeric_fraction = cast(float | int, requested_path_fraction)
        if not 0 <= numeric_fraction < 1:
            raise ValueError("invalid path_fraction")
        fraction = float(numeric_fraction)
    directed = bool(fraction and noise and nominal_fraction < 1 and plan["cycles"])

    if odds_multiplier is None:
        factors = (
            _candidates(plan, noise, matching_backend, window, commit)
            if noise and nominal_fraction < 1
            else (1.0,)
        )
    elif isinstance(odds_multiplier, tuple):
        factors = odds_multiplier
    else:
        factors = (odds_multiplier,)
    if (
        not factors
        or any(type(x) not in (float, int) or not 1 <= x <= 1e15 for x in factors)
        or len(set(factors)) != len(factors)
    ):
        raise ValueError("invalid odds_multiplier")
    adaptive = adaptive and directed
    if (len(factors) == 1 and not adaptive) or nominal_fraction == 1 or noise == 0:
        if not automatic and pilot_shots:
            raise ValueError("pilot_shots requires multiple active proposals")
        pilot_shots = 0

    @lru_cache(maxsize=12)
    def law(program: _Program) -> _Law:
        return _Law(program, factors, directed) if directed else _Law(program, factors)

    checks = [(i, int(v)) for i, v in enumerate(expected) if v != "*"]

    def run(
        count: int, rng: np.random.Generator, shares: _Floats, tuning: bool
    ) -> tuple[_Row, _Floats]:
        mass = np.zeros_like(shares)
        global_shares = shares
        local_fraction = fraction
        count_share = None
        if adaptive:
            global_shares = shares[:-2] / shares[:-2].sum()
            local_fraction = float(shares[-2:].sum())
            count_share = float(shares[-1] / local_fraction)
        allocations = np.zeros(len(factors) + 1, dtype=np.int64)
        total = squares = weighted = second = largest = 0.0
        failures = underflows = 0
        path_shots = directed_shots = 0
        off_walk = 0
        off_walk_mass = 0.0
        lengths: set[int] = set()
        for start in range(0, count, batch_shots):
            n = min(batch_shots, count - start)
            batch_seed = int(rng.integers(2**62))
            hybrid = _Readout(plan, n, batch_seed, max_bond)
            vm = _WeightedVM(
                plan,
                n,
                batch_seed,
                noise,
                window,
                commit,
                False,
                faults=(),
                trace=False,
                hybrid=hybrid,
            )
            vm.matching_backend = matching_backend
            if directed:
                samples, weights = vm.sample(
                    plan,
                    law,
                    rng,
                    nominal_fraction,
                    global_shares,
                    local_fraction,
                    count_share,
                )
                path_shots += int(vm.path_draw.sum())
                directed_shots += vm.directed_shots
                lengths.update(vm.path_lengths)
            else:
                samples, weights = vm.sample(plan, law, rng, nominal_fraction, shares)
            wrong = np.zeros(n, dtype=bool)
            for i, value in checks:
                wrong |= samples[:, i] != value
            failures += int(wrong.sum())
            underflows += int(np.count_nonzero(weights == 0))
            total += float(weights.sum())
            squares += float(weights @ weights)
            errors = weights[wrong]
            if adaptive:
                assert vm.path_log is not None
                outside = np.isneginf(vm.path_log[wrong, 0])
                off_walk += int(outside.sum())
                off_walk_mass += float(errors[outside].sum())
            weighted += float(errors.sum())
            second += float(errors @ errors)
            largest = max(largest, float(errors.max(initial=0)))

            allocations += np.bincount(vm.tilted, minlength=len(factors) + 1)
            if tuning and len(errors):
                # Posterior shares among tilted components, evaluated on complete
                # trajectories. Weight failures back to the target before fitting.
                ratios = vm.log_ratio[wrong]
                if adaptive:
                    assert vm.path_log is not None
                    ratios = np.column_stack((ratios, vm.path_log[wrong]))
                responsibilities = np.exp(
                    ratios + np.log(shares) - _mixture(ratios, shares)[:, None]
                )
                # Fit the second moment for the joint proposal. Preserve the
                # existing first-moment update for numeric path fractions.
                mass += (errors**2 if adaptive else errors) @ responsibilities
        if fraction:
            allocations[0] -= path_shots
            allocations = np.append(allocations, path_shots)
        return (
            dict(
                shots=count,
                off_walk_failures=off_walk if adaptive else None,
                off_walk_failure_share=(
                    off_walk_mass / weighted if adaptive and weighted else None
                ),
                strategy_shares=(
                    dict(
                        global_odds=float(1 - local_fraction),
                        walk=float(local_fraction * (1 - count_share)),
                        count=float(local_fraction * count_share),
                    )
                    if count_share is not None
                    else None
                ),
                path_shots=path_shots,
                directed_shots=directed_shots,
                path_lengths=sorted(lengths),
                proposal_failures=failures,
                underflowed_weights=underflows,
                component_shots=allocations.tolist(),
                mean_weight=total / count,
                effective_sample_size=total * total / squares if squares else 0.0,
                failure_effective_sample_size=(
                    weighted * weighted / second if second else 0.0
                ),
                failure_rate=weighted / count,
                max_failure_share=largest / weighted if weighted else None,
                standard_error=(
                    math.sqrt(
                        max(0.0, second - weighted * weighted / count)
                        / (count * (count - 1))
                    )
                    if count > 1 and second > 0
                    else None
                ),
            ),
            mass,
        )

    shares = np.full(len(factors), 1 / len(factors))
    if adaptive:
        shares = np.r_[0.1 * shares, 0.18, 0.72]
    pilot = None
    if pilot_shots:
        pilot_rng, eval_rng = map(
            np.random.default_rng, np.random.SeedSequence(seed).spawn(2)
        )
        pilot, mass = run(pilot_shots, pilot_rng, shares, True)
        ess = pilot["failure_effective_sample_size"]
        shares = _fit_strategies(shares, mass, ess) if adaptive else _adapt(mass, ess)
    else:
        eval_rng = np.random.default_rng(seed)
    summary, _ = run(shots, eval_rng, shares, False)
    if adaptive:
        fraction = float(shares[-2:].sum())
        shares = shares[:-2] / shares[:-2].sum()
    estimate = summary["failure_rate"]
    # The defensive component bounds each weighted indicator by 1 / nominal.
    scale = (
        1.0 if (factors == (1,) and not directed) or noise == 0 else nominal_fraction
    )
    mean = min(1.0, estimate * scale)
    lower = _lower_bound(mean, shots, 2, alpha=1 - confidence) / scale
    upper = (1 - _lower_bound(1 - mean, shots, 2, alpha=1 - confidence)) / scale
    return dict(
        summary,
        scope="Static hybrid VM output mismatch with ideal resource inputs and nominal decoding.",
        lower=min(1.0, lower),
        upper=min(1.0, upper),
        confidence=confidence,
        pilot=pilot,
        pilot_shots=pilot_shots,
        total_shots=shots + pilot_shots,
        multipliers=list(factors),
        mixture_shares=shares.tolist(),
        expected=expected,
        noise=noise,
        odds_multiplier=(
            list(factors) if isinstance(odds_multiplier, tuple) else odds_multiplier
        ),
        nominal_fraction=nominal_fraction,
        path_fraction=fraction,
        seed=seed,
        batch_shots=batch_shots,
        matching_backend=matching_backend,
        window=window,
        commit=commit,
        max_bond=max_bond,
        distance=plan["distance"],
    )
