"""Defensive importance sampling of detector mechanisms on static surgery plans."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery.execution import (
    _emit_instructions,
    validate_surgery_execution,
)
from flagquantum.qec._surgery.hybrid import _Hybrid
from flagquantum.qec._surgery.optimizer import _lower_bound
from flagquantum.qec._surgery.parallel import _Parallel
from flagquantum.qec._surgery.probe import _Program
from flagquantum.qec._surgery.sampling import _check_expected, _validate_budget
from flagquantum.qec._surgery.stream import _Stream
from flagquantum.qec._surgery.vm import _Row, _validate_decoder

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


class _Law:
    """Two distributions on the same detector and observable coordinates."""

    def __init__(self, program: _Program, multiplier: float) -> None:
        import stim

        circuit = stim.Circuit()
        for fragment in program.rounds:
            circuit += fragment
        circuit += program.tail
        self.target = circuit.detector_error_model().flattened()
        self.proposal, self.normalizer = _tilt(self.target, multiplier)
        self.log_odds = math.log(multiplier)

    def draw(
        self, tilted: NDArray[np.bool_], rng: np.random.Generator
    ) -> tuple[_Bits, _Bits, _Floats]:
        n = len(tilted)
        events = np.empty((n, self.target.num_detectors), dtype=np.uint8)
        actual = np.empty((n, self.target.num_observables), dtype=np.uint8)
        log_ratio = np.empty(n)
        for mask, model in ((tilted, self.proposal), (~tilted, self.target)):
            count = int(mask.sum())
            if not count:
                continue
            sampler = model.compile_sampler(seed=int(rng.integers(2**63)))
            det, obs, errors = sampler.sample(
                count, bit_packed=True, return_errors=True
            )
            events[mask] = np.unpackbits(
                det, axis=1, count=events.shape[1], bitorder="little"
            )
            actual[mask] = np.unpackbits(
                obs, axis=1, count=actual.shape[1], bitorder="little"
            )
            # log(Q/P) = K log(multiplier) - sum log(1 + (multiplier-1)p_i).
            log_ratio[mask] = (
                _POPCOUNT[errors].sum(axis=1) * self.log_odds - self.normalizer
            )
        return events, actual, log_ratio


def _weights(log_ratio: _Floats, nominal: float) -> _Floats:
    """Invert the full trajectory mixture, irrespective of its sampled component."""
    if nominal == 1:
        return np.ones_like(log_ratio)
    return np.exp(-np.logaddexp(math.log(nominal), math.log1p(-nominal) + log_ratio))


class _Readout(_Hybrid):
    def result(self, frame: _Bits) -> _Row:
        samples, _ = self._readout(frame)
        return dict(samples=samples)


class _WeightedVM(_Parallel):
    """Follow the VM's guarded lane schedule while retaining original shot indices."""

    def sample(
        self,
        plan: _Row,
        law: Callable[[_Program], _Law],
        rng: np.random.Generator,
        nominal: float,
    ) -> tuple[_Bits, _Floats]:
        self.law = law
        self.sampler_rng = rng
        self.tilted = rng.random(self.shots) >= nominal
        self.log_ratio = np.zeros(self.shots)
        for event in _emit_instructions(plan):
            self.dispatch(event)
        result = self.result()
        return result["samples"], _weights(self.log_ratio, nominal)

    def _enqueue(
        self, local: list[_Row], wires: tuple[int, ...], rows: Any, inject: bool
    ) -> Future:
        program = self._compile(local, 0 if inject else None, len(wires))
        events, actual, ratio = self.law(program).draw(
            self.tilted[rows], self.sampler_rng
        )
        self.log_ratio[rows] += ratio
        # Use the nominal decoder even on tilted trajectories.
        decoder = _Stream(
            program.graph,
            len(rows),
            self.window,
            self.commit,
            cache=program.cache
            if program.backend == "pymatching"
            else program.cache.fork(None),
            backend=program.backend,
        )
        start = 0
        for width in program.detector_widths:
            decoder.push(events[:, start : start + width])
            start += width
        predicted = decoder.finish()
        # Hand a completed job back to the normal frame and feedback dispatcher.
        self.counts["probes"] += 1
        cycles = local[-1]["end"] - local[0]["start"]
        job: Future = Future()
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


def estimate_surgery_importance(
    plan: _Row,
    *,
    expected: str,
    noise: float,
    odds_multiplier: float,
    shots: int = 8192,
    batch_shots: int = 512,
    nominal_fraction: float = 0.1,
    seed: int = 2026,
    confidence: float = 0.95,
    matching_backend: str = "pymatching",
    window: int = 9,
    commit: int = 3,
    max_bond: int = 64,
) -> _Row:
    """Estimate static hybrid VM output mismatch by fixed-budget importance sampling.

    Args:
        plan: Compiled execution plan with ideal resource inputs.
        expected: Expected bits in wire order, with '*' for ignored wires.
        noise: Physical noise defining the target model and decoder.
        odds_multiplier: Factor of at least one applied to each DEM error's odds.
        shots: Total number of trajectories.
        batch_shots: Maximum number of trajectories in each VM call.
        nominal_fraction: Probability of drawing a whole trajectory from the target.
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
    if type(odds_multiplier) not in (float, int) or not 1 <= odds_multiplier <= 1e15:
        raise ValueError("invalid odds_multiplier")
    if (
        type(nominal_fraction) not in (float, int)
        or not np.finfo(float).eps <= nominal_fraction <= 1
    ):
        raise ValueError("invalid nominal_fraction")

    @lru_cache(maxsize=12)
    def law(program: _Program) -> _Law:
        return _Law(program, odds_multiplier)

    rng = np.random.default_rng(seed)
    checks = [(i, int(v)) for i, v in enumerate(expected) if v != "*"]
    total = squares = weighted = second = 0.0
    failures = underflows = 0
    for start in range(0, shots, batch_shots):
        n = min(batch_shots, shots - start)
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
        samples, weights = vm.sample(plan, law, rng, nominal_fraction)
        wrong = np.zeros(n, dtype=bool)
        for i, value in checks:
            wrong |= samples[:, i] != value
        failures += int(wrong.sum())
        underflows += int(np.count_nonzero(weights == 0))
        total += float(weights.sum())
        squares += float(weights @ weights)
        errors = weights[wrong]
        weighted += float(errors.sum())
        second += float(errors @ errors)

    estimate = weighted / shots
    # The defensive component bounds each weighted indicator by 1 / nominal.
    scale = 1.0 if odds_multiplier == 1 or noise == 0 else nominal_fraction
    mean = min(1.0, estimate * scale)
    lower = _lower_bound(mean, shots, 2, alpha=1 - confidence) / scale
    upper = (1 - _lower_bound(1 - mean, shots, 2, alpha=1 - confidence)) / scale
    return dict(
        shots=shots,
        proposal_failures=failures,
        scope="Static hybrid VM output mismatch with ideal resource inputs and nominal decoding.",
        failure_rate=estimate,
        lower=min(1.0, lower),
        upper=min(1.0, upper),
        confidence=confidence,
        standard_error=math.sqrt(
            max(0.0, second - weighted * estimate) / (shots * (shots - 1))
        )
        if shots > 1 and second > 0
        else None,
        mean_weight=total / shots,
        underflowed_weights=underflows,
        effective_sample_size=total * total / squares if squares else 0.0,
        failure_effective_sample_size=weighted * weighted / second if second else 0.0,
        expected=expected,
        noise=noise,
        odds_multiplier=odds_multiplier,
        nominal_fraction=nominal_fraction,
        seed=seed,
        batch_shots=batch_shots,
        matching_backend=matching_backend,
        window=window,
        commit=commit,
        max_bond=max_bond,
        distance=plan["distance"],
    )
