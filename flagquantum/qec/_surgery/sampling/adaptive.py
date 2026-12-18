"""Sequential estimation of hybrid surgery VM output failure probabilities."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.execution.vm import run_surgery_vm
from flagquantum.qec._surgery.planning.optimizer import _lower_bound
from flagquantum.qec._surgery.planning.schedule import validate_surgery_execution


def _check_expected(expected: str, width: int) -> None:
    if (
        not isinstance(expected, str)
        or len(expected) != width
        or set(expected) - set("01*")
        or not expected.strip("*")
    ):
        raise ValueError(
            "expected must check at least one wire with 0 or 1 and use * for ignored wires"
        )


def _interval(
    failures: int, shots: int, choices: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Allocate a tail to each side of each prespecified comparison."""
    alpha = 0.05 if confidence == 0.95 else 1 - confidence
    low = _lower_bound(failures / shots, shots, 2 * choices, alpha=alpha)
    success_low = _lower_bound(
        (shots - failures) / shots, shots, 2 * choices, alpha=alpha
    )
    return low, 1 - success_low


def _outcomes(result: _Row, expected: str) -> tuple[int, int, int, float | None]:
    checks = [(i, bit) for i, bit in enumerate(expected) if bit != "*"]
    samples = result["sample_counts"]
    shots = result["shots"]
    aborted = result.get("factory", {}).get("aborted_shots", 0)
    timeouts = result.get("controller", {}).get("timeout_shots", 0)
    if sum(samples.values()) + aborted + timeouts != shots:
        raise RuntimeError("incomplete logical samples")
    errors = sum(
        count
        for bits, count in samples.items()
        if any(bits[i] != bit for i, bit in checks)
    )
    marginals = result["one_probabilities"]
    mean = (
        None
        if aborted + timeouts == shots
        else sum(marginals[i] if bit == "0" else 1 - marginals[i] for i, bit in checks)
        / len(checks)
    )
    return errors, aborted, timeouts, mean


def _validate_budget(
    max_shots: int, batch_shots: int, seed: int, confidence: float
) -> None:
    if type(max_shots) is not int or not 1 <= max_shots <= 2**53 - 1:
        raise ValueError(
            "max_shots must be a positive exactly representable shot count"
        )
    if type(batch_shots) is not int or not 1 <= batch_shots <= 100000:
        raise ValueError("batch_shots must be between 1 and 100000")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("invalid seed")
    if type(confidence) not in (int, float) or not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")


def _sample(
    run: Callable[..., _Row],
    *,
    expected: str,
    seed: int,
    batch_shots: int,
    max_shots: int,
    confidence: float,
    choices: int,
    target_error: float | None,
    absolute_precision: float | None = None,
    relative_precision: float | None = None,
) -> _Row:
    # The schedule is fixed before sampling, including a short final batch.
    checkpoints = [min(batch_shots, max_shots)]
    while checkpoints[-1] < max_shots:
        checkpoints.append(min(max_shots, 2 * checkpoints[-1]))
    rng = np.random.default_rng(seed)
    shots = errors = aborted = timeouts = batches = peak = 0
    bit_sum = 0.0
    history = []
    cycles: Counter[str] = Counter()
    reason = "max_shots"
    for checkpoint in checkpoints:
        while shots < checkpoint:
            size = min(batch_shots, checkpoint - shots)
            result = run(shots=size, seed=int(rng.integers(0, 2**62)))
            if result["shots"] != size:
                raise RuntimeError("unexpected VM batch size")
            wrong, lost, late, mean = _outcomes(result, expected)
            errors += wrong
            aborted += lost
            timeouts += late
            if mean is not None:
                bit_sum += mean * (size - lost - late)
            peak = max(peak, result.get("peak_bond") or 0)
            cycles.update(result.get("cycle_histogram", {}))
            shots += size
            batches += 1
        failures = errors + aborted + timeouts
        rate = failures / shots
        lower, upper = _interval(
            failures, shots, choices * len(checkpoints), confidence
        )
        radius = max(rate - lower, upper - rate)
        history.append(
            dict(
                shots=shots,
                failures=failures,
                failure_rate=rate,
                lower=lower,
                upper=upper,
                radius=radius,
            )
        )
        if target_error is not None and (upper <= target_error or lower > target_error):
            reason = "below_target" if upper <= target_error else "above_target"
            break
        if (
            (absolute_precision is not None or relative_precision is not None)
            and (absolute_precision is None or radius <= absolute_precision)
            and (
                relative_precision is None
                or (lower > 0 and radius <= relative_precision * lower)
            )
        ):
            reason = "precision"
            break
    completed = shots - aborted - timeouts
    summary: dict[str, Any] = dict(
        **history[-1],
        output_errors=errors,
        aborted_shots=aborted,
        timeout_shots=timeouts,
        completed_shots=completed,
        mean_bit_error=bit_sum / completed if completed else None,
        peak_bond=peak,
        batches=batches,
        history=history,
        planned_checks=len(checkpoints),
        stop_reason=reason,
    )
    if cycles:
        summary.update(
            dict(
                cycle_histogram=dict(cycles),
                max_cycles=max(map(int, cycles)),
                mean_cycles=sum(int(k) * n for k, n in cycles.items())
                / sum(cycles.values()),
            )
        )
    return summary


def estimate_surgery_error(
    plan: _Row,
    *,
    expected: str,
    absolute_precision: float | None = None,
    relative_precision: float | None = None,
    target_error: float | None = None,
    confidence: float = 0.95,
    max_shots: int = 100000,
    batch_shots: int = 256,
    seed: int = 2026,
    noise: float = 0.001,
    matching_backend: str = "pymatching",
    **vm_options: Any,
) -> _Row:
    """Estimate per-shot failure probability with simultaneous KL bounds.

    Args:
        plan: Compiled surgery execution plan.
        expected: One 0, 1 or ignored '*' per logical qubit.
        absolute_precision: Maximum deviation from the estimate to either limit.
            Defaults to 0.01 when no stopping criterion is supplied.
        relative_precision: Maximum deviation as a fraction of the positive lower limit.
        target_error: Stop when the interval resolves this error threshold.
        confidence: Joint coverage across all planned checks under independent shots.
        max_shots: Total shot budget, including aborted shots.
        batch_shots: Maximum shots per VM call and first checkpoint.
        seed: Seed for the deterministic stream of batch seeds.
        noise: Physical error probability used by the hybrid VM.
        matching_backend: Hybrid VM matching implementation.
        **vm_options: Hybrid VM settings for windows, workers, factories and timing.

    Returns:
        Failure breakdown, bounds, cumulative checkpoints and stopping reason.
        A threshold decision can stop before precision is reached. If both
        precision tolerances are supplied, both must hold for a precision stop.
    """
    validate_surgery_execution(plan)
    _check_expected(expected, plan["logical_qubits"])
    _validate_budget(max_shots, batch_shots, seed, confidence)
    if target_error is not None and (
        type(target_error) not in (int, float) or not 0 <= target_error < 1
    ):
        raise ValueError("invalid target_error")
    for name, value in (
        ("absolute_precision", absolute_precision),
        ("relative_precision", relative_precision),
    ):
        if value is not None and (
            type(value) not in (int, float) or not 0 < value <= 1
        ):
            raise ValueError(f"invalid {name}")
    if (
        absolute_precision is None
        and relative_precision is None
        and target_error is None
    ):
        absolute_precision = 0.01
    if vm_options.keys() & {"mode", "shots", "events", "faults", "trace"}:
        raise ValueError("sampling controls VM mode, shots and instruction replay")

    def run(*, shots: int, seed: int) -> _Row:
        return run_surgery_vm(
            plan,
            mode="hybrid",
            shots=shots,
            seed=seed,
            noise=noise,
            matching_backend=matching_backend,
            **vm_options,
        )

    summary = _sample(
        run,
        expected=expected,
        seed=seed,
        batch_shots=batch_shots,
        max_shots=max_shots,
        confidence=confidence,
        choices=1,
        target_error=target_error,
        absolute_precision=absolute_precision,
        relative_precision=relative_precision,
    )
    return dict(
        summary,
        expected=expected,
        confidence=confidence,
        seed=seed,
        noise=noise,
        distance=plan["distance"],
        matching_backend=matching_backend,
        vm_options=vm_options,
        batch_shots=batch_shots,
        max_shots=max_shots,
        absolute_precision=absolute_precision,
        relative_precision=relative_precision,
        target_error=target_error,
    )
