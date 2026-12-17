"""Sample factory supply independently of data histories."""

from typing import Any

import numpy as np

from flagquantum.qec._surgery.execution.feedback import _distill
from flagquantum.qec.resources.error_model import SurfaceCodeScheme


def _sample_factory(
    plan: dict[str, Any], shots: int, seed: int, noise: float, pooled: bool = False
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    levels = plan["factory_levels"]
    if levels and (len(levels) > 1 or pooled):
        from flagquantum.qec._surgery.execution.pipeline import _sample_pipeline

        return _sample_pipeline(plan, shots, seed, noise, pooled)
    report: dict[str, Any] = dict(
        noise=noise,
        completed_shots=shots,
        aborted_shots=0,
        supply_blocked_cycles=plan["supply_blocked_cycles"],
        attempts=0,
        retries=0,
        rejections=0,
        faulty_deliveries=0,
        storage_faults=0,
        stored_state_cycles=0,
    )
    if not plan["magic_states"]:
        return report, {}
    level = levels[0]
    d, limit = level["distance"], level["attempt_limit"]
    _, acceptance, rho, _, _ = _distill(d, noise)
    # Twirling in the A basis turns an accepted state into A or Z|A>.
    error = float(
        np.clip(0.5 - (complex(rho[0, 1]) * np.exp(1j * np.pi / 4)).real, 0, 1)
    )
    if noise == 0:
        error = 0.0
    rate = SurfaceCodeScheme.gidney_fowler().logical_error_rate(d, noise)
    report.update(
        distance=d,
        attempt_limit=limit,
        acceptance=acceptance,
        accepted_z_error=error,
        storage_z_per_cycle=rate,
        abort_probability=float(
            -np.expm1(plan["magic_states"] * np.log1p(-((1 - acceptance) ** limit)))
        ),
    )
    rng = np.random.default_rng([seed, 1501])
    complete = np.ones(shots, dtype=bool)
    errors = {}
    for op in plan["operations"]:
        if op["gate"] != "t":
            continue
        # Each reserved lane runs even when another lane exhausts its budget.
        draws = rng.geometric(acceptance, size=shots)
        used = np.minimum(draws, limit)
        accepted = draws <= limit
        complete &= accepted
        report["attempts"] += int(used.sum())
        report["retries"] += int(used.sum()) - shots
        report["rejections"] += int(used.sum()) - int(accepted.sum())
        ready = op["batch"] * level["period"] + used * level["latency_cycles"]
        age = np.where(accepted, op["start"] - ready, 0)
        if np.any(age < 0):
            raise ValueError("factory output arrives after its reserved slot")
        report["stored_state_cycles"] += int(age.sum())
        parity = (1 - np.power(1 - 2 * rate, age)) / 2
        storage = rng.random(shots) < parity
        fault = accepted & ((rng.random(shots) < error) ^ storage)
        report["storage_faults"] += int(storage.sum())
        report["faulty_deliveries"] += int(fault.sum())
        errors[op["index"]] = fault
    report["completed_shots"] = int(complete.sum())
    report["aborted_shots"] = shots - report["completed_shots"]
    return report, {i: bits[complete].astype(np.uint8) for i, bits in errors.items()}
