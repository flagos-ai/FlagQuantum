"""Project calibrated population errors onto a Z-memory experiment."""

from __future__ import annotations

import math

import torch

from flagquantum.core.noise import CorrelatedReadoutError, NoiseModel
from flagquantum.core.operators.channels import thermal_relaxation_channel
from flagquantum.errors import ValidationError
from flagquantum.qec.codes import RepetitionCode, RotatedSurfaceCode
from flagquantum.qec.dem.construction import _check_rate_order
from flagquantum.qec.noise import PhenomenologicalNoise


def memory_noise(
    model: NoiseModel,
    code: RepetitionCode | RotatedSurfaceCode,
    *,
    round_seconds: float,
) -> PhenomenologicalNoise:
    """Use the mean of both population transitions as an independent X rate.

    The two computational basis inputs are equally weighted. Check readout is
    symmetrized in the same way. Gate errors, phase errors, terminal data
    readout and correlations are outside this phenomenological model.
    """
    if (
        isinstance(round_seconds, bool)
        or not math.isfinite(round_seconds)
        or round_seconds <= 0
    ):
        raise ValidationError("round_seconds must be finite and positive")
    if not isinstance(code, (RepetitionCode, RotatedSurfaceCode)):
        raise ValidationError("Choose a repetition or rotated surface code")
    profile = model.device_profile
    width = code.num_data_qubits + code.num_ancilla_qubits
    if profile is None or {q.wire for q in profile.qubits} != set(range(width)):
        raise ValidationError(
            "Twin calibration must cover exactly the data and check wires"
        )
    duration = (
        round_seconds * {"s": 1, "ms": 1e3, "us": 1e6, "ns": 1e9}[profile.time_unit]
    )
    data = []
    for wire in code.data_qubits:
        q = profile.calibration_for(wire)
        channel = thermal_relaxation_channel(
            q.t1,
            q.t2,
            duration,
            excited_population=q.excited_population,
            dtype=torch.complex128,
            device="cpu",
        )
        rate = (
            sum(
                float(k[0, 1].abs().square() + k[1, 0].abs().square())
                for k in channel.kraus
            )
            / 2
        )
        data.append(rate)
    readout = {}
    for rule in model.readout_rules:
        if isinstance(rule.error, CorrelatedReadoutError):
            raise ValidationError(
                "Correlated readout cannot be projected onto independent checks"
            )
        matrix = rule.error.probabilities
        for wire in rule.wires:
            readout[wire] = (matrix[0][1] + matrix[1][0]) / 2
    checks = code.checks
    measurement = [0.0] * len(checks)
    for check, row in zip(checks, _check_rate_order(checks), strict=True):
        if check.ancilla_qubit not in readout:
            raise ValidationError(
                f"Missing readout calibration for check wire {check.ancilla_qubit}"
            )
        measurement[row] = readout[check.ancilla_qubit]
    if any(not 0 <= p < 0.5 for p in (*data, *measurement)):
        raise ValidationError("Each projected error rate must be below 0.5")
    return PhenomenologicalNoise(
        data_flip_per_qubit=tuple(data), measurement_flip_per_check=tuple(measurement)
    )
