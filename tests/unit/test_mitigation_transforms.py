"""Compose calibration inversion and extrapolation in reverse stage order."""

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.error_mitigation.readout import plan_readout_mitigation
from flagquantum.algorithms.mitigation_transforms import (
    correct_readout,
    fold_extrapolation,
)
from flagquantum.algorithms.transforms import transform
from flagquantum.core.noise import NoiseModel, ReadoutError, ReadoutRule

pytestmark = pytest.mark.unit


def test_extrapolates_realized_lengths_after_correcting_each_leaf():
    model = NoiseModel(
        readout_rules=[ReadoutRule((0,), ReadoutError(((0.9, 0.1), (0.2, 0.8))))]
    )
    calibration = plan_readout_mitigation(model, n_qubits=1)
    batch = transform(
        fq.Circuit(1).x(0), fold_extrapolation([1, 2]), correct_readout(calibration)
    )
    assert batch.stage_counts == ((1,), (1, 3), (1, 3))
    # True probabilities [0.1*s,1-0.1*s] observed through asymmetric readout.
    corrected = batch.combine(
        [
            (1, torch.tensor([0.41, 0.59], dtype=torch.float64)),
            (0, torch.tensor([0.27, 0.73], dtype=torch.float64)),
        ]
    )
    torch.testing.assert_close(corrected, torch.tensor([0.0, 1.0], dtype=torch.float64))
    assert calibration.sampling_overhead > 1 and calibration.identity


def test_ideal_signals_survive_folding():
    c = fq.Circuit(2, dtype="complex128").h(0).cx(0, 1)
    batch = transform(c, fold_extrapolation([1, 3, 5]))

    def probs(job):
        return fq.run(job, outputs=fq.probabilities()).probabilities

    torch.testing.assert_close(
        batch.combine(enumerate(map(probs, batch.circuits))), probs(c)
    )


def test_invalid_plans_fail_before_running():
    c = fq.Circuit(1).x(0)
    with pytest.raises(ValueError, match="duplicate"):
        transform(c, fold_extrapolation([2, 3]))
    with pytest.raises(ValueError, match="width"):
        transform(
            c,
            correct_readout(
                plan_readout_mitigation(
                    NoiseModel(
                        readout_rules=[
                            ReadoutRule((0,), ReadoutError(((0.9, 0.1), (0.2, 0.8))))
                        ]
                    ),
                    n_qubits=2,
                )
            ),
        )
