"""Budget preflight and uncertainty propagation for independent shifts."""

import math
import statistics

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.sampled_gradient import plan_sampled_jacobian

pytestmark = pytest.mark.unit


def _jobs(theta):
    return [
        (fq.Circuit(1).ry(0, theta + s * math.pi / 2), torch.tensor([s / 2]))
        for s in (1, -1)
    ]


@pytest.mark.parametrize("angle", [0.32, 0.87, 2.13])
def test_estimator_tracks_analytic_derivative(angle):
    plan = plan_sampled_jacobian(_jobs(angle), [fq.Z(0), fq.X(0)], shots=601)
    estimates = [plan.evaluate(seed=13 * i) for i in range(30)]
    for index, target in enumerate((-math.sin(angle), math.cos(angle))):
        values = [e.value[index, 0].item() for e in estimates]
        assert abs(statistics.mean(values) - target) < 4 * statistics.stdev(
            values
        ) / math.sqrt(30)
    assert sum(r.shots for row in estimates[0].records for r in row) == 601
    assert plan.executions == 4
    expected = math.hypot(*(row[0].standard_error / 2 for row in estimates[0].records))
    assert estimates[0].standard_error[0, 0].item() == pytest.approx(expected)


def test_two_parameters_two_bases_and_no_early_submission(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("dispatch during planning")

    monkeypatch.setattr(fq, "run", forbidden)
    jobs = [(c, w * axis) for axis in torch.eye(2) for c, w in _jobs(0.1)]
    op = fq.Z(0) + fq.X(0)
    plan = plan_sampled_jacobian(jobs, [op], shots=101)
    assert plan.executions == 8 and plan.shots == 101
    with pytest.raises(ValueError, match="16 shots"):
        plan_sampled_jacobian(jobs, [op], shots=15)
