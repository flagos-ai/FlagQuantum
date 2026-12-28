"""Offline reuse of randomized records and the local inverse measurement map."""

import math
import statistics

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.classical_shadows import ClassicalShadow, classical_shadow

pytestmark = pytest.mark.unit


def test_exact_records_and_repeated_terms():
    shadow = ClassicalShadow(
        (2,),
        torch.tensor([[0], [1], [2]], dtype=torch.uint8),
        torch.tensor([[0], [1], [0]], dtype=torch.uint8),
    )
    assert shadow.estimate(fq.X(2)) == pytest.approx((1.0, 1.0))
    assert shadow.estimate(fq.Y(2)) == pytest.approx((-1.0, 1.0))
    assert shadow.estimate(fq.Z(2) - fq.Z(2) + 2 * fq.I()) == (2.0, 0.0)
    with pytest.raises(ValueError, match="not measured"):
        shadow.estimate(fq.Z(1))


def test_reversed_order_and_offline_reuse(monkeypatch):
    c = fq.Circuit(3).x(2).h(0)
    first = classical_shadow(c, [2, 0], shots=3000, seed=25)
    second = classical_shadow(c, [2, 0], shots=3000, seed=25)
    assert torch.equal(first.bases, second.bases) and torch.equal(
        first.bits, second.bits
    )

    def forbidden(*args, **kwargs):
        pytest.fail("offline estimation executed a circuit")

    monkeypatch.setattr(fq, "run", forbidden)
    for op, expected in [(fq.Z(2), -1), (fq.X(0), 1), (fq.Z(2) @ fq.X(0), -1)]:
        mean, error = first.estimate(op)
        assert abs(mean - expected) < 4 * error


def test_bell_ensemble():
    c = fq.Circuit(2).h(0).cx(0, 1)
    records = [classical_shadow(c, [0, 1], shots=600, seed=i * 31) for i in range(30)]
    for op, expected in [
        (fq.X(0) @ fq.X(1), 1),
        (fq.Z(0) @ fq.Z(1), 1),
        (fq.Y(0) @ fq.Y(1), -1),
        (fq.Z(0), 0),
    ]:
        means = [record.estimate(op)[0] for record in records]
        assert abs(statistics.mean(means) - expected) < 4 * statistics.stdev(
            means
        ) / math.sqrt(len(means))


@pytest.mark.parametrize("selection", [[], [True], [0, 0], [2]])
def test_invalid_selection(selection):
    with pytest.raises(ValueError, match="distinct"):
        classical_shadow(fq.Circuit(2), selection, shots=10, seed=1)
