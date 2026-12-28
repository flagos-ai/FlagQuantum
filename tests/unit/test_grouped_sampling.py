"""Budget accounting, within-group covariance and basis rotation checks."""

import pytest

import flagquantum as fq
from flagquantum.algorithms.grouped_sampling import sample_groups

pytestmark = pytest.mark.unit


def test_correlated_terms_with_constants_and_repeated_indices():
    pair = fq.Circuit(3).h(2).cx(2, 0)
    z = fq.Z(0) - fq.Z(2)
    op = z + z + 3 * fq.I() + (fq.Z(0) @ fq.Z(2)) + (fq.X(0) @ fq.X(2))
    (result,) = sample_groups(pair, op, shots=101, seed=4)
    assert result.mean == 5
    assert result.standard_error == 0
    assert result.production_shots == (51, 50)
    assert sample_groups(pair, fq.Y(0) @ fq.Y(2), shots=10, seed=9)[0].mean == -1


def test_independent_segments_include_pilot_draws():
    c = fq.Circuit(1)
    op = fq.Z(0) + fq.X(0)
    result = sample_groups(c, op, shots=[100, 1000], seed=9, pilot_per_group=12)
    assert result == sample_groups(c, op, shots=[100, 1000], seed=9, pilot_per_group=12)
    assert [x.shots for x in result] == [100, 1000]
    for item in result:
        assert item.production_shots[0] == 2
        assert abs(item.mean - 1) < 4 * item.standard_error


def test_no_shots_for_identity():
    (estimate,) = sample_groups(fq.Circuit(1), 2 * fq.I(), shots=10, seed=42)
    assert estimate.mean == 2 and estimate.shots == 0


def test_preflight_entire_vector(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("executed before validating all segments")

    monkeypatch.setattr(fq, "run", forbidden)
    with pytest.raises(ValueError, match="insufficient"):
        sample_groups(
            fq.Circuit(1), fq.Z(0) + fq.X(0), shots=(100, 7), seed=5, pilot_per_group=2
        )


def test_mixed_axes_use_the_original_qubit_numbers():
    c = fq.Circuit(3).x(2).h(0)
    op = fq.X(0) - fq.Z(2) + 2 * (fq.Z(2) @ fq.X(0))
    (result,) = sample_groups(c, op, shots=31, seed=2)
    assert result.mean == 0
    assert result.standard_error == 0


def test_fixed_seed_ensemble_tracks_the_analytic_mean():
    import math
    import statistics

    c = fq.Circuit(1).ry(0, 0.43)
    means = [
        sample_groups(c, fq.X(0) + fq.Z(0), shots=256, seed=100 * i)[0].mean
        for i in range(30)
    ]
    exact = math.sin(0.43) + math.cos(0.43)
    assert abs(statistics.mean(means) - exact) < 4 * statistics.stdev(
        means
    ) / math.sqrt(len(means))


def test_plain_circuit_with_mid_measurement_is_dynamic() -> None:
    with pytest.raises(ValueError, match="static"):
        sample_groups(fq.Circuit(1).measure(0), fq.Z(0), shots=10, seed=4)
