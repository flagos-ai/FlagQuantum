"""Cross-check preserved component separators against the direct SDK path."""

import pytest

from flagquantum.errors import CapabilityError

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.unit


CorrelatedMatcher = pytest.importorskip(
    "flagquantum.qec.adapters._correlated"
).CorrelatedMatcher

stim = pytest.importorskip("stim")
pm = pytest.importorskip("pymatching")


def test_distinct_predictions_and_replay() -> None:
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.03,
        before_measure_flip_probability=0.03,
    )
    dem = c.detector_error_model(decompose_errors=True)
    x = c.compile_detector_sampler(seed=78).sample(shots=2048)
    results = []
    for mode in (True, False):
        adapter = CorrelatedMatcher(str(dem), correlated=mode)
        oracle = pm.Matching.from_detector_error_model(dem, enable_correlations=mode)
        expected = oracle.decode_batch(x, enable_correlations=mode)
        actual = adapter.decode_batch(x)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(adapter.decode_batch(x[::2]), expected[::2])
        assert actual.dtype == np.bool_
        assert adapter.decode_batch(x[:0]).shape == (0, 1)
        results.append(actual)
    assert np.any(results[0] != results[1])


def test_refuse_lost_hyperedge() -> None:
    with pytest.raises(CapabilityError, match="decompose"):
        CorrelatedMatcher("error(0.01) D0 D1 D2 L0")


@pytest.mark.parametrize(
    "bad", [np.zeros(1, bool), np.zeros((1, 2), bool), np.ones((1, 1), int)]
)
def test_reject_invalid_shots(bad: np.ndarray) -> None:
    adapter = CorrelatedMatcher("error(0.1) D0 L0")
    with pytest.raises(ValueError, match="boolean"):
        adapter.decode_batch(bad)
