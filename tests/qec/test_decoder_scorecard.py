"""Guard the shot denominator and observable semantics of the scorecard."""

import pytest

np = pytest.importorskip("numpy")

from examples.qec.decoder_scorecard import failures  # noqa: E402

pytestmark = pytest.mark.unit


def test_shot_failures() -> None:
    truth = np.array([[1, 0], [1, 1], [0, 1]], dtype=bool)
    pred = np.array([[0, 1], [1, 1], [0, 0]], dtype=bool)
    assert failures(pred, truth).tolist() == [True, False, True]


@pytest.mark.parametrize("shape", [(2,), (0, 1), (1, 0), (2, 2)])
def test_reject_incompatible_cases(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="matching nonempty"):
        failures(np.zeros(shape, dtype=bool), np.zeros((2, 1), dtype=bool))
