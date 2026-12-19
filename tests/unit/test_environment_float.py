from __future__ import annotations

import pytest

from flagquantum.runtime._env import env_positive_float

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", [None, "", "   "])
def test_positive_float_environment_treats_blank_values_as_missing(
    value: str | None,
) -> None:
    assert env_positive_float("FQ_TEST_FLOAT", 2.5, env={"FQ_TEST_FLOAT": value}) == 2.5


def test_positive_float_environment_parses_values_and_isolates_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_TEST_FLOAT", "3.25")

    assert env_positive_float("FQ_TEST_FLOAT", 1.0) == 3.25
    assert env_positive_float("FQ_TEST_FLOAT", 1.0, env={}) == 1.0
    assert (
        env_positive_float("FQ_TEST_FLOAT", 1.0, env={"FQ_TEST_FLOAT": " 0.125 "})
        == 0.125
    )


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "Infinity", "-inf", "1e309"])
def test_positive_float_environment_rejects_non_finite_values_with_variable_name(
    value: str,
) -> None:
    with pytest.raises(ValueError, match="FQ_TEST_FLOAT must be positive and finite"):
        env_positive_float("FQ_TEST_FLOAT", 1.0, env={"FQ_TEST_FLOAT": value})


@pytest.mark.parametrize("value", ["0", "-0.0", "-1", "-1e-9"])
def test_positive_float_environment_rejects_non_positive_values_with_variable_name(
    value: str,
) -> None:
    with pytest.raises(ValueError, match="FQ_TEST_FLOAT must be positive and finite"):
        env_positive_float("FQ_TEST_FLOAT", 1.0, env={"FQ_TEST_FLOAT": value})


@pytest.mark.parametrize("default", [0.0, -1.0, float("nan"), float("inf")])
def test_positive_float_environment_rejects_invalid_default(default: float) -> None:
    with pytest.raises(ValueError, match="FQ_TEST_FLOAT must be positive and finite"):
        env_positive_float("FQ_TEST_FLOAT", default, env={})


def test_positive_float_environment_rejects_unparseable_values_with_cause() -> None:
    with pytest.raises(ValueError, match="FQ_TEST_FLOAT") as caught:
        env_positive_float("FQ_TEST_FLOAT", 1.0, env={"FQ_TEST_FLOAT": "not-a-float"})

    assert "must be positive and finite" in str(caught.value)
    assert isinstance(caught.value.__cause__, ValueError)
