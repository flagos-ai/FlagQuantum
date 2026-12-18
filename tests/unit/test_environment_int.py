from __future__ import annotations

import pytest

from flagquantum.runtime._env import env_int, first_env_int, optional_env_int

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", [None, "", "   "])
def test_integer_environment_treats_blank_values_as_missing(
    value: str | None,
) -> None:
    assert optional_env_int("FQ_TEST_INT", env={"FQ_TEST_INT": value}) is None
    assert env_int("FQ_TEST_INT", 7, env={"FQ_TEST_INT": value}) == 7


def test_integer_environment_parses_values_and_isolates_explicit_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_TEST_INT", "9")

    assert env_int("FQ_TEST_INT", 1) == 9
    assert env_int("FQ_TEST_INT", 1, env={}) == 1
    assert optional_env_int("FQ_TEST_INT", env={}) is None
    assert env_int("FQ_TEST_INT", 1, env={"FQ_TEST_INT": " 4 "}) == 4


def test_integer_environment_preserves_zero() -> None:
    assert optional_env_int("FQ_TEST_INT", env={"FQ_TEST_INT": "0"}) == 0
    assert env_int("FQ_TEST_INT", 7, env={"FQ_TEST_INT": "0"}) == 0


def test_integer_environment_rejects_invalid_values_with_variable_name() -> None:
    with pytest.raises(ValueError, match="FQ_TEST_INT") as caught:
        env_int("FQ_TEST_INT", env={"FQ_TEST_INT": "not-an-int"})

    assert isinstance(caught.value.__cause__, ValueError)


def test_first_integer_environment_uses_priority_and_valid_zero() -> None:
    env = {"PRIMARY": "  ", "SECONDARY": "0", "TERTIARY": "9"}

    assert first_env_int("PRIMARY", "SECONDARY", "TERTIARY", env=env) == 0
    assert first_env_int("MISSING", default=5, env={}) == 5
    assert first_env_int("SECONDARY", env={}) is None


def test_first_integer_environment_does_not_hide_invalid_priority_value() -> None:
    env = {"PRIMARY": "invalid", "SECONDARY": "4"}

    with pytest.raises(ValueError, match="PRIMARY"):
        first_env_int("PRIMARY", "SECONDARY", env=env)
