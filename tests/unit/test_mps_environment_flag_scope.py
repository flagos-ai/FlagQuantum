"""Keep MPS environment flags stable within one execution call."""

from __future__ import annotations

import pytest

from flagquantum.simulation.kernels.dispatch import (
    _opt_in_environment_flag,
    _scope_environment_flags,
    _scope_environment_flags_for_call,
)

pytestmark = pytest.mark.unit


def test_environment_flag_cache_is_scoped_to_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "FQ_TEST_SCOPED_ENVIRONMENT_FLAG"
    monkeypatch.delenv(name, raising=False)

    @_scope_environment_flags_for_call
    def read_twice() -> tuple[bool, bool]:
        first = _opt_in_environment_flag(name)
        monkeypatch.setenv(name, "1")
        return first, _opt_in_environment_flag(name)

    assert read_twice() == (False, False)
    assert _opt_in_environment_flag(name)


def test_nested_environment_scope_reuses_the_outer_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "FQ_TEST_NESTED_ENVIRONMENT_FLAG"
    monkeypatch.delenv(name, raising=False)

    with _scope_environment_flags():
        assert not _opt_in_environment_flag(name)
        monkeypatch.setenv(name, "1")
        with _scope_environment_flags():
            assert not _opt_in_environment_flag(name)
        assert not _opt_in_environment_flag(name)
    assert _opt_in_environment_flag(name)


def test_environment_flag_cache_distinguishes_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "FQ_TEST_DEFAULTED_ENVIRONMENT_FLAG"
    monkeypatch.delenv(name, raising=False)

    with _scope_environment_flags():
        assert _opt_in_environment_flag(name, "1")
        assert not _opt_in_environment_flag(name, "0")
