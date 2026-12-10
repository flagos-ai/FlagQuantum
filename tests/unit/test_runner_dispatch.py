"""A spare pool must not turn a numerical regression into a passing run."""

from pathlib import Path

import pytest

from tools.ci import runner_dispatch as dispatch

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("terminal,expected,calls", [(False, 0, 2), (True, 1, 1)])
def test_failover_preserves_scientific_failures(
    monkeypatch, tmp_path: Path, terminal: bool, expected: int, calls: int
) -> None:
    monkeypatch.chdir(tmp_path)
    attempted = []

    def attempt(pool: str, lane: str, shard: int, count: int) -> dict[str, object]:
        attempted.append(pool)
        return {
            "pool": pool,
            "url": "https://example.test/run",
            "success": pool == "backup",
            "terminal": terminal,
            "conclusion": "failure" if pool == "primary" else "success",
        }

    monkeypatch.setattr(dispatch, "attempt", attempt)
    assert dispatch.run_lane(["primary", "backup"], "cpu", 0, 8) == expected
    assert len(attempted) == calls
    assert (tmp_path / "runner-attempts-cpu-0.json").is_file()


def test_assertion_step_is_terminal() -> None:
    assert dispatch.numerical_failure(
        [{"steps": [{"name": "Execute scientific tests", "conclusion": "failure"}]}]
    )
    assert not dispatch.numerical_failure(
        [{"steps": [{"name": "Set up job", "conclusion": "failure"}]}]
    )
