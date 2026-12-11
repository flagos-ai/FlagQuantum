"""A spare pool must not turn a numerical regression into a passing run."""

import sys
from collections import Counter
from pathlib import Path

import pytest

from tools.ci import runner_dispatch as dispatch

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "status,conclusion,expected",
    [
        ("completed", "skipped", False),
        ("completed", "failure", True),
        ("in_progress", None, True),
        ("pending", None, False),
    ],
)
def test_skipped_science_after_resource_failure_can_switch_pool(
    status, conclusion, expected
):
    jobs = [
        {
            "steps": [
                {
                    "name": "One-GPU local behavior",
                    "status": status,
                    "conclusion": conclusion,
                }
            ]
        }
    ]
    assert (
        dispatch.scientific_execution_started(jobs, {"One-GPU local behavior"})
        is expected
    )


def test_cpu_campaign_fills_new_pools_without_exceeding_capacity(monkeypatch) -> None:
    scheduled = []

    def run_lane(pools: list[str], lane: str, shard: int, count: int) -> int:
        scheduled.append((pools, lane, shard, count))
        return 0

    monkeypatch.setattr(dispatch, "run_lane", run_lane)
    monkeypatch.setattr(sys, "argv", ["runner_dispatch", "--campaign", "--cpu-only"])
    assert dispatch.main() == 0
    assert sorted(shard for _, _, shard, _ in scheduled) == list(range(24))
    assert {count for _, _, _, count in scheduled} == {24}
    assert {lane for _, lane, _, _ in scheduled} == {"cpu"}
    primary = Counter(pools[0] for pools, _, _, _ in scheduled)
    spare = Counter(pools[1] for pools, _, _, _ in scheduled)
    assert len(primary) == 8 and max(primary.values()) == 3
    assert len(spare) == 16 and max(spare.values()) == 2
    assert all(pools[0] != pools[1] for pools, _, _, _ in scheduled)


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


def test_gpu_gate_switches_hosts_only_before_scientific_execution(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    attempted = []

    def attempt(pool, lane, shard, count, *, gpu_gate=False):
        assert gpu_gate
        attempted.append(pool)
        return {
            "pool": pool,
            "url": "https://example.test/run",
            "success": pool == "a800-171",
            "terminal": False,
            "conclusion": "success" if pool == "a800-171" else "failure",
        }

    monkeypatch.setattr(dispatch, "attempt", attempt)
    assert (
        dispatch.run_lane(
            ["flagquantum-a100", "a800-171", "a800-172"], "cuda", 0, 1, gpu_gate=True
        )
        == 0
    )
    assert attempted == ["flagquantum-a100", "a800-171"]


def test_queue_deadline_resets_when_runner_starts() -> None:
    from datetime import datetime, timezone

    from tools.ci.runner_queue_guard import stalled_jobs

    job = {
        "id": 1,
        "name": "gpu",
        "status": "queued",
        "labels": ["self-hosted", "gpu"],
        "created_at": "2026-12-10T00:00:00Z",
    }
    now = datetime(2026, 12, 10, 0, 16, tzinfo=timezone.utc)
    assert stalled_jobs([job], now, 900) == ["gpu"]
    job["status"] = "in_progress"
    assert stalled_jobs([job], now, 900) == []


def _gpu_attempt(monkeypatch, lane, snapshots):
    """Drive a dispatched GPU run with a fake monotonic clock and API snapshots."""
    now = 0
    jobs = []
    cancelled = []
    polls = iter(snapshots)
    base = "actions/runs/42"

    def request(path, payload=None):
        nonlocal now, jobs
        if path.endswith("/dispatches"):
            title = f"GPU {lane} {payload['inputs']['ticket']}"
            titles.append(title)
            return {}
        if path.endswith("?event=workflow_dispatch&per_page=100"):
            return {"workflow_runs": [{"display_title": titles[0], "id": 42}]}
        if path == f"{base}/cancel":
            cancelled.append(now)
            return {}
        if path == f"{base}/jobs?per_page=100":
            return {"jobs": jobs}
        if path == base:
            if cancelled:
                return {"status": "completed", "conclusion": "cancelled"}
            now, jobs, conclusion = next(polls)
            return {
                "status": "completed" if conclusion else "queued",
                "conclusion": conclusion,
                "html_url": "https://example.test/42",
            }
        pytest.fail(f"Unexpected request: {path}")

    titles = []
    monkeypatch.setenv("GITHUB_REF_NAME", "feature")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setattr(dispatch, "request", request)
    monkeypatch.setattr(dispatch.time, "monotonic", lambda: now)
    monkeypatch.setattr(dispatch.time, "sleep", lambda _: None)
    result = dispatch.attempt("flagquantum-a100-pair", lane, 0, 1, gpu_gate=True)
    return result, cancelled


@pytest.mark.parametrize(
    "lane,worker_name,science_step",
    [
        ("cuda", "Single-GPU execution attempt", "One-GPU local behavior"),
        (
            "cuda-pair",
            "Two-GPU execution attempt",
            "Required two-GPU correctness and lifecycle gate",
        ),
    ],
)
def test_gpu_queue_and_setup_get_full_budgets_after_slow_source(
    monkeypatch, capsys, lane, worker_name, science_step
):
    source_ready = {
        "name": "prepare-source",
        "status": "completed",
        "conclusion": "success",
        "steps": [],
    }
    runner_assigned = {"name": worker_name, "runner_name": "a100", "steps": []}
    science_completed = {
        **runner_assigned,
        "steps": [
            {"name": science_step, "status": "completed", "conclusion": "success"}
        ],
    }
    result, cancelled = _gpu_attempt(
        monkeypatch,
        lane,
        [
            (188, [{"name": "prepare-source", "status": "queued", "steps": []}], None),
            (900, [source_ready], None),
            (1070, [source_ready], None),
            (1075, [source_ready, runner_assigned], None),
            (1650, [source_ready, runner_assigned], None),
            (1660, [source_ready, science_completed], "success"),
        ],
    )
    assert result["success"]
    assert not cancelled
    output = capsys.readouterr().out
    assert "phase=source-preparation phase_elapsed=188s" in output
    assert "phase=gpu-runner-queue phase_elapsed=170s" in output
    assert "phase=gpu-setup phase_elapsed=575s" in output


def test_missing_gpu_runner_times_out_after_source_is_ready(monkeypatch):
    source_ready = {
        "name": "prepare-source",
        "status": "completed",
        "conclusion": "success",
        "steps": [],
    }
    result, cancelled = _gpu_attempt(
        monkeypatch,
        "cuda",
        [
            (300, [], None),
            (320, [source_ready], None),
            (480, [], None),
            (501, [source_ready], None),
        ],
    )
    assert cancelled == [501]
    assert result["conclusion"] == "gpu-runner-queue-deadline"
    assert result["terminal"] is False


def test_blocked_source_preparation_has_its_own_deadline(monkeypatch):
    result, cancelled = _gpu_attempt(
        monkeypatch, "cuda", [(188, [], None), (1201, [], None)]
    )
    assert cancelled == [1201]
    assert result["conclusion"] == "source-preparation-deadline"
    assert result["terminal"] is False
