"""CI reporting must preserve failures and missing measurements."""

import pytest

from tools.ci.ci_run_metrics import summarize

pytestmark = pytest.mark.unit


def test_pages_preserve_failures_and_missing_queue_measurements() -> None:
    result = summarize(
        [
            {
                "jobs": [
                    {
                        "name": "test",
                        "status": "completed",
                        "conclusion": "failure",
                        "started_at": "2026-12-10T00:00:00Z",
                        "completed_at": "2026-12-10T00:01:30Z",
                    }
                ]
            },
            {
                "jobs": [
                    {
                        "name": "pending",
                        "status": "queued",
                        "conclusion": None,
                        "started_at": None,
                        "completed_at": None,
                    }
                ]
            },
        ]
    )
    assert result["jobs"] == 2
    assert result["conclusions"] == {"failure": 1, "queued": 1}
    assert result["completed_job_seconds"] == 90
    assert result["slowest_jobs"] == [{"name": "test", "seconds": 90}]
    assert result["queue_seconds"] is None


def test_inverted_timestamps_are_reported_without_negative_durations() -> None:
    result = summarize(
        [
            {
                "jobs": [
                    {
                        "name": "test",
                        "started_at": "2026-12-10T00:01:00Z",
                        "completed_at": "2026-12-10T00:00:00Z",
                    }
                ]
            }
        ]
    )
    assert result["invalid_timestamps"] == ["test"]
    assert result["completed_job_seconds"] == 0
