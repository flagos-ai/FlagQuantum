"""Summarize paginated GitHub jobs without inventing queue measurements."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def summarize(pages: list[dict[str, object]]) -> dict[str, object]:
    """Measure completed jobs and preserve failures and missing timestamps."""
    jobs: list[dict[str, object]] = []
    for page in pages:
        entries = page.get("jobs")
        if not isinstance(entries, list) or not all(
            isinstance(x, dict) for x in entries
        ):
            raise ValueError("Expected GitHub jobs API pages")
        jobs.extend(entries)
    counts: Counter[str] = Counter()
    durations: list[tuple[float, str]] = []
    invalid_timestamps: list[str] = []
    for job in jobs:
        counts[str(job.get("conclusion") or job.get("status"))] += 1
        start, end = job.get("started_at"), job.get("completed_at")
        if isinstance(start, str) and isinstance(end, str):
            seconds = (
                datetime.fromisoformat(end.replace("Z", "+00:00"))
                - datetime.fromisoformat(start.replace("Z", "+00:00"))
            ).total_seconds()
            if seconds < 0:
                invalid_timestamps.append(str(job["name"]))
                continue
            durations.append((seconds, str(job["name"])))
    return {
        "jobs": len(jobs),
        "invalid_timestamps": invalid_timestamps,
        "conclusions": dict(counts),
        "completed_job_seconds": sum(seconds for seconds, _ in durations),
        "slowest_jobs": [
            {"name": name, "seconds": seconds}
            for seconds, name in sorted(durations, reverse=True)[:20]
        ],
        "queue_seconds": None,
        "queue_note": "Job enqueue timestamps are unavailable; workflow age includes dependency and concurrency waits.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.jobs.read_text())
    pages = payload if isinstance(payload, list) else [payload]
    if not all(isinstance(page, dict) for page in pages):
        parser.error("Expected a jobs API object or a list of pages")
    print(json.dumps(summarize(pages), indent=2))


if __name__ == "__main__":
    main()
