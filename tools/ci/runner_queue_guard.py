"""Enforce self-hosted admission deadlines independently of blocked CI runs."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from urllib.request import Request, urlopen


def stalled_jobs(
    jobs: list[dict[str, object]], now: datetime, deadline: float
) -> list[str]:
    """Only ready jobs waiting for a self-hosted runner use the queue deadline."""
    stalled = []
    for job in jobs:
        labels = job.get("labels", [])
        owned = any(
            label == "self-hosted"
            or str(label).startswith(("flagquantum-", "flagcicd-"))
            for label in labels
        )
        if not owned or job["status"] != "queued":
            continue
        created = datetime.fromisoformat(str(job["created_at"]).replace("Z", "+00:00"))
        if (now - created).total_seconds() >= deadline:
            stalled.append(str(job["name"]))
    return stalled


def request(path: str, cancel: bool = False) -> object:
    base = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}"
    req = Request(
        f"{base}/{path}",
        data=b"{}" if cancel else None,
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
        },
    )
    with urlopen(req, timeout=20) as response:
        body = response.read()
    return json.loads(body) if body else {}


def main() -> int:
    # A separate scheduled job cannot be held behind the affected run's job graph.
    # GitHub schedules can be delayed; this is a backstop, not a precise timer.
    for workflow in ("ci.yml", "local-gpu.yml", "flagcicd-qualification.yml"):
        runs = request(
            f"actions/workflows/{workflow}/runs?status=in_progress&per_page=20"
        )["workflow_runs"]
        for run in runs:
            jobs = []
            for page in range(1, 7):
                batch = request(
                    f"actions/runs/{run['id']}/jobs?per_page=100&page={page}"
                )["jobs"]
                jobs.extend(batch)
                if len(batch) < 100:
                    break
            else:
                raise RuntimeError("Job inventory exceeds the guarded page budget")
            stalled = stalled_jobs(jobs, datetime.now(timezone.utc), 900)
            if stalled:
                message = f"{run['html_url']}: admission exceeded 15 minutes: {', '.join(stalled)}"
                print(f"::error::{message}", flush=True)
                with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as output:
                    output.write(message + "\n")
                request(f"actions/runs/{run['id']}/cancel", cancel=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
