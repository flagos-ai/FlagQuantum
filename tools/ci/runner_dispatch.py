"""Dispatch bounded FlagCICD attempts without waiting on a missing runner forever."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

_GPU_WORKER_JOBS = {
    "cuda": "Single-GPU execution attempt",
    "cuda-pair": "Two-GPU execution attempt",
}

# These budgets start when the preceding stage has finished. In particular the
# CPU source producer's queue and artifact upload cannot consume GPU queue time.
_GPU_GATE_TIMEOUTS = {
    "source-preparation": 1200,
    "gpu-runner-queue": 180,
    "gpu-setup": 600,
    "scientific-execution": 2400,
}
_GPU_GATE_PHASES = tuple(_GPU_GATE_TIMEOUTS)


def request(path: str, payload: dict[str, object] | None = None) -> object:
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(
        f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        data=data,
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
        },
    )
    with urlopen(req, timeout=30) as response:
        body = response.read()
    return json.loads(body) if body else {}


def numerical_failure(jobs: list[dict[str, object]]) -> bool:
    """A failed scientific step is terminal, even if another pool might pass."""
    return any(
        step.get("name") == "Execute scientific tests"
        and step.get("conclusion") == "failure"
        for job in jobs
        for step in job.get("steps", [])
    )


def scientific_execution_started(
    jobs: list[dict[str, object]], names: set[str]
) -> bool:
    """A skipped step after failed device admission never executed science."""
    return any(
        step.get("name") in names
        and step.get("status") in {"in_progress", "completed"}
        and step.get("conclusion") != "skipped"
        for job in jobs
        for step in job.get("steps", [])
    )


def gpu_gate_phase(
    jobs: list[dict[str, object]], lane: str, scientific_started: bool
) -> str:
    """Identify the furthest stage reached by the selected GPU worker."""
    if scientific_started:
        return "scientific-execution"
    if any(
        job.get("name") == _GPU_WORKER_JOBS[lane] and job.get("runner_name")
        for job in jobs
    ):
        return "gpu-setup"
    if any(
        job.get("name") == "prepare-source"
        and job.get("status") == "completed"
        and job.get("conclusion") == "success"
        for job in jobs
    ):
        return "gpu-runner-queue"
    return "source-preparation"


def attempt(
    pool: str, lane: str, shard: int, count: int, *, gpu_gate: bool = False
) -> dict[str, object]:
    cpu = (
        {f"flagcicd-r300-cpu{i:02d}" for i in range(1, 17)}
        | {
            "flagquantum-cpu-build-a",
            "flagquantum-cpu-build-b",
        }
        | {f"flagquantum-cpu-pr-{letter}" for letter in "abcdefgh"}
    )
    gpu = {
        "cuda": {"flagquantum-cuda-1gpu", "flagquantum-cuda-1gpu-b"},
        "cuda-pair": {"flagquantum-cuda-2gpu", "flagquantum-cuda-2gpu-b"},
    }
    gate_pools = {"flagquantum-a100-pair", "a800-171", "a800-172"}
    allowed = gate_pools if gpu_gate else (cpu if lane == "cpu" else gpu[lane])
    if pool not in allowed:
        raise ValueError(f"Pool is not approved for {lane}: {pool}")
    if not re.fullmatch(r"[a-f0-9]{40}", os.environ["GITHUB_SHA"]):
        raise ValueError("Expected an exact source commit")
    ticket = str(uuid.uuid4())
    workflow = (
        "actions/workflows/local-gpu.yml"
        if gpu_gate
        else "actions/workflows/flagcicd-qualification.yml"
    )
    inputs = (
        {
            "worker": lane,
            "pool": json.dumps(
                ["self-hosted", "linux", "gpu", "flagquantum-local", pool]
            ),
            "ticket": ticket,
            "revision": os.environ["GITHUB_SHA"],
        }
        if gpu_gate
        else {
            "mode": "worker",
            "pool": pool,
            "lane": lane,
            "ticket": ticket,
            "shard": str(shard),
            "count": str(count),
            "revision": os.environ["GITHUB_SHA"],
        }
    )
    title = f"GPU {lane} {ticket}" if gpu_gate else f"FlagCICD worker {ticket}"
    scientific_names = (
        {"One-GPU local behavior", "Required two-GPU correctness and lifecycle gate"}
        if gpu_gate
        else {"Execute scientific tests"}
    )
    started = time.monotonic()
    request(
        f"{workflow}/dispatches",
        {
            "ref": os.environ.get("FQ_DISPATCH_REF", os.environ["GITHUB_REF_NAME"]),
            "inputs": inputs,
        },
    )
    run_id = None
    while time.monotonic() - started < 120:
        runs = request(f"{workflow}/runs?event=workflow_dispatch&per_page=100")
        for run in runs["workflow_runs"]:
            if run["display_title"] == title:
                run_id = run["id"]
                break
        if run_id is not None:
            break
        time.sleep(10)
    if run_id is None:
        # An unobserved dispatch may still run: do not submit a duplicate attempt.
        raise RuntimeError(
            f"Dispatched {ticket}, but its run was not observable within 120s"
        )
    base = f"actions/runs/{run_id}"
    phase = _GPU_GATE_PHASES[0]
    phase_started = started
    while True:
        run = request(base)
        jobs = request(f"{base}/jobs?per_page=100")["jobs"]
        scientific_started = scientific_execution_started(jobs, scientific_names)
        now = time.monotonic()
        elapsed = now - started
        active_steps = [
            str(step.get("name"))
            for job in jobs
            for step in job.get("steps", [])
            if step.get("status") == "in_progress"
        ]
        if gpu_gate:
            observed = gpu_gate_phase(jobs, lane, scientific_started)
            # An incomplete API snapshot cannot reset an already-started clock.
            if _GPU_GATE_PHASES.index(observed) > _GPU_GATE_PHASES.index(phase):
                phase = observed
                phase_started = now
            scientific_started = phase == "scientific-execution"
            phase_elapsed = now - phase_started
            timed_out = phase_elapsed > _GPU_GATE_TIMEOUTS[phase]
            progress = f"phase={phase} phase_elapsed={phase_elapsed:.0f}s"
            if active_steps:
                progress += f" step={', '.join(active_steps)}"
        else:
            preparation_started = any(
                step.get("name")
                in {
                    "Clear stale sparse checkout settings",
                    "Allocate an isolated source area for this job",
                    *scientific_names,
                }
                and step.get("status") in {"in_progress", "completed"}
                for job in jobs
                for step in job.get("steps", [])
            )
            timed_out = (not preparation_started and elapsed > 420) or elapsed > 2400
            progress = f"phase={', '.join(active_steps) or 'queued'}"
        print(
            f"{pool}: {run['html_url']} status={run['status']} "
            f"attempt_elapsed={elapsed:.0f}s {progress}",
            flush=True,
        )
        if run["status"] == "completed":
            success = run["conclusion"] == "success" and any(
                step.get("name") in scientific_names
                and step.get("conclusion") == "success"
                for job in jobs
                for step in job.get("steps", [])
            )
            return {
                "pool": pool,
                "url": run["html_url"],
                "success": success,
                "terminal": numerical_failure(jobs)
                or (scientific_started and run["conclusion"] != "success"),
                "conclusion": run["conclusion"],
            }
        if timed_out:
            request(f"{base}/cancel", {})
            for _ in range(12):
                if request(base)["status"] == "completed":
                    break
                time.sleep(5)
            else:
                raise RuntimeError(
                    f"Cancellation unconfirmed for {run_id}; refusing overlapping retry"
                )
            return {
                "pool": pool,
                "url": run["html_url"],
                "success": False,
                "terminal": scientific_started,
                "conclusion": f"{phase}-deadline" if gpu_gate else "deadline",
            }
        time.sleep(15)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--gpu-gate", choices=("cuda", "cuda-pair"))
    parser.add_argument("--pools", nargs="+", default=[])
    parser.add_argument("--lane", choices=("cpu", "cuda", "cuda-pair"), default="cpu")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if args.gpu_gate:
        pools = ["flagquantum-a100-pair", "a800-171", "a800-172"]
        return run_lane(pools, args.gpu_gate, 0, 1, gpu_gate=True)
    if args.campaign:
        jobs = [
            (
                [
                    f"flagquantum-cpu-pr-{'abcdefgh'[i % 8]}",
                    f"flagcicd-r300-cpu{i % 16 + 1:02d}",
                ],
                "cpu",
                i,
                24,
            )
            for i in range(24)
        ]
        if not args.cpu_only:
            jobs.extend(
                [
                    (
                        ["flagquantum-cuda-1gpu", "flagquantum-cuda-1gpu-b"],
                        "cuda",
                        0,
                        1,
                    ),
                    (
                        ["flagquantum-cuda-2gpu", "flagquantum-cuda-2gpu-b"],
                        "cuda-pair",
                        0,
                        1,
                    ),
                ]
            )
        with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
            futures = [executor.submit(run_lane, *job) for job in jobs]
            codes = [future.result() for future in futures]
        return int(any(codes))
    if not args.pools or not 0 <= args.shard < args.count or len(args.pools) > 2:
        parser.error("Require valid shard coordinates and at most two attempts")
    return run_lane(args.pools, args.lane, args.shard, args.count)


def run_lane(
    pools: list[str], lane: str, shard: int, count: int, *, gpu_gate: bool = False
) -> int:
    results = []
    try:
        for pool in pools:
            result = (
                attempt(pool, lane, shard, count, gpu_gate=True)
                if gpu_gate
                else attempt(pool, lane, shard, count)
            )
            results.append(result)
            if result["success"]:
                return 0
            if result["terminal"]:
                return 1
        return 1
    finally:
        Path(f"runner-attempts-{lane}-{shard}.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a") as output:
                for result in results:
                    output.write(
                        f"- {result['pool']}: {result['conclusion']} — {result['url']}\n"
                    )


if __name__ == "__main__":
    raise SystemExit(main())
