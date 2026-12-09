"""Select PR validation; unknown paths and incomplete diffs use the full graph."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]


def workflow_jobs() -> set[str]:
    """Read the authoritative job names without importing workflow dependencies."""
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    return set(
        re.findall(r"^  ([a-z][a-z0-9-]*):$", text.split("jobs:\n", 1)[1], re.M)
    ) - {"plan", "pre-commit", "ci-complete"}


def select_jobs(paths: list[str], *, full: bool = False) -> set[str]:
    """Keep core tests and add checks for changed consumers and shared boundaries."""
    all_jobs = workflow_jobs()
    if full or not paths:
        return all_jobs

    # Only prose is exempt: notebooks, scripts and generated evidence remain code.
    def prose(path: str) -> bool:
        return (
            path != "AGENTS.md"
            and (path.startswith("docs/") or "/" not in path)
            and path.endswith((".md", ".rst"))
        )

    code = [p for p in paths if not prose(p)]
    if not code:
        return {"quality-style", "prepare-source"}
    if any(
        not p.startswith(("flagquantum/", "tests/", "examples/", "benchmarks/"))
        for p in code
    ):
        return all_jobs
    jobs = {
        "prepare-source",
        "quality",
        "quality-style",
        "quality-provenance",
        "quality-evidence-origins",
        "cpu-core-3-12-tests",
        "package",
        "package-installed",
    }
    shared = any(
        p.startswith(
            (
                "flagquantum/core/",
                "flagquantum/compiler/",
                "flagquantum/runtime/",
                "flagquantum/simulation/",
            )
        )
        or p in {"flagquantum/__init__.py", "flagquantum/_api.py", "tests/conftest.py"}
        for p in code
    )
    runtime = shared or any(
        p.startswith(("flagquantum/", "tests/integration/", "examples/", "benchmarks/"))
        for p in code
    )
    if runtime:
        jobs |= {"cpu-runtime", "cpu-core-3-12"}
    if shared or any("distributed" in p or p.startswith("benchmarks/") for p in code):
        jobs |= {"distributed-cpu-shard", "distributed-cpu"}
    for sdk in (
        "jax",
        "azure",
        "triton",
        "qiskit",
        "cirq",
        "braket",
        "cudaq",
        "pennylane",
    ):
        if shared or any(sdk in p.lower() for p in code):
            jobs.add(sdk + "-optional")
            if sdk == "qiskit":
                jobs.add("qiskit-compat")
    if shared or any("fermion" in p or "chemistry" in p for p in code):
        jobs.add("native-fermion")
    if shared or any("qec" in p for p in code):
        jobs.add("package-qec-installed")
    if shared or any(
        any(word in p for word in ("ftqc", "qualtran", "synth")) for p in code
    ):
        jobs |= {"ftqc-reference-plan", "ftqc-reference"}
    if shared or any("drawer" in p or p.endswith(".ipynb") for p in code):
        jobs |= {"ftqc-reference-plan", "graphviz-render", "browser-tests"}
    # Unclassified tests can exercise any consumer; do not guess their ownership.
    if any(
        p.startswith("tests/")
        and not any(
            word in p
            for word in (
                "unit/",
                "smoke/",
                "integration/",
                "distributed",
                "jax",
                "azure",
                "triton",
                "qiskit",
                "cirq",
                "braket",
                "cudaq",
                "pennylane",
                "fermion",
                "qec",
                "ftqc",
                "drawer",
                "qualtran",
                "synth",
            )
        )
        for p in code
    ):
        return all_jobs
    return jobs


def changed_paths(event: dict) -> list[str]:
    """Read all PR files, including old rename paths; refuse truncated results."""
    pr = event["pull_request"]
    expected = pr["changed_files"]
    if not 0 < expected <= 3000:
        raise ValueError("PR file list is empty or exceeds the API limit")
    base_url = (
        f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}"
        f"/pulls/{pr['number']}"
    )

    def read_api(url: str):
        request = Request(
            url,
            headers={
                "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
                "Accept": "application/vnd.github+json",
            },
        )
        with urlopen(request, timeout=15) as response:
            return json.load(response)

    def check_revision() -> None:
        current = read_api(base_url)
        if any(current[side]["sha"] != pr[side]["sha"] for side in ("base", "head")):
            raise ValueError("PR revision changed while planning CI")
        if current["changed_files"] != expected:
            raise ValueError("PR scope changed while planning CI")

    check_revision()
    paths: list[str] = []
    received = 0
    for page in range(1, (expected + 99) // 100 + 1):
        files = read_api(f"{base_url}/files?per_page=100&page={page}")
        received += len(files)
        for entry in files:
            paths.append(entry["filename"])
            if previous := entry.get("previous_filename"):
                paths.append(previous)
    if received != expected:
        raise ValueError("PR file list changed or is incomplete")
    check_revision()
    return paths


def main() -> None:
    """Publish a complete selection or conservatively select full validation."""
    full = os.environ["GITHUB_EVENT_NAME"] != "pull_request"
    paths: list[str] = []
    if not full:
        try:
            paths = changed_paths(
                json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Cannot establish complete PR scope; selecting full CI: {error}")
            full = True
    jobs = select_jobs(paths, full=full)
    full = jobs == workflow_jobs()
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"jobs={json.dumps(sorted(jobs))}\nfull={str(full).lower()}\n")
    print(f"Selected {len(jobs)} job categories (full={full}): {sorted(jobs)}")


if __name__ == "__main__":
    main()
