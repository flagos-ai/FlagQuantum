"""Select PR validation; unknown paths and incomplete diffs use the full graph."""

from __future__ import annotations

import argparse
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
    ecosystem_boundary = any(
        p.startswith(
            ("flagquantum/core/", "flagquantum/compiler/", "flagquantum/ecosystem/")
        )
        or p in {"flagquantum/__init__.py", "flagquantum/_api.py", "tests/conftest.py"}
        for p in code
    )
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
        if ecosystem_boundary or any(sdk in p.lower() for p in code):
            jobs.add(sdk + "-optional")
            if sdk == "qiskit":
                jobs.add("qiskit-compat")
    if shared or any("fermion" in p or "chemistry" in p for p in code):
        jobs.add("native-fermion")
    if shared or any("qec" in p for p in code):
        jobs.add("package-qec-installed")
    reference_boundary = any(
        p.startswith(("flagquantum/core/", "flagquantum/compiler/"))
        or p in {"flagquantum/__init__.py", "flagquantum/_api.py", "tests/conftest.py"}
        for p in code
    )
    if reference_boundary or any(
        any(word in p for word in ("ftqc", "qualtran", "synth")) for p in code
    ):
        jobs |= {"ftqc-reference-plan", "ftqc-reference"}
    if reference_boundary or any("drawer" in p or p.endswith(".ipynb") for p in code):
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


def select_gpu(paths: list[str]) -> bool:
    """Run hardware regressions for accelerator paths and shared execution contracts."""
    if not paths:
        return True
    return any(
        p.startswith(
            (
                "flagquantum/core/",
                "flagquantum/compiler/",
                "flagquantum/runtime/",
                "flagquantum/simulation/",
                "flagquantum/compute/",
                "tests/distributed/",
                "tests/benchmark_contract/",
                "docker/ci/",
                ".github/actions/",
                "tools/ci/",
                "config/",
                "contracts/",
            )
        )
        or p
        in {
            "pyproject.toml",
            "setup.py",
            "tests/conftest.py",
            "flagquantum/__init__.py",
            "flagquantum/_api.py",
            "flagquantum/circuit.py",
            "flagquantum/gradients.py",
            "flagquantum/training.py",
            "flagquantum/dynamic.py",
            ".github/workflows/local-gpu.yml",
            ".github/workflows/ci.yml",
        }
        or (
            p.startswith(("flagquantum/", "tests/", "benchmarks/"))
            and any(
                word in p.lower() for word in ("cuda", "gpu", "triton", "distributed")
            )
        )
        for p in paths
    )


def main() -> None:
    """Publish a complete selection or conservatively select full validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    full = os.environ["GITHUB_EVENT_NAME"] != "pull_request"
    paths: list[str] = []
    labels: set[str] = set()
    if not full:
        try:
            event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
            labels = {
                label["name"] for label in event["pull_request"].get("labels", [])
            }
            full = "ci:run-full-test-suite" in labels
            if not full and not (args.gpu and "gpu" in labels):
                paths = changed_paths(event)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Cannot establish complete PR scope; selecting full CI: {error}")
            full = True
    if args.gpu:
        selected = full or "gpu" in labels or select_gpu(paths)
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            output.write(f"gpu={str(selected).lower()}\n")
        print(f"GPU validation selected: {selected}")
        return
    jobs = select_jobs(paths, full=full)
    full = jobs == workflow_jobs()
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"jobs={json.dumps(sorted(jobs))}\nfull={str(full).lower()}\n")
    print(f"Selected {len(jobs)} job categories (full={full}): {sorted(jobs)}")


if __name__ == "__main__":
    main()
