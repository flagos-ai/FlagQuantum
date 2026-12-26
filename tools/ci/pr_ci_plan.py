"""Select PR validation; unknown paths and incomplete diffs use the full graph."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import TypedDict
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
DAILY_CPU_SCHEDULE = "23 18 * * 0,2-6"
WEEKLY_SCHEDULE = "23 18 * * 1"
FOCUSED_JOB = "pr-focused-tests"
FOCUSED_SHARDS = 5
# The locked coverage environment already includes CPU, JAX, Cirq, Braket,
# PennyLane, plotting and QEC dependencies. These paths need other extras.
FOCUSED_ONLINE_PATHS = (
    "azure",
    "cudaq",
    "openfermion",
    "qiskit",
    "quafu",
    "quark",
    "triton",
    "test_algorithm_examples.py",
)

# Reserve 22 jobs for GPU dispatch including all six attempts, two for
# OpenFermion and one for the installed-wheel smoke workflow.
PR_TOTAL_JOB_LIMIT = 50
PR_CI_JOB_LIMIT = PR_TOTAL_JOB_LIMIT - 25
PR_MATRIX_SIZES = {
    "distributed-cpu-shard": 8,
    "graphviz-render": 6,
    "native-fermion": 2,
    "qiskit-compat": 2,
    FOCUSED_JOB: FOCUSED_SHARDS,
}
DAILY_CPU_JOBS = {
    "prepare-source",
    "quality",
    "quality-style",
    "quality-provenance",
    "quality-evidence-origins",
    "cpu-core-3-12-tests",
    "cpu-runtime",
    "cpu-core-3-12",
    "distributed-cpu-shard",
    "distributed-cpu",
    "native-fermion",
    "package",
    "package-installed",
    "package-qec-installed",
}
EXECUTION_TESTS = (
    "tests/api_contract/test_execution_plan_semantics.py",
    "tests/api_contract/test_simulation_routes.py",
    "tests/integration/test_simulation_route_examples.py",
)
DOMAIN_TESTS = {
    "algorithms": ("tests/test_algorithms.py", "tests/test_algorithm_examples.py"),
    "compiler": (
        "tests/test_openqasm_compiler.py",
        "tests/integration/test_compiler_optimize_golden_path.py",
        "tests/integration/test_target_aware_compilation_golden_path.py",
    ),
    "compute": (*EXECUTION_TESTS, "tests/unit/test_platform_runtime.py"),
    "core": ("tests/test_native_circuit.py", *EXECUTION_TESTS),
    "drawer": ("tests/test_drawer_ir.py",),
    "ecosystem": ("tests/test_third_party_target.py",),
    "experimental": ("tests/unit/test_experimental_capability_docs.py",),
    "qec": ("tests/qec/test_decoder_registry.py", "tests/qec/test_memory_circuit.py"),
    "runtime": (*EXECUTION_TESTS, "tests/test_local_fast_path.py"),
    "simulation": (
        *EXECUTION_TESTS,
        "tests/test_gradient_api.py",
        "tests/test_noise.py",
    ),
    "synth": ("tests/integration/test_compiler_synthesis_golden_path.py",),
    "twin": ("tests/test_twin.py", "tests/test_twin_candidate.py"),
}


FocusedShard = TypedDict(
    "FocusedShard",
    {"shard": int, "hosted-bucket": int, "files": list[str], "locked": bool},
)


def expanded_jobs() -> set[str]:
    """Keep the existing regression matrix for full validation."""
    return workflow_jobs() - {FOCUSED_JOB}


def is_test_file(path: str) -> bool:
    """Match concrete pytest files, including deleted and renamed inputs."""
    name = Path(path).name
    return (
        path.startswith("tests/") and name.startswith("test_") and name.endswith(".py")
    )


WORKFLOW_TESTS = {
    "tests/integration/test_workflow_contract.py",
    "tests/integration/test_circuit_pauli.py",
    "tests/integration/test_sparse_runtime.py",
    "tests/integration/test_unified_runtime.py",
    "tests/integration/test_placement_gate.py",
    "tests/integration/test_vqe_workflow.py",
    "tests/integration/test_logical_vqe.py",
    "tests/integration/test_twin_routing.py",
    "tests/qec/test_adaptive_parity.py",
}
WORKFLOW_PATHS = (
    WORKFLOW_TESTS
    | {
        "flagquantum/runtime/" + name + ".py"
        for name in (
            "unified",
            "workflow",
            "_placement_policy",
            "_memory_policy",
            "_sparse_memory",
            "_sparse_cache",
            "_sparse_balance",
            "_workflow_training",
        )
    }
    | {
        "flagquantum/experimental/workflows.py",
        "flagquantum/qec/execution/circuit_pauli.py",
        "flagquantum/qec/execution/logical_vqe.py",
        "flagquantum/qec/decoders/surface.py",
        "flagquantum/qec/decoders/_ai/pauli_pairs.py",
        "flagquantum/qec/decoders/_ai/joint_osd.py",
        "flagquantum/qec/decoders/csrc/sparse_osd.cpp",
        "flagquantum/qec/decoders/_ai/adaptive_parity.py",
        "examples/training/unified_runtime.py",
        "examples/training/_placement_probe.py",
        "examples/training/placement_gate.py",
        "examples/training/placement_benchmark.py",
        "examples/training/_probe_history.py",
        "examples/training/scheduled_runtime.py",
        "examples/training/_unified_args.py",
        "examples/qec/sparse_decode.py",
        "examples/qec/sparse_batch_sweep.py",
        "examples/qec/sparse_scaling.py",
        "tests/distributed/test_unified_runtime.py",
    }
)


def focused_matrix(paths: list[str]) -> dict[str, list[FocusedShard]]:
    """Balance affected CPU test files by the committed pytest duration hints."""
    files = {"tests/smoke/test_smoke_baseline.py"}
    manifest_path = os.environ.get("FQ_CI_PLAN_TREE_MANIFEST")
    manifest_paths: set[str] | None = None
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text())
        expected_commit = os.environ.get("GITHUB_SHA")
        if (
            not isinstance(manifest, dict)
            or manifest.get("commit") != expected_commit
            or not isinstance(manifest.get("paths"), list)
            or any(not isinstance(path, str) for path in manifest["paths"])
        ):
            raise ValueError("CI plan tree manifest does not match this commit")
        manifest_paths = set(manifest["paths"])

    def committed_file(path: str) -> bool:
        if manifest_paths is not None:
            return path in manifest_paths
        return (ROOT / path).is_file()

    if WORKFLOW_PATHS.intersection(paths):
        files.update(WORKFLOW_TESTS)
    for path in paths:
        if is_test_file(path) and not path.startswith(
            ("tests/gpu/", "tests/distributed/", "tests/reference/")
        ):
            if committed_file(path):
                files.add(path)
        if path.startswith(("benchmarks/", "tests/benchmark_contract/")):
            files.update(EXECUTION_TESTS)
        parts = path.split("/")
        if len(parts) >= 3 and parts[0] in {"flagquantum", "examples"}:
            files.update(DOMAIN_TESTS.get(parts[1], ()))
            source = Path(path)
            if parts[0] == "flagquantum" and source.suffix == ".py":
                for directory in (
                    "tests",
                    "tests/unit",
                    "tests/integration",
                    "tests/api_contract",
                ):
                    candidate = f"{directory}/test_{source.stem}.py"
                    if committed_file(candidate):
                        files.add(candidate)

    timing = json.loads((ROOT / "contracts/pytest-duration-hints.json").read_text())
    weights: defaultdict[str, float] = defaultdict(float)
    for node, seconds in timing["durations"].items():
        weights[node.split("::", 1)[0]] += seconds
    shards: list[list[str]] = [[] for _ in range(min(len(files), FOCUSED_SHARDS))]
    loads = [0.0] * len(shards)
    for path in sorted(files, key=lambda name: (-max(weights[name], 30), name)):
        index = min(range(len(shards)), key=loads.__getitem__)
        shards[index].append(path)
        loads[index] += max(weights[path], 30)
    return {
        "include": [
            {
                "shard": index + 1,
                "hosted-bucket": index,
                "files": files,
                "locked": not any(
                    extra in path.lower()
                    for path in files
                    for extra in FOCUSED_ONLINE_PATHS
                ),
            }
            for index, files in enumerate(shards)
        ]
    }


def workflow_jobs() -> set[str]:
    """Read the authoritative job names without importing workflow dependencies."""
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    return set(
        re.findall(r"^  ([a-z][a-z0-9-]*):$", text.split("jobs:\n", 1)[1], re.M)
    ) - {"plan", "pre-commit", "ci-complete"}


def select_jobs(paths: list[str], *, full: bool = False) -> set[str]:
    """Keep core tests and add checks for changed consumers and shared boundaries."""
    all_jobs = expanded_jobs()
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
    # These boundaries affect unrelated domains and retain the complete graph.
    if any(
        p.startswith(("flagquantum/core/ir/", "tests/reference/"))
        or p == "flagquantum/compiler/__init__.py"
        or (p.startswith("flagquantum/") and p.split("/")[1] not in DOMAIN_TESTS)
        or p == "tests/conftest.py"
        or p.startswith("tests/")
        and not is_test_file(p)
        for p in code
    ):
        return all_jobs
    jobs = {
        "prepare-source",
        "quality",
        "quality-style",
        "quality-provenance",
        "quality-evidence-origins",
        "package",
    }
    jobs.add(FOCUSED_JOB)
    if any(
        p in WORKFLOW_PATHS
        or "distributed" in p
        or p == "flagquantum/runtime/execution_plan_contract.py"
        or p.startswith(("benchmarks/", "tests/benchmark_contract/"))
        for p in code
    ):
        jobs |= {"distributed-cpu-shard", "distributed-cpu"}
    sdk_names = (
        "jax",
        "azure",
        "triton",
        "qiskit",
        "cirq",
        "braket",
        "cudaq",
        "pennylane",
    )
    ecosystem_boundary = any(
        p.startswith("flagquantum/ecosystem/")
        and not any(sdk in p.lower() for sdk in sdk_names)
        for p in code
    )
    for sdk in sdk_names:
        if ecosystem_boundary or any(sdk in p.lower() for p in code):
            jobs.add(sdk + "-optional")
            if sdk == "qiskit":
                jobs.add("qiskit-compat")
    if any("fermion" in p or "chemistry" in p for p in code):
        jobs.add("native-fermion")
    if WORKFLOW_PATHS.intersection(code) or any("qec" in p for p in code):
        jobs.add("package-qec-installed")
    if any(any(word in p for word in ("ftqc", "qualtran", "synth")) for p in code):
        jobs |= {"ftqc-reference-plan", "ftqc-reference"}
    if any("drawer" in p or p.endswith(".ipynb") for p in code):
        jobs |= {"ftqc-reference-plan", "graphviz-render", "browser-tests"}
    # Reference jobs fan out across the full frozen corpus. Promote a plan
    # that needs that corpus or otherwise exceeds the ordinary budget.
    count = 3 + sum(PR_MATRIX_SIZES.get(job, 1) for job in jobs)
    if "ftqc-reference" in jobs or count > PR_CI_JOB_LIMIT:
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
                word in p.lower()
                for word in (
                    "cuda",
                    "gpu",
                    "triton",
                    "distributed",
                    "flagos",
                    "ascend",
                    "accelerator",
                )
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
    schedule = None
    if os.environ["GITHUB_EVENT_NAME"] == "schedule":
        schedule = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())[
            "schedule"
        ]
        if schedule not in {DAILY_CPU_SCHEDULE, WEEKLY_SCHEDULE}:
            raise ValueError(f"Unrecognized CI schedule: {schedule}")
    daily = schedule == DAILY_CPU_SCHEDULE
    jobs = DAILY_CPU_JOBS if daily else select_jobs(paths, full=full)
    full = jobs == expanded_jobs()
    matrix = focused_matrix(paths) if FOCUSED_JOB in jobs else {"include": []}
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"jobs={json.dumps(sorted(jobs))}\nfull={str(full).lower()}\n")
        output.write(f"focused-matrix={json.dumps(matrix)}\n")
    if not full and not daily:
        count = 3 + sum(
            (
                len(matrix["include"])
                if job == FOCUSED_JOB
                else PR_MATRIX_SIZES.get(job, 1)
            )
            for job in jobs
        )
        print(f"Planned CI jobs: {count}/{PR_CI_JOB_LIMIT} before companion workflows")
    print(f"Selected {len(jobs)} job categories (full={full}): {sorted(jobs)}")


if __name__ == "__main__":
    main()
