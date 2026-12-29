"""Repository-wide capacity policy for GitHub-hosted runners."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"

HOSTED_BULK_BUCKETS = (0, 1, 2, 3, 6, 7)
SHARED_BUCKETS = frozenset(f"flagquantum-gh-{slot}" for slot in range(8))
PR_FAST_BUCKETS = {
    "ci.yml:prepare-source": "flagquantum-gh-pr-source",
    "ci.yml:pre-commit": "flagquantum-gh-pr-hygiene",
}
PR_QUALITY_SLOTS = {
    "ci.yml:quality": 0,
    "ci.yml:quality-style": 1,
    "ci.yml:quality-provenance": 2,
    "ci.yml:quality-evidence-origins": 3,
}
PR_QUALITY_BUCKETS = frozenset(
    f"flagquantum-gh-pr-quality-{slot}" for slot in PR_QUALITY_SLOTS.values()
)
# Dispatch controllers must not hold a bulk bucket while waiting for children.
CONTROL_GROUPS = {
    "flagcicd-qualification.yml:controller": "flagquantum-capacity-validation",
    "local-gpu.yml:plan": "flagquantum-gpu-plan-${{ github.run_id }}",
    "local-gpu.yml:prepare-source": "flagquantum-gpu-source-${{ github.run_id }}",
}
GPU_CONTROLLERS = frozenset(
    {"local-gpu.yml:dispatch-single", "local-gpu.yml:dispatch-pair"}
)
TRUSTED_CPU_ROUTE = "${{ (needs.prepare-source.outputs.cpu-runner == 'self-hosted') && 'flagquantum-cpu-general' || 'ubuntu-latest' }}"
BW_CPU_ROUTE = "${{ (needs.prepare-source.outputs.cpu-runner == 'self-hosted') && 'flagquantum-bw1100-cpu' || 'ubuntu-latest' }}"
A800_CPU_ROUTE = '${{ fromJSON((needs.prepare-source.outputs.cpu-runner == \'self-hosted\') && \'["self-hosted","linux","x64","flagquantum-cpu","flagquantum-a800-cpu"]\' || \'["ubuntu-latest"]\') }}'
BOUNDED_PYTEST_ADDOPTS = "-n 16 --dist=worksteal --durations=50"

_MATRIX_REFERENCE = re.compile(r"\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}")


def _document(workflow: str) -> dict[str, object]:
    document = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    assert isinstance(document, dict), f"{workflow}: not a workflow document"
    return document


def _github_hosted_jobs(workflow: str) -> dict[str, dict[str, object]]:
    """Every job of the workflow that asks GitHub for a runner."""

    jobs = _document(workflow).get("jobs")
    assert isinstance(jobs, dict), f"{workflow}: no jobs mapping"
    found: dict[str, dict[str, object]] = {}
    for name, job in jobs.items():
        assert isinstance(job, dict), f"{workflow}:{name}: not a job mapping"
        runner = job.get("runs-on")
        if isinstance(runner, str) and (
            re.search(r"\b(?:ubuntu|macos|windows)-", runner)
            or runner == "${{ matrix.os }}"
        ):
            found[name] = job
    return found


def _groups(job: dict[str, object]) -> set[str]:
    """Resolve the hosted group for every declared matrix value."""
    concurrency = job.get("concurrency")
    if not isinstance(concurrency, dict):
        return set()
    group = concurrency.get("group")
    if not isinstance(group, str):
        return set()
    if (
        group
        == "${{ (github.event_name == 'pull_request' && needs.plan.outputs.full != 'true') && 'flagquantum-gh-5' || 'flagquantum-gh-4' }}"
    ):
        return {"flagquantum-gh-4", "flagquantum-gh-5"}
    quality = re.fullmatch(
        r"\$\{\{ \(github\.event_name == 'pull_request' && needs\.plan\.outputs\.full"
        r" == 'false'\) && '(flagquantum-gh-pr-quality-[0-3])' \|\| '(flagquantum-gh-[0-3])' \}\}",
        group,
    )
    if quality:
        return set(quality.groups())
    fast = re.fullmatch(
        r"\$\{\{ \(github\.event_name == 'pull_request' && needs\.plan\.outputs\.full"
        r" == 'false'\) && '(flagquantum-gh-pr-(?:source|hygiene))' \|\| '(flagquantum-gh-5)' \}\}",
        group,
    )
    if fast:
        return set(fast.groups())
    # Evaluate the hosted fallback of both trusted-pool selectors. Their CPU
    # arms have independent groups and do not consume hosted capacity.
    group = re.sub(
        r"\$\{\{ \((?:github\.event_name (?:!= 'pull_request' \|\||== 'pull_request' &&) "
        r"github\.event\.pull_request\.head\.repo\.full_name == github\.repository"
        r"|(?:matrix\.locked && )?needs\.prepare-source\.outputs\.cpu-runner == 'self-hosted')\) "
        r"&& format\('(?:a100-cpu|self-hosted)-\{0\}-[a-z0-9-]+-\{1\}', "
        r"github\.run_id, (?:strategy\.job-index \|\| 0|matrix\.shard)\) \|\| 'gh' \}\}",
        "gh",
        group,
    )
    reference = _MATRIX_REFERENCE.search(group)
    if reference is None:
        return {group}
    strategy = job.get("strategy")
    matrix = strategy.get("matrix") if isinstance(strategy, dict) else None
    if matrix == "${{ fromJSON(needs.coverage-plan.outputs.matrix) }}":
        matrix = {
            "include": [
                {
                    "shard": i,
                    "hosted-bucket": HOSTED_BULK_BUCKETS[i % len(HOSTED_BULK_BUCKETS)],
                }
                for i in range(256)
            ]
        }
    if matrix == "${{ fromJSON(needs.plan.outputs.focused-matrix) }}":
        from tools.ci.pr_ci_plan import FOCUSED_SHARDS

        matrix = {"include": [{"hosted-bucket": i} for i in range(FOCUSED_SHARDS)]}
    assert isinstance(matrix, dict), f"{group}: job declares no matrix"
    values = matrix.get(reference.group(1))
    if values is None and isinstance(matrix.get("include"), list):
        values = [row[reference.group(1)] for row in matrix["include"]]
    assert isinstance(
        values, list
    ), f"{group}: matrix {reference.group(1)} is not a list"
    return {_MATRIX_REFERENCE.sub(str(value), group) for value in values}


def _bucketed_jobs() -> dict[str, dict[str, object]]:
    found: dict[str, dict[str, object]] = {}
    for workflow in sorted(
        path.name for path in WORKFLOWS.iterdir() if path.suffix in {".yml", ".yaml"}
    ):
        for name, job in _github_hosted_jobs(workflow).items():
            found[f"{workflow}:{name}"] = job
    return found


def _steps(workflow: str, job_name: str) -> list[dict[str, object]]:
    job = _document(workflow)["jobs"][job_name]
    steps = job.get("steps")
    assert isinstance(steps, list), f"{workflow}:{job_name}: no steps"
    assert all(isinstance(step, dict) for step in steps)
    return steps


def _normalized_route(route: object) -> str:
    return " ".join(str(route).split()).replace("( ", "(").replace(" )", ")")


def test_the_scan_finds_the_github_hosted_jobs_it_is_meant_to_police() -> None:
    # A policy scan that finds nothing passes every rule below while checking
    # nothing, so the discovery itself is asserted.
    found = set(_bucketed_jobs())

    assert {
        "ci.yml:quality",
        "ci.yml:cpu-core-3-12",
        "ci.yml:coverage",
        "ci.yml:package",
        "pre-commit.yaml:pre-commit",
        "main-smoke.yml:installed-wheel-smoke",
        "cd.yml:build-wheels",
        "publish-dev-container.yml:publish",
    } <= found


def test_every_github_hosted_job_joins_a_bucket() -> None:
    offenders: list[str] = []
    for key, job in sorted(_bucketed_jobs().items()):
        if key in CONTROL_GROUPS:
            assert job["concurrency"] == {
                "group": CONTROL_GROUPS[key],
                "queue": "max",
            }
            assert job["timeout-minutes"] <= 95
            continue
        if key in GPU_CONTROLLERS:
            assert "concurrency" not in job
            assert job["timeout-minutes"] == 95
            assert job["needs"] == "prepare-source"
            assert job["runs-on"] == (
                "${{ (github.event_name != 'pull_request' || "
                "github.event.pull_request.head.repo.full_name == github.repository) "
                "&& 'flagquantum-a100-cpu' || 'ubuntu-latest' }}"
            )
            continue
        if key == "ci.yml:plan":
            assert "concurrency" not in job
            assert job["timeout-minutes"] <= 15
            continue
        if key == "ci.yml:ci-complete":
            assert "concurrency" not in job
            assert job["timeout-minutes"] <= 5
            continue
        groups = _groups(job)
        if not groups:
            offenders.append(f"{key} declares no concurrency group")
        if key in PR_QUALITY_SLOTS:
            slot = PR_QUALITY_SLOTS[key]
            assert groups == {
                f"flagquantum-gh-pr-quality-{slot}",
                f"flagquantum-gh-{slot}",
            }, key
            continue
        if key in PR_FAST_BUCKETS:
            assert groups == {PR_FAST_BUCKETS[key], "flagquantum-gh-5"}
            continue
        for group in sorted(groups - SHARED_BUCKETS):
            offenders.append(f"{key} joins {group!r}")
    assert not offenders, (
        "GitHub-hosted jobs outside ordinary PR quality must use the shared buckets:\n"
        + "\n".join(offenders)
    )


def test_a_bucket_delays_a_waiting_job_instead_of_dropping_it() -> None:
    offenders: list[str] = []
    for key, job in sorted(_bucketed_jobs().items()):
        if key in GPU_CONTROLLERS:
            continue
        if key in {"ci.yml:plan", "ci.yml:ci-complete"}:
            continue
        concurrency = job.get("concurrency")
        if not isinstance(concurrency, dict) or concurrency.get("queue") != "max":
            offenders.append(key)
    assert not offenders, (
        "a bucket without `queue: max` keeps only the newest waiting job and "
        "cancels the ones behind it, which reports nothing at all for the job "
        "that was dropped:\n" + "\n".join(offenders)
    )


def test_the_buckets_in_use_are_exactly_the_declared_capacity() -> None:
    used: set[str] = set()
    for key, job in _bucketed_jobs().items():
        if key in CONTROL_GROUPS or key in GPU_CONTROLLERS:
            continue
        used |= _groups(job)

    declared = SHARED_BUCKETS | PR_QUALITY_BUCKETS | frozenset(PR_FAST_BUCKETS.values())
    assert used == declared, (
        f"unused buckets {sorted(declared - used)}; "
        f"undeclared buckets {sorted(used - declared)}"
    )


def test_superseded_prs_cancel_without_cancelling_manual_or_main_validation() -> None:
    ci = _document("ci.yml")
    assert ci["concurrency"] == {
        "group": "flagquantum-ci-${{ github.event.pull_request.number || github.run_id }}",
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }
    smoke = _document("main-smoke.yml")
    assert "concurrency" not in smoke
    lock = smoke["jobs"]["installed-wheel-smoke"]["concurrency"]
    assert lock["queue"] == "max"
    assert lock.get("cancel-in-progress", False) is False


def test_cpu_pytest_tiers_use_sixteen_bounded_work_stealing_workers() -> None:
    assert [
        name
        for name, definition in _document("ci.yml")["jobs"].items()
        if not definition.get("needs")
    ] == ["plan"]
    tier_steps = []
    for job in (
        "cpu-core",
        "cpu-core-integration-tests",
        "cpu-core-3-12-tests",
        "cpu-runtime",
    ):
        definition = _document("ci.yml")["jobs"][job]
        assert definition["timeout-minutes"] == (60 if job == "cpu-runtime" else 30)
        assert definition["needs"] == ["plan", "prepare-source"]
        download = next(
            step
            for step in _steps("ci.yml", job)
            if step.get("id") == "source-full-download"
        )
        assert download["with"]["digest-mismatch"] == "error"
        assert (
            download["with"]["name"]
            == "ci-source-${{ needs.prepare-source.outputs.artifact-key }}"
        )
        assert not any(
            step.get("uses", "").startswith("actions/checkout@")
            for step in _steps("ci.yml", job)
        )
        assert definition["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert definition["env"]["OMP_NUM_THREADS"] == "1"
        commands = "\n".join(str(step.get("run", "")) for step in _steps("ci.yml", job))
        assert "assert torch.version.cuda is None" in commands
        assert "python -m pip check" in commands
        assert 'test "$sha" = "$GITHUB_SHA"' in commands
        assert 'git checkout --force --detach "$sha"' in commands
        assert (
            'test "$(GIT_INDEX_FILE="$FQ_CI_INDEX_FILE" git rev-parse HEAD)" = "$GITHUB_SHA"'
            in commands
        )
        tier_steps.extend(
            step
            for step in _steps("ci.yml", job)
            if "pytest -m smoke" in str(step.get("run", ""))
            or "ci_tier.py pr-" in str(step.get("run", ""))
        )
    assert len(tier_steps) == 4
    for step in tier_steps:
        env = step.get("env")
        assert isinstance(env, dict)
        assert env.get("PYTEST_ADDOPTS") == (
            "-n ${{ env.FQ_PYTEST_WORKERS }} --dist=worksteal --durations=50 "
            "--junitxml=${{ env.FQ_CI_REPORT_DIR }}/pytest.xml"
        )
    from tools.ci.ci_cpu_budget import GIB, select_workers

    assert select_workers(24, 64 * GIB, shared=True, dedicated=True) == 16
    assert select_workers(24, 64 * GIB, shared=False, dedicated=True) == 2


@pytest.mark.parametrize(
    "job",
    [pytest.param("distributed-cpu-shard", id="distributed-cpu"), "coverage-shard"],
)
def test_migrated_cpu_jobs_keep_frameworks_and_processes_isolated(job: str) -> None:
    definition = _document("ci.yml")["jobs"][job]
    assert definition["needs"] == (
        ["plan", "prepare-source", "coverage-plan"]
        if job == "coverage-shard"
        else ["plan", "prepare-source"]
    )
    assert definition["env"]["CUDA_VISIBLE_DEVICES"] == ""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert definition["env"][variable] == "1"
    steps = _steps("ci.yml", job)
    commands = "\n".join(str(step.get("run", "")) for step in steps)
    assert "python -m pip check" in commands
    assert "torch.version.cuda is None" in commands
    assert "jax.default_backend() == 'cpu'" in commands
    if job == "distributed-cpu-shard":
        assert definition["runs-on"] == A800_CPU_ROUTE.replace(
            "flagquantum-a800-cpu", "flagquantum-core-qualified"
        )
        assert definition["timeout-minutes"] == 60
        assert any(
            step.get("uses") == "./.github/actions/offline-cpu"
            and step["with"]["profile"] == "coverage-py3.12"
            for step in steps
        )
        assert not any("pip install" in step.get("run", "") for step in steps)
    else:
        assert definition["timeout-minutes"] == (
            "${{ github.event_name == 'pull_request' && 60 || matrix.timeout-minutes }}"
        )
    if job == "coverage-shard":
        assert " ".join(definition["runs-on"].split()) == (
            '${{ fromJSON( (needs.prepare-source.outputs.cpu-runner == \'self-hosted\') && (matrix.runner && format(\'["self-hosted","linux","x64","flagquantum-cpu","{0}"]\', matrix.runner) || \'["self-hosted","linux","x64","flagquantum-cpu"]\') || \'["ubuntu-latest"]\' ) }}'
        )
        assert any(
            step.get("uses") == "./.github/actions/offline-cpu"
            and step["with"]["profile"] == "coverage-py3.12"
            and step["with"]["require-cached"]
            == "${{ runner.environment == 'self-hosted' }}"
            for step in steps
        )
        assert (
            definition["strategy"]["matrix"]
            == "${{ fromJSON(needs.coverage-plan.outputs.matrix) }}"
        )
        assert (
            _document("ci.yml")["jobs"]["coverage-plan"]["env"]["FQ_COVERAGE_SHARDS"]
            == "128"
        )
    else:
        assert "python tools/ci/ci_tier.py pr-distributed" in commands


def test_dependency_bounds_retain_the_full_matrix_on_isolated_cpu_runners() -> None:
    definition = _document("ci.yml")["jobs"]["dependency-bounds"]
    assert definition["strategy"]["fail-fast"] is False
    assert len(definition["strategy"]["matrix"]["include"]) == 7
    assert definition["env"]["CUDA_VISIBLE_DEVICES"] == ""
    steps = _steps("ci.yml", "dependency-bounds")
    commands = "\n".join(str(step.get("run", "")) for step in steps)
    assert "torch.version.cuda is None" in commands
    assert "python -m pytest tests/smoke tests/test_native_circuit.py -q" in commands
    assert "--print-floor" in commands
    assert "mypy --strict" in commands
    assert definition["runs-on"] == BW_CPU_ROUTE
    assert "max-parallel" not in definition["strategy"]
    isolated = next(
        step
        for step in steps
        if step.get("uses") == "./.github/actions/isolated-python"
    )
    assert isolated["with"]["torch-spec"] == "${{ matrix.torch }}"
    assert isolated["with"]["inherit-installed-dependencies"] == "false"
    project = next(
        step
        for step in steps
        if step.get("name") == "Install project within the selected Torch bound"
    )
    assert project["env"]["FQ_TORCH_SPEC"] == "${{ matrix.torch }}"
    assert '"$FQ_TORCH_SPEC" > "$RUNNER_TEMP/fq-torch-bound.txt"' in project["run"]
    assert '--constraint "$RUNNER_TEMP/fq-torch-bound.txt" -e .' in project["run"]
    assert "--no-deps" not in project["run"]


def test_reference_shards_use_independent_trusted_capacity() -> None:
    job = _document("ci.yml")["jobs"]["ftqc-reference"]
    rows = job["strategy"]["matrix"]["include"]
    assert [row["shard"] for row in rows] == list(range(32))
    assert "max-parallel" not in job["strategy"]
    assert _normalized_route(job["runs-on"]) == _normalized_route(A800_CPU_ROUTE)
    assert all(
        row["hosted-bucket"]
        == HOSTED_BULK_BUCKETS[row["shard"] % len(HOSTED_BULK_BUCKETS)]
        for row in rows
    )
    concurrency = job["concurrency"]["group"]
    assert (
        "format('self-hosted-{0}-ftqc-reference-{1}', github.run_id, matrix.shard)"
        in (concurrency)
    )
    assert "|| 'gh'" in concurrency
    assert "-${{ matrix.hosted-bucket }}" in concurrency
    assert job["timeout-minutes"] == 90
    assert job["env"]["COVERAGE_CORE"] == "sysmon"
    reference_tests = next(
        step for step in job["steps"] if step.get("id") == "reference-tests"
    )
    assert "FQ_PYTEST_WORKERS:?" in reference_tests["run"]
    assert "if (( workers > 4 )); then" in reference_tests["run"]
    assert (
        'export NUMBA_NUM_THREADS="$((FQ_PYTEST_WORKERS / workers))"'
        in reference_tests["run"]
    )
    assert (
        'export PYTEST_ADDOPTS="-n $workers $PYTEST_ADDOPTS"' in reference_tests["run"]
    )
    assert "-n 2" not in reference_tests["env"]["PYTEST_ADDOPTS"]


def test_reference_environment_is_produced_once_and_restored_offline() -> None:
    jobs = _document("ci.yml")["jobs"]
    producer = jobs["ftqc-reference-plan"]
    assert producer["outputs"] == {
        "environment-artifact-id": "${{ steps.reference-environment.outputs.artifact-id }}",
        "wheels-artifact-id": "${{ steps.shared-wheels.outputs.artifact-id }}",
        "graphviz-artifact-id": "${{ steps.graphviz-environment.outputs.artifact-id }}",
    }
    installation = next(
        step["run"]
        for step in producer["steps"]
        if step.get("name") == "Install independent FTQC references for collection"
    )
    assert installation.count("python -m pip install") == 1
    assert "--print-test-environment ftqc-reference)" in installation
    # The packaging profile carries a security override that conflicts with
    # virtualenv's stale metadata, so it stays in its isolated target.
    assert "--print-test-environment ftqc-reference-packaging)" not in installation
    assert "python -m pip check" in installation
    action = (
        ROOT / ".github" / "actions" / "prepare-ftqc-reference-inputs" / "action.yml"
    ).read_text(encoding="utf-8")
    assert "--target ../ftqc-reference-env/packaging-command-deps" in action
    assert "--print-test-environment ftqc-reference-packaging)" in action
    assert (
        sum(
            step.get("uses") == "./.github/actions/prepare-ftqc-reference-inputs"
            for job in jobs.values()
            for step in job["steps"]
        )
        == 1
    )
    uploads = {
        step["id"]: step
        for step in producer["steps"]
        if step.get("uses") == "./.github/actions/upload-artifact"
        and step["with"]["name"].startswith("reference-environment-")
    }
    assert set(uploads) == {
        "reference-environment",
        "graphviz-environment",
        "shared-wheels",
    }
    assert uploads["shared-wheels"]["with"]["name"] == (
        "reference-environment-wheels-${{ github.sha }}-${{ github.run_attempt }}"
    )
    split = next(
        step for step in producer["steps"] if "--shared-output" in step.get("run", "")
    )
    assert '--share-with "$RUNNER_TEMP/fq-reference-environment"' in split["run"]
    assert all(
        producer["steps"].index(split) < producer["steps"].index(upload)
        for upload in uploads.values()
    )
    assert uploads["graphviz-environment"]["with"]["name"] == (
        "reference-environment-graphviz-${{ github.sha }}-${{ github.run_attempt }}"
    )
    assert uploads["reference-environment"]["with"]["name"] == (
        "reference-environment-full-${{ github.sha }}-${{ github.run_attempt }}"
    )
    pack = next(
        step["run"]
        for step in producer["steps"]
        if step.get("name") == "Seal the shared reference environment"
    )
    assert pack.count("python -m tools.ci.ci_reference_environment pack") == 1
    assert "--profile full" in pack
    consumer = jobs["ftqc-reference"]["steps"]
    assert not any("pip install" in step.get("run", "") for step in consumer)
    actions = [step.get("uses") for step in consumer]
    restore = next(
        step
        for step in consumer
        if step.get("uses") == "./.github/actions/restore-ftqc-reference-environment"
    )
    assert restore["with"] == {
        "wheels-id": "${{ needs.ftqc-reference-plan.outputs.wheels-artifact-id }}",
        "artifact-id": "${{ needs.ftqc-reference-plan.outputs.environment-artifact-id }}",
        "profile": "full",
        "token": "${{ github.token }}",
    }
    assert "./.github/actions/prepare-ftqc-reference-inputs" not in actions
    assert "./.github/actions/install-cpu-torch" not in actions
    graphviz_consumer = jobs["graphviz-render"]["steps"]
    graphviz_restore = next(
        step
        for step in graphviz_consumer
        if step.get("uses") == "./.github/actions/restore-ftqc-reference-environment"
    )
    assert graphviz_restore["with"] == {
        "wheels-id": "${{ needs.ftqc-reference-plan.outputs.wheels-artifact-id }}",
        "artifact-id": "${{ needs.ftqc-reference-plan.outputs.graphviz-artifact-id }}",
        "profile": "graphviz",
        "token": "${{ github.token }}",
    }
    action = yaml.safe_load(
        (
            ROOT / ".github/actions/restore-ftqc-reference-environment/action.yml"
        ).read_text()
    )
    download = action["runs"]["steps"][0]
    assert download["env"]["GH_TOKEN"] == "${{ inputs.token }}"
    assert download["env"]["FQ_REFERENCE_ARTIFACT_ID"] == "${{ inputs.artifact-id }}"
    assert download["env"]["FQ_REFERENCE_WHEELS_ID"] == "${{ inputs.wheels-id }}"
    assert '--wheels-id "$FQ_REFERENCE_WHEELS_ID"' in download["run"]
    assert download["env"]["FQ_REFERENCE_PROFILE"] == "${{ inputs.profile }}"
    assert (
        "env -u LD_LIBRARY_PATH /usr/bin/python3 -m tools.ci.ci_reference_environment download"
        in download["run"]
    )
    assert "python -m tools.ci.ci_reference_environment restore" in download["run"]
    assert download["run"].count('--profile "$FQ_REFERENCE_PROFILE"') == 2
    assert 'if [ "$FQ_REFERENCE_PROFILE" = full ]' in download["run"]
    assert 'elif [ "$FQ_REFERENCE_PROFILE" = graphviz ]' in download["run"]
    assert "import graphviz, numpy, pydot, pytest, qualtran, torch" in download["run"]
    bootstrap = next(
        step
        for step in consumer
        if step.get("uses", "").startswith("actions/setup-python@")
    )
    assert bootstrap["env"]["PIP_REQUIRE_VIRTUALENV"] == "false"
    isolation = next(
        step
        for step in consumer
        if step.get("uses") == "./.github/actions/isolated-python"
    )
    assert isolation["with"]["inherit-installed-dependencies"] == "false"


def test_browser_tests_fetch_only_their_frozen_assets() -> None:
    job = _document("ci.yml")["jobs"]["browser-tests"]
    assert job["needs"] == ["plan", "prepare-source"]
    steps = _steps("ci.yml", "browser-tests")
    actions = [step.get("uses") for step in steps]
    assert "./.github/actions/prepare-browser-test-inputs" in actions
    assert "./.github/actions/prepare-ftqc-reference-inputs" not in actions

    commands = "\n".join(str(step.get("run", "")) for step in steps)
    assert "-e '.[dev]'" not in commands
    assert "tools/validation" not in commands
    assert "benchmarks" not in commands
    assert "--print-test-environment ftqc-reference" not in commands
    assert "qualtran==0.7.0" in commands
    assert "graphviz==0.20.3" not in commands
    assert "import graphviz" not in commands
    assert not any("setup-graphviz@" in str(action or "") for action in actions)

    action = yaml.safe_load(
        (ROOT / ".github/actions/prepare-browser-test-inputs/action.yml").read_text()
    )
    action_text = "\n".join(
        str(step.get("run", "")) for step in action["runs"]["steps"]
    )
    assert "FLAGQUANTUM_REQUIRE_FTQC_DEPENDENCIES=1" in action_text
    assert "bcb17bb25360ed68ce3bc084645db3e929799389" in action_text
    for digest in (
        "8731aa90a752d4fd252ea931f0527266da0c3934",
        "ead9b24fc77b0a772e05f18280a734ddf65ee3a1",
        "8c917ecf323e13c1ab3c1107c1963f33dec0123e",
        "f2094bbf6141b359722c4fe454eb6c4b0f0e42cc10cc7af921fc158fceb86539",
    ):
        assert digest in action_text
    assert "tools/ci/ftqc_source_inputs.py" not in action_text
    assert "repomix" not in action_text

    assert "browser-tests" in _document("ci.yml")["jobs"]["ci-complete"]["needs"]
    coverage = _document("ci.yml")["jobs"]["coverage"]
    assert "browser-tests" in coverage["needs"]
    assert "graphviz-render" in coverage["needs"]


def test_pull_requests_use_compatibility_smoke_on_older_python() -> None:
    document = _document("ci.yml")
    jobs = document.get("jobs")
    assert isinstance(jobs, dict)
    core = jobs["cpu-core"]
    assert isinstance(core, dict)
    assert core["strategy"]["matrix"] == {"python-version": ["3.10", "3.11"]}

    commands = {
        str(step.get("if", "")): str(step.get("run", ""))
        for step in _steps("ci.yml", "cpu-core")
        if "pytest -m smoke" in str(step.get("run", ""))
        or "ci_tier.py pr-default" in str(step.get("run", ""))
    }
    assert commands == {"": "python -m pytest -m smoke -q"}


def test_python_312_required_check_aggregates_parallel_suites() -> None:
    document = _document("ci.yml")
    jobs = document.get("jobs")
    assert isinstance(jobs, dict)
    final = jobs["cpu-core-3-12"]
    assert isinstance(final, dict)
    assert final.get("name") == "cpu-core (3.12)"
    assert set(final.get("needs", ())) == {
        "plan",
        "prepare-source",
        "cpu-core-3-12-tests",
        "cpu-runtime",
    }
    command = "\n".join(
        str(step.get("run", "")) for step in _steps("ci.yml", "cpu-core-3-12")
    )
    assert "needs.cpu-core-3-12-tests.result" in command
    assert "needs.cpu-runtime.result" in command


def test_expensive_cpu_runtime_proofs_run_once_on_the_newest_python() -> None:
    job = _document("ci.yml")["jobs"]["cpu-runtime"]
    assert job["strategy"]["fail-fast"] is False
    rows = job["strategy"]["matrix"]["include"]
    assert [row["shard"] for row in rows] == list(range(128))
    assert all(
        row["hosted-bucket"]
        == HOSTED_BULK_BUCKETS[row["shard"] % len(HOSTED_BULK_BUCKETS)]
        for row in rows
    )
    assert {row["hosted-bucket"] for row in rows} == set(HOSTED_BULK_BUCKETS)
    assert all(row["runner"] == "flagquantum-core-qualified" for row in rows[:30])
    assert rows[30]["runner"] == "fq-bw1100-16-cpu15-validation"
    for shard in (31, 56, 67, 76, 79, 87, 103, 111, 127):
        assert rows[shard]["runner"] == "flagquantum-core-qualified"
    recipients = [
        row["runner"] for row in rows if row["runner"] != "flagquantum-core-qualified"
    ]
    assert len(recipients) == len(set(recipients)) == 58
    record = json.loads(
        (
            ROOT / "docs/development/migration/ci-cpu-cache-qualification.json"
        ).read_text()
    )
    qualified = {row["selector"] for row in record["qualified_slots"]}
    assert set(recipients) <= qualified
    assert all(
        re.fullmatch(r"fq-bw1100-\d+-cpu\d+-validation", name) for name in recipients
    )
    assert not any("mc550" in name for name in recipients)
    assert set(record["profiles"]) == {
        "core-py3.10",
        "core-py3.11",
        "core-py3.12",
        "coverage-py3.12",
    }
    lock = (ROOT / "docker/ci/images.lock").read_bytes()
    assert hashlib.sha1(
        b"blob " + str(len(lock)).encode() + b"\0" + lock
    ).hexdigest() == (record["image_lock_git_blob"])
    assert all(
        row["run"] in {46010078828, 46010700562} and row["job"] > 0
        for row in record["qualified_slots"]
        if row["runner"].startswith("fq-bw1100-")
    )

    budget = next(
        step
        for step in _steps("ci.yml", "cpu-runtime")
        if step.get("name") == "Measure CPU and memory limits"
    )
    assert budget["run"] == "python -I tools/ci/ci_cpu_budget.py"
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert job["env"][variable] == "1"
    expensive_steps = [
        step
        for step in _steps("ci.yml", "cpu-runtime")
        if "ci_tier.py pr-runtime" in str(step.get("run", ""))
        or "torchrun" in str(step.get("run", ""))
    ]
    assert len(expensive_steps) == 3
    runtime = next(
        step for step in expensive_steps if "ci_tier.py pr-runtime" in step["run"]
    )
    assert runtime["run"] == (
        "python tools/ci/ci_tier.py pr-runtime --shard-count 128 "
        "--shard-index ${{ matrix.shard }} --plan-shard"
    )
    for step in expensive_steps:
        if "torchrun" in step["run"]:
            assert step["if"] == "matrix.shard == 8"
            for variable in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            ):
                assert step["env"][variable] == "1"


def test_launched_distributed_steps_never_inherit_xdist_workers() -> None:
    launched = [
        step
        for step in _steps("ci.yml", "cpu-runtime")
        if "torchrun" in str(step.get("run", ""))
    ]
    assert launched
    for step in launched:
        assert "-n 2" not in str(step.get("run", ""))
        env = step.get("env")
        assert not isinstance(env, dict) or "PYTEST_ADDOPTS" not in env


def test_coverage_uses_the_planned_bounded_xdist_policy() -> None:
    steps = [
        step
        for step in _steps("ci.yml", "coverage-shard")
        if "python -m pytest" in str(step.get("run", ""))
    ]
    assert len(steps) == 2
    for step in steps:
        command = str(step.get("run", ""))
        for token in (
            "-n ${{ env.FQ_PYTEST_WORKERS }}",
            "--dist=${{ matrix.xdist_distribution }}",
            "--durations=50",
        ):
            assert token in command
        for token in (
            "-p tools.ci.pytest_shard",
            '"@$plan"',
            'python -m tools.ci.ci_coverage_plan "$FQ_COVERAGE_PLAN" ${{ matrix.shard }}',
        ):
            assert token in command


def test_pull_request_coverage_always_excludes_slow_conformance() -> None:
    steps = {
        str(step.get("if", "")): str(step.get("run", ""))
        for step in _steps("ci.yml", "coverage-shard")
        if "python -m pytest" in str(step.get("run", ""))
    }
    assert set(steps) == {
        "github.event_name == 'pull_request'",
        "github.event_name != 'pull_request'",
    }
    assert "and not slow" in steps["github.event_name == 'pull_request'"]
    assert "and not slow" not in steps["github.event_name != 'pull_request'"]
    plan = next(
        step for step in _steps("ci.yml", "coverage-plan") if step.get("id") == "plan"
    )
    assert (
        'if [ "$GITHUB_EVENT_NAME" = pull_request ]; then\n'
        '  marker="$marker and not slow"\n'
        "fi"
    ) in str(plan.get("run", ""))


def test_coverage_shards_are_combined_before_the_policy_is_enforced() -> None:
    shard = _document("ci.yml")["jobs"]["coverage-shard"]
    strategy = shard.get("strategy")
    assert isinstance(strategy, dict)
    assert (
        strategy.get("matrix") == "${{ fromJSON(needs.coverage-plan.outputs.matrix) }}"
    )

    final = _github_hosted_jobs("ci.yml")["coverage"]
    assert final.get("needs") == [
        "plan",
        "prepare-source",
        "coverage-plan",
        "coverage-shard",
        "package-installed",
        "browser-tests",
        "ftqc-reference",
        "graphviz-render",
    ]
    assert final["runs-on"] == A800_CPU_ROUTE.replace(
        "flagquantum-a800-cpu", "flagquantum-core-qualified"
    )
    assert final["timeout-minutes"] == 20
    source_steps = final["steps"]
    full_source = next(
        step
        for step in source_steps
        if step.get("with", {}).get("name", "").startswith("ci-source-${{")
    )
    assert full_source["if"] == (
        "steps.source-cache.outputs.complete != 'true' && steps.source-repair.outputs.complete != 'true'"
    )
    assert full_source["with"]["digest-mismatch"] == "error"
    commands = "\n".join(
        str(step.get("run", "")) for step in _steps("ci.yml", "coverage")
    )
    assert "needs.coverage-shard.result" in commands
    assert "needs.package-installed.result" in commands
    assert "needs.browser-tests.result" in commands
    assert "needs.ftqc-reference.result" in commands
    assert "needs.graphviz-render.result" in commands
    download = next(step for step in source_steps if step.get("id") == "coverage-data")
    assert "python3 -I tools/ci/ci_coverage_artifacts.py" in download["run"]
    assert '--run-id "$GITHUB_RUN_ID"' in download["run"]
    assert '--source-sha "$GITHUB_SHA"' in download["run"]
    assert '--count "$FQ_COVERAGE_SHARDS"' in download["run"]
    assert '--reference-count "$FQ_REFERENCE_SHARDS"' in download["run"]
    assert download["timeout-minutes"] == 4
    assert not download.get("continue-on-error", False)
    assert not any(step.get("id") == "coverage-data-retry" for step in source_steps)
    assert final["permissions"]["actions"] == "read"
    assert commands.index("integrity_check") < commands.index(
        'coverage combine "$FQ_COVERAGE_INPUTS"'
    )
    assert 'coverage combine "$FQ_COVERAGE_INPUTS"' in commands
    assert commands.index('coverage combine "$FQ_COVERAGE_INPUTS"') < commands.index(
        "tools/ci/check_coverage.py"
    )


@pytest.mark.parametrize("case", ["complete", "missing", "corrupt", "unexpected"])
@pytest.mark.parametrize("count", [16, 192])
def test_coverage_download_validation_refuses_partial_or_corrupt_inputs(
    tmp_path, case, count
):
    directory = tmp_path / "coverage-data"
    directory.mkdir()
    reference_count = 34
    total = count + reference_count
    for i in range(total):
        with closing(sqlite3.connect(directory / f".coverage.{i}")) as connection:
            connection.execute("CREATE TABLE sample (value INTEGER)")
            connection.execute("INSERT INTO sample VALUES (1)")
            connection.commit()
    if case == "missing":
        (directory / ".coverage.2").unlink()
    elif case == "corrupt":
        (directory / ".coverage.2").write_bytes(b"truncated sqlite database")
    elif case == "unexpected":
        (directory / f".coverage.{total}").write_bytes(b"stale prior shard")
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    step = next(
        step
        for step in _steps("ci.yml", "coverage")
        if step.get("name") == "Validate complete coverage inputs"
    )
    script = step["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={
            **os.environ,
            "FQ_COVERAGE_SHARDS": str(count),
            "FQ_REFERENCE_SHARDS": str(reference_count),
            "FQ_COVERAGE_INPUTS": str(directory),
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if case == "complete":
        assert result.returncode == 0, result.stderr
        assert f"Validated all {total}" in result.stdout
    else:
        assert result.returncode != 0
        assert (
            "invalid coverage input .coverage.2"
            if case == "corrupt"
            else "coverage inputs differ"
        ) in result.stderr
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before


def test_each_optional_compatibility_matrix_reuses_one_runner() -> None:
    jobs = _github_hosted_jobs("ci.yml")
    expected = {
        "cirq-optional": "1.6.1 1.7.0",
        "braket-optional": "1.117.0 1.127.1",
        "cudaq-optional": "0.15.1 0.16.0.post1",
        "pennylane-optional": "0.44.1 0.45.1",
    }
    for name, versions in expected.items():
        job = jobs[name]
        assert "strategy" not in job
        env = job.get("env")
        assert isinstance(env, dict)
        assert env.get("OPTIONAL_VERSIONS") == versions
        commands = "\n".join(
            str(step.get("run", "")) for step in _steps("ci.yml", name)
        )
        assert "for version in ${OPTIONAL_VERSIONS}" in commands


def test_no_github_hosted_lane_uses_unbounded_auto_workers() -> None:
    for workflow in sorted(
        path.name for path in WORKFLOWS.iterdir() if path.suffix in {".yml", ".yaml"}
    ):
        text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
        assert "-n auto" not in text


def test_the_container_matrix_does_not_land_all_at_once() -> None:
    jobs = _document("publish-dev-container.yml").get("jobs")
    assert isinstance(jobs, dict), "publish-dev-container.yml: no jobs mapping"
    matrices = [
        job["strategy"]
        for job in jobs.values()
        if isinstance(job, dict)
        and isinstance(job.get("strategy"), dict)
        and job["strategy"].get("matrix")
    ]
    assert matrices, "publish-dev-container.yml declares no matrix to police"
    for strategy in matrices:
        assert strategy.get("max-parallel") == 2, (
            "the container matrix is not capped, so one push to main holds a "
            "runner per variant"
        )


def test_container_builds_share_capacity_only_with_reference_shards() -> None:
    publish = _document("publish-dev-container.yml")["jobs"]["publish"]
    build_groups = _groups(publish)
    assert len(build_groups) == publish["strategy"]["max-parallel"] == 2
    reference = _document("ci.yml")["jobs"]["ftqc-reference"]
    assert _normalized_route(A800_CPU_ROUTE) == _normalized_route(reference["runs-on"])
    assert _groups(reference) & build_groups == build_groups
    for name, job in _github_hosted_jobs("ci.yml").items():
        if name == "ftqc-reference":
            continue
        # Trusted pool jobs have independent locks, checked by the CPU routing
        # policy; their hosted fallback is only used by fork pull requests.
        if "flagquantum-cpu" in str(job["runs-on"]):
            continue
        assert not (
            _groups(job) & build_groups
        ), f"CI job {name} waits behind a development container build"


def test_openfermion_validation_does_not_wait_for_container_builds() -> None:
    build_groups = _groups(_document("publish-dev-container.yml")["jobs"]["publish"])
    jobs = _github_hosted_jobs("openfermion-interop.yml")
    assert jobs
    for name, job in jobs.items():
        assert not (_groups(job) & build_groups), name


def test_native_fermion_uses_isolated_cpu_capacity_for_trusted_changes() -> None:
    job = _document("ci.yml")["jobs"]["native-fermion"]
    assert job["runs-on"] == "ubuntu-latest"
    assert _groups(job) == {"flagquantum-gh-3", "flagquantum-gh-4"}
    assert job["concurrency"]["queue"] == "max"
    assert job["timeout-minutes"] == 45
    assert len(job["strategy"]["matrix"]["include"]) == 2
    isolated = next(
        step
        for step in job["steps"]
        if step.get("uses") == "./.github/actions/isolated-python"
    )
    assert isolated["with"]["torch-spec"] == "torch==${{ matrix.torch }}"
    assert isolated["with"]["self-hosted-pypi-index"] == (
        "https://mirrors.aliyun.com/pypi/simple"
    )
    native_install = next(
        step
        for step in job["steps"]
        if step.get("name")
        == "Install the native package without optional science dependencies"
    )
    assert native_install["run"] == (
        "python -m pip install --no-build-isolation -e . 'pytest>=7,<10'"
    )
    commands = "\n".join(str(step.get("run", "")) for step in job["steps"])
    assert not any(
        step.get("uses", "").startswith("actions/checkout@") for step in job["steps"]
    )
    assert 'test "$sha" = "$GITHUB_SHA"' in commands
    assert 'git checkout --force --detach "$sha"' in commands
    assert (
        'test "$(GIT_INDEX_FILE="$FQ_CI_INDEX_FILE" git rev-parse HEAD)" = "$GITHUB_SHA"'
        in commands
    )
    assert "importlib.util.find_spec(name) is None" in commands
    assert "tests/integration/test_native_chemistry_driver.py" in commands
    assert _document("ci.yml")["jobs"]["package"]["runs-on"] == "ubuntu-22.04"


def test_the_release_matrix_leaves_capacity_for_other_repositories() -> None:
    jobs = _document("cd.yml")["jobs"]
    wheel_strategy = jobs["build-wheels"]["strategy"]
    wheel_parallelism = wheel_strategy["max-parallel"]

    assert wheel_parallelism == 4
    assert wheel_parallelism + 1 <= 5  # one concurrent sdist build


def test_full_ci_runs_once_per_pr_and_remains_manually_available() -> None:
    ci = _document("ci.yml")
    events = ci.get("on", ci.get(True))
    assert set(events) == {"pull_request", "workflow_dispatch", "schedule"}
    assert events["schedule"] == [{"cron": "23 18 * * 0,2-6"}, {"cron": "23 18 * * 1"}]
    assert "push" not in _document("publish-dev-container.yml").get(True, {})
    assert _document("cpu-nightly.yml").get(True)["schedule"] == [
        {"cron": "0 11 * * *"}
    ]
    # Stacked PRs can target fix/performance branches as well as main.
    assert events["pull_request"] == {
        "types": [
            "opened",
            "synchronize",
            "reopened",
            "ready_for_review",
            "labeled",
            "unlabeled",
        ]
    }
    manual = _document("pre-commit.yaml")
    assert set(manual.get("on", manual.get(True))) == {"workflow_dispatch"}
    gpu = _document("local-gpu.yml")
    assert set(gpu.get("on", gpu.get(True))) == {
        "pull_request",
        "workflow_dispatch",
        "schedule",
    }
    assert _document("main-smoke.yml").get(True)["push"] == {"branches": ["main"]}


@pytest.mark.parametrize(
    "step_name,tool,extra",
    [
        (
            "Require every changed path to have an owner",
            "tools/architecture/check_team_scope.py",
            ["--require-classified"],
        ),
        (
            "Require retention metadata for new benchmark evidence",
            "tools/release/check_evidence_retention.py",
            [],
        ),
    ],
)
@pytest.mark.parametrize(
    "event,base,expected_code",
    [
        ("merge_group", "a" * 40, 0),
        ("merge_group", "", 1),
        ("merge_group", "0" * 40, 1),
        ("pull_request", "a" * 40, 0),
        ("push", "a" * 40, 0),
        ("push", "0" * 40, 0),
    ],
)
def test_change_gates_use_the_queue_base_and_refuse_a_missing_queue_base(
    tmp_path: Path,
    step_name: str,
    tool: str,
    extra: list[str],
    event: str,
    base: str,
    expected_code: int,
) -> None:
    step = next(s for s in _steps("ci.yml", "quality") if s.get("name") == step_name)
    assert step["env"]["BASE_SHA"] == (
        "${{ github.event.merge_group.base_sha || "
        "github.event.pull_request.base.sha || github.event.before }}"
    )
    assert step["env"]["EVENT_NAME"] == "${{ github.event_name }}"
    executable = tmp_path / "python"
    executable.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$FQ_CI_ARGS"\n')
    executable.chmod(0o755)
    calls = tmp_path / "calls"
    completed = subprocess.run(
        ["/bin/bash", "-eu", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ.get("PATH", ""),
            "BASE_SHA": base,
            "EVENT_NAME": event,
            "FQ_CI_ARGS": str(calls),
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert completed.returncode == expected_code, completed.stderr
    if base and base != "0" * 40:
        assert calls.read_text().splitlines() == [tool, *extra, "--base", base]
    else:
        assert not calls.exists()


def test_queue_uses_full_integration_suites_and_preserves_required_check_names() -> (
    None
):
    jobs = _document("ci.yml")["jobs"]
    for name, job in jobs.items():
        if name in {"plan", "pre-commit"}:
            assert "if" not in job
        elif name == "ci-complete":
            assert job["if"] == "${{ always() }}"
        else:
            assert job["if"] == (
                "${{ !cancelled() && contains(fromJSON(needs.plan.outputs.jobs || '[]'), "
                + repr(name)
                + ") }}"
            )
    full = next(
        step
        for step in _steps("ci.yml", "cpu-core-integration-tests")
        if str(step.get("run", "")).startswith("python tools/ci/ci_tier.py pr-default")
    )
    assert (
        full["run"]
        == "python tools/ci/ci_tier.py pr-default --shard-count 32 --shard-index ${{ matrix.shard }}"
    )
    assert "if" not in full
    integration_rows = jobs["cpu-core-integration-tests"]["strategy"]["matrix"][
        "include"
    ]
    for version in ("3.10", "3.11"):
        rows = [row for row in integration_rows if row["python-version"] == version]
        assert sorted(row["shard"] for row in rows) == list(range(32))
        assert not any("runner" in row for row in rows)
    assert "flagquantum-core-qualified" in jobs["cpu-core-integration-tests"]["runs-on"]
    coverage = next(
        s
        for s in _steps("ci.yml", "coverage-shard")
        if s.get("if") == "github.event_name != 'pull_request'"
    )
    assert "and not slow" not in coverage["run"]
    contexts = {job.get("name", key) for key, job in jobs.items()}
    contexts |= {f"cpu-core ({version})" for version in ("3.10", "3.11")}
    contexts.add("pre-commit")
    assert {
        "quality",
        "cpu-core (3.10)",
        "cpu-core (3.11)",
        "cpu-core (3.12)",
        "package",
        "distributed-cpu",
        "coverage",
        "pre-commit",
    } <= contexts


def test_pr_gate_template_preserves_strict_checks_without_a_merge_queue() -> None:
    config = json.loads((ROOT / "tools/ci/pr-gate-main.json").read_text())
    assert config["enforcement"] == "active"
    assert config["target"] == "branch"
    assert config["conditions"] == {
        "ref_name": {"include": ["refs/heads/main"], "exclude": []}
    }
    assert config["bypass_actors"] == []
    assert config["rules"] == [
        {
            "type": "required_status_checks",
            "parameters": {
                "required_status_checks": [
                    {"context": "CI complete", "integration_id": 15368}
                ],
                "strict_required_status_checks_policy": True,
            },
        }
    ]


@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped"])
@pytest.mark.parametrize(
    "upstream",
    [
        "cpu-core-3-12-tests",
        "cpu-runtime",
        "coverage-shard",
        "package-installed",
        "browser-tests",
        "ftqc-reference",
        "graphviz-render",
    ],
)
def test_integration_aggregation_never_accepts_an_unsuccessful_suite(
    result: str, upstream: str
) -> None:
    job = (
        "cpu-core-3-12"
        if upstream in ("cpu-core-3-12-tests", "cpu-runtime")
        else "coverage"
    )
    command = _steps("ci.yml", job)[0]["run"]
    for name in (
        "cpu-core-3-12-tests",
        "cpu-runtime",
        "coverage-shard",
        "package-installed",
        "browser-tests",
        "ftqc-reference",
        "graphviz-render",
    ):
        command = command.replace(
            "${{ needs." + name + ".result }}",
            result if name == upstream else "success",
        )
    completed = subprocess.run(
        ["/bin/bash", "-eu", "-c", command],
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert (completed.returncode == 0) == (result == "success")


@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped"])
def test_merge_gate_waits_for_every_ci_job_including_source_hygiene(
    result: str,
) -> None:
    jobs = _document("ci.yml")["jobs"]
    complete = jobs["ci-complete"]
    assert complete["name"] == "CI complete"
    assert complete["if"] == "${{ always() }}"
    assert complete["timeout-minutes"] == 2
    assert set(complete["needs"]) == set(jobs) - {"ci-complete"}
    step = complete["steps"][0]
    assert step["env"]["NEEDS_JSON"] == "${{ toJSON(needs) }}"
    # Real shell execution catches failures in any optional, matrix or package
    # dependency instead of merely finding a success token in the YAML.
    for changed in complete["needs"]:
        outcomes = {name: {"result": "success"} for name in complete["needs"]}
        outcomes[changed]["result"] = result
        completed = subprocess.run(
            ["/bin/bash", "-eu", "-c", step["run"]],
            env={
                **os.environ,
                "NEEDS_JSON": json.dumps(outcomes),
                "SELECTED_JOBS": json.dumps(
                    [
                        name
                        for name in complete["needs"]
                        if name not in {"plan", "pre-commit"}
                    ]
                ),
            },
            capture_output=True,
            timeout=10,
            check=False,
        )
        assert (completed.returncode == 0) == (result == "success"), changed
    completed = subprocess.run(
        ["/bin/bash", "-eu", "-c", step["run"]],
        env={**os.environ, "NEEDS_JSON": "{}", "SELECTED_JOBS": "[]"},
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert completed.returncode != 0


def test_distributed_matrix_runs_both_complete_selections_and_one_rank_probe() -> None:
    job = _document("ci.yml")["jobs"]["distributed-cpu-shard"]
    rows = job["strategy"]["matrix"]["include"]
    assert rows == [
        {"command": command, "shard": shard, "shards": count}
        for command, count in [(0, 4), (1, 4)]
        for shard in range(count)
    ]
    assert job["strategy"]["fail-fast"] is False
    commands = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "--command-index ${{ matrix.command }}" in commands
    assert "--shard-count ${{ matrix.shards }}" in commands
    assert "--shard-index ${{ matrix.shard }}" in commands
    probe = next(
        s for s in job["steps"] if str(s.get("run", "")).startswith("torchrun")
    )
    assert probe["if"] == "matrix.command == 0 && matrix.shard == 0"
    assert sum(row["command"] == 0 and row["shard"] == 0 for row in rows) == 1
    assert "--nproc-per-node=2" in probe["run"]


def test_distributed_cpu_retains_its_stable_check_and_rejects_a_failed_partition() -> (
    None
):
    job = _document("ci.yml")["jobs"]["distributed-cpu"]
    assert job["if"] == (
        "${{ !cancelled() && contains(fromJSON(needs.plan.outputs.jobs || '[]'), "
        "'distributed-cpu') }}"
    )
    assert job["needs"] == ["plan", "distributed-cpu-shard"]
    assert job["steps"] == [
        {
            "name": "Require every partition and the two-rank probe to pass",
            "run": "test '${{ needs.distributed-cpu-shard.result }}' = success",
        }
    ]


def test_coverage_data_stays_outside_the_source_tree_copied_by_mutation_tests():
    job = _document("ci.yml")["jobs"]["coverage-shard"]
    expected = "${{ runner.temp }}/fq-coverage/.coverage.${{ matrix.shard }}"
    assert "COVERAGE_FILE" not in job["env"]
    upload = next(
        s
        for s in job["steps"]
        if s.get("with", {}).get("name", "").startswith("coverage-shard-")
    )
    assert upload["with"]["path"] == expected
    commands = [
        s["run"] for s in job["steps"] if "python -m pytest" in s.get("run", "")
    ]
    assert len(commands) == 2
    assert all('mkdir -p "$RUNNER_TEMP/fq-coverage"' in command for command in commands)
    assert all(
        'export COVERAGE_FILE="$RUNNER_TEMP/fq-coverage/.coverage.${{ matrix.shard }}"'
        in command
        for command in commands
    )


def test_dependency_bounds_uses_explicit_mirror_without_changing_torch_spec() -> None:
    job = _document("ci.yml")["jobs"]["dependency-bounds"]
    isolated = next(
        step
        for step in job["steps"]
        if step.get("uses") == "./.github/actions/isolated-python"
    )
    assert isolated["with"] == {
        "torch-spec": "${{ matrix.torch }}",
        "inherit-installed-dependencies": "false",
        "self-hosted-pypi-index": "https://pypi.tuna.tsinghua.edu.cn/simple",
        "seed-wheel-responses": "true",
    }
    assert any(
        step.get("uses") == "./.github/actions/install-cpu-torch"
        and step["with"]["torch-spec"] == "${{ matrix.torch }}"
        for step in job["steps"]
    )


def test_source_and_fast_checks_have_capacity_outside_bulk_matrices() -> None:
    entries = {
        "ci.yml:pre-commit",
        "ci.yml:prepare-source",
        "local-gpu.yml:prepare-source",
        "pre-commit.yaml:pre-commit",
    }
    found = _bucketed_jobs()
    assert entries <= found.keys()
    for key, job in found.items():
        groups = _groups(job)
        if key in CONTROL_GROUPS:
            assert groups == {CONTROL_GROUPS[key]}, key
            continue
        if key == "ci.yml:package":
            assert groups == {"flagquantum-gh-4", "flagquantum-gh-5"}
            continue
        if key in PR_FAST_BUCKETS:
            assert groups == {"flagquantum-gh-5", PR_FAST_BUCKETS[key]}
            continue
        if key in entries:
            assert groups == {"flagquantum-gh-5"}, key
        else:
            assert "flagquantum-gh-5" not in groups, key


def test_ordinary_pr_cold_installs_the_wheel_in_its_build_job() -> None:
    jobs = _document("ci.yml")["jobs"]
    ordinary = jobs["package"]
    full = jobs["package-installed"]
    pr_smoke = next(
        step
        for step in ordinary["steps"]
        if step.get("name") == "Cold-install CPU wheel and run quick start"
    )
    full_smoke = next(
        step for step in full["steps"] if step.get("name") == pr_smoke["name"]
    )
    assert pr_smoke["if"] == (
        "github.event_name == 'pull_request' && needs.plan.outputs.full != 'true'"
    )
    assert pr_smoke["run"] == full_smoke["run"]
    assert pr_smoke["timeout-minutes"] == full_smoke["timeout-minutes"]
    assert pr_smoke["env"] == full_smoke["env"]
    assert not any(
        step.get("uses", "").startswith("actions/download-artifact@")
        for step in ordinary["steps"]
    )
