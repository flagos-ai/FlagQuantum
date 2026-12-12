"""Self-hosted CPU CI requires a trusted source or an approved fork revision."""

import base64
import gzip
import hashlib
import json
import runpy
from itertools import product
from pathlib import Path

import pytest
import yaml

from tools.architecture.source_relocations import source_path

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
FULL_CPU_ROUTE = '${{ fromJSON((needs.prepare-source.outputs.cpu-runner == \'self-hosted\') && \'["self-hosted","linux","x64","flagquantum-cpu"]\' || \'["ubuntu-latest"]\') }}'
QUALIFIED_CPU_ROUTE = FULL_CPU_ROUTE.replace(
    '"flagquantum-cpu"]', '"flagquantum-cpu","flagquantum-core-qualified"]'
)
PORTABLE_SAME_REPO_ROUTE = (
    "${{ (github.event_name != 'pull_request' || "
    "github.event.pull_request.head.repo.full_name == github.repository) "
    "&& 'flagquantum-cpu-general' || 'ubuntu-latest' }}"
)
ENTRY_SAME_REPO_ROUTE = PORTABLE_SAME_REPO_ROUTE.replace(
    "flagquantum-cpu-general", "flagquantum-a100-cpu-entry"
)
FOCUSED_CPU_ROUTE = '${{ fromJSON((needs.prepare-source.outputs.cpu-runner == \'self-hosted\') && (matrix.locked && \'["self-hosted","linux","x64","flagquantum-cpu","flagquantum-core-qualified"]\' || \'["self-hosted","linux","x64","flagquantum-cpu-general"]\') || \'["ubuntu-latest"]\') }}'

GENERAL_CPU_ROUTE = FULL_CPU_ROUTE.replace(
    '"flagquantum-cpu"]', '"flagquantum-cpu-general"]'
)


def _inventoried_r300_labels() -> set[str]:
    validation = yaml.safe_load((WORKFLOWS / "r300-validation.yml").read_text())
    return set(validation["jobs"]["resources"]["strategy"]["matrix"]["scale_set"])


def test_reference_source_recovery_uses_the_published_git_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflow = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    publish = workflow["jobs"]["prepare-source"]["outputs"]["source-helper"]
    assert publish == "${{ steps.pack-source.outputs.source-helper }}"
    steps = workflow["jobs"]["ftqc-reference"]["steps"]
    step = next(step for step in steps if step.get("id") == "source-incremental-retry")
    assert step["env"]["FQ_CI_PUBLISHED_SOURCE_HELPER"] == (
        "${{ needs.prepare-source.outputs.source-helper }}"
    )
    code = b"print('source recovery stub')\n"
    digest = hashlib.sha1(b"blob " + str(len(code)).encode() + b"\0" + code).hexdigest()
    encoded = base64.b64encode(gzip.compress(code)).decode()
    sha = "a" * 40
    monkeypatch.setenv("GITHUB_SHA", sha)
    monkeypatch.setenv("FQ_CI_SOURCE_OUTPUT", str(tmp_path / "checkout"))
    monkeypatch.setenv("FQ_CI_SOURCE_ARTIFACT", "source-fixture")
    monkeypatch.setenv("FQ_CI_PUBLISHED_SOURCE_HELPER", f"{digest}.{encoded}")
    monkeypatch.delenv("GITHUB_GRAPHQL_URL", raising=False)
    monkeypatch.setattr(runpy, "run_path", lambda path, **_: None)
    recovery = step["run"].split("\n", 1)[1].removesuffix("PYTHON\n")
    monkeypatch.setattr("sys.argv", [])
    exec(compile(recovery, "source-recovery", "exec"), {})
    helper = tmp_path / f"ci-source-helper-{sha}.py"
    assert helper.read_bytes() == code
    helper.unlink()

    monkeypatch.setenv("FQ_CI_PUBLISHED_SOURCE_HELPER", f"{'b' * 40}.{encoded}")
    with pytest.raises(ValueError, match="Git blob SHA"):
        exec(compile(recovery, "source-recovery", "exec"), {})
    assert not helper.exists()


def test_cpu_pool_routes_use_the_source_preparation_policy() -> None:
    document = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    routed = [
        job
        for job in document["jobs"].values()
        if any(
            label in str(job.get("runs-on", ""))
            for label in (
                "flagquantum-a100-cpu",
                "flagquantum-cpu-general",
                "fromJSON(",
                "flagcicd-r300-",
            )
        )
    ]
    assert routed, "The policy must discover at least one CPU-pool job"
    expected = (
        "${{ (needs.prepare-source.outputs.cpu-runner == 'self-hosted') "
        "&& 'flagquantum-a100-cpu' || 'ubuntu-latest' }}"
    )
    for job in routed:
        route = job["runs-on"]
        if "fromJSON('{" in route:
            prefix, _, rest = route.partition("fromJSON('{")
            _, _, suffix = rest.partition("]")
            route = prefix + "matrix.runner" + suffix
        assert " ".join(route.split()).replace("fromJSON( ", "fromJSON(").replace(
            " " + ") }}", ") }}"
        ) in (
            expected,
            FULL_CPU_ROUTE,
            PORTABLE_SAME_REPO_ROUTE,
            ENTRY_SAME_REPO_ROUTE,
            FOCUSED_CPU_ROUTE,
            QUALIFIED_CPU_ROUTE,
            FULL_CPU_ROUTE.replace(
                '\'["self-hosted","linux","x64","flagquantum-cpu"]\'',
                'format(\'["self-hosted","linux","x64","flagquantum-cpu","{0}"]\', matrix.runner)',
            ),
            '${{ fromJSON((needs.prepare-source.outputs.cpu-runner == \'self-hosted\') && (matrix.runner && format(\'["self-hosted","linux","x64","flagquantum-cpu","{0}"]\', matrix.runner) || \'["self-hosted","linux","x64","flagquantum-cpu"]\') || \'["ubuntu-latest"]\') }}',
            FULL_CPU_ROUTE.replace(
                '"flagquantum-cpu"]', '"flagquantum-cpu","flagquantum-a800-cpu"]'
            ),
            FULL_CPU_ROUTE.replace(
                '"flagquantum-cpu"]', '"flagquantum-cpu","flagquantum-bw1100-cpu"]'
            ),
            FULL_CPU_ROUTE.replace(
                '"flagquantum-cpu"]', '"flagquantum-cpu","flagquantum-mc550-cpu"]'
            ),
            FULL_CPU_ROUTE.replace(
                '"flagquantum-cpu"]', '"flagquantum-cpu","flagquantum-core-qualified"]'
            ),
            FULL_CPU_ROUTE.replace('"flagquantum-cpu"]', '"flagquantum-cpu-general"]'),
            expected.replace("flagquantum-a100-cpu", "flagquantum-a100-cpu-entry"),
            expected.replace("flagquantum-a100-cpu", "flagquantum-cpu-general"),
            *(
                expected.replace("flagquantum-a100-cpu", label)
                for label in _inventoried_r300_labels()
            ),
        )
        steps = job["steps"]
        for step in steps:
            if str(step.get("uses", "")).startswith("actions/setup-python@"):
                assert "cache" not in step.get("with", {})
        if any(
            str(step.get("uses", "")).startswith("actions/setup-python@")
            for step in steps
        ):
            isolated = next(
                index
                for index, step in enumerate(steps)
                if step.get("uses") == "./.github/actions/isolated-python"
            )
            assert not any(
                "pip install" in str(step.get("run", "")) for step in steps[:isolated]
            )
    assert "pull_request_target" not in (document.get("on") or document.get(True, {}))


def test_pool_validation_covers_every_cpu_slot_and_eight_gpu_ranks() -> None:
    document = yaml.safe_load((WORKFLOWS / "local-gpu.yml").read_text())
    cpu = document["jobs"]["validate-cpu-pool"]
    assert cpu["strategy"]["matrix"]["slot"] == [
        f"cpu{index:02d}" for index in range(1, 17)
    ]
    assert "${{ matrix.slot }}" in cpu["runs-on"]
    gpu = document["jobs"]["validate-eight-gpus"]
    assert "flagquantum-a100" in gpu["runs-on"]
    assert gpu["concurrency"]["group"] == "flagquantum-accelerator-a100"
    commands = "\n".join(step.get("run", "") for step in gpu["steps"])
    assert "--nproc-per-node=8" in commands
    assert "statevector_forward_executor.py --backend nccl" in commands
    assert "statevector_reverse_executor.py --backend nccl" in commands


def test_trusted_cpu_jobs_and_matrix_legs_do_not_share_hosted_buckets() -> None:
    groups: set[str] = set()
    for workflow_index, workflow in enumerate(("ci.yml", "pre-commit.yaml")):
        jobs = yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"]
        for name, job in jobs.items():
            if not any(
                label in str(job.get("runs-on", ""))
                for label in (
                    "flagquantum-a100-cpu",
                    "flagquantum-cpu-general",
                    "fromJSON(",
                    "flagcicd-r300-",
                )
            ):
                continue
            if name in {"plan", "ci-complete"}:
                assert "concurrency" not in job
                continue
            prefix = (
                "self-hosted"
                if ("flagcicd-r300-" in job["runs-on"] or "fromJSON(" in job["runs-on"])
                else "a100-cpu"
            )
            if name in {"distributed-cpu", "pr-focused-tests"}:
                prefix = "self-hosted"
            if name == "graphviz-render":
                prefix = "a100-cpu"
            stable_key = (
                "matrix.shard"
                if name == "ftqc-reference"
                else "strategy.job-index || 0"
            )
            guard = (
                "needs.prepare-source.outputs.cpu-runner == 'self-hosted'"
                if "needs.prepare-source.outputs.cpu-runner" in job["runs-on"]
                else "github.event_name != 'pull_request' || "
                "github.event.pull_request.head.repo.full_name == github.repository"
            )
            selector = (
                "${{ (" + guard + ") "
                f"&& format('{prefix}-{{0}}-{name}-{{1}}', "
                f"github.run_id, {stable_key}) || 'gh' }}"
            )
            template = job["concurrency"]["group"]
            assert selector in template
            matrix = job.get("strategy", {}).get("matrix", {})
            if matrix == "${{ fromJSON(needs.coverage-plan.outputs.matrix) }}":
                matrix = {
                    "include": [
                        {"shard": i, "hosted-bucket": i % 8} for i in range(256)
                    ]
                }
            if matrix == "${{ fromJSON(needs.plan.outputs.focused-matrix) }}":
                matrix = {"include": [{"hosted-bucket": i} for i in range(5)]}
            rows = matrix.get("include") or [
                dict(zip(matrix, values, strict=True))
                for values in product(*matrix.values())
            ]
            # GitHub run IDs are globally unique, including across workflows.
            for run_id in (100 + 2 * workflow_index, 101 + 2 * workflow_index):
                for index, row in enumerate(rows):
                    stable_value = row["shard"] if name == "ftqc-reference" else index
                    group = template.replace(
                        selector, f"a100-cpu-{run_id}-{name}-{stable_value}"
                    )
                    group = group.replace(
                        "${{ github.event.pull_request.number || github.ref_name }}",
                        "659",
                    )
                    for key, value in row.items():
                        group = group.replace("${{ matrix." + key + " }}", str(value))
                    assert "${{" not in group
                    assert group not in groups, f"Unrelated CPU work shares {group}"
                    groups.add(group)
    assert len(groups) > 32, "Exercise more jobs than the 16-runner CPU pool"


def test_dependency_matrix_seeds_its_requested_torch_version() -> None:
    document = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    steps = document["jobs"]["dependency-bounds"]["steps"]
    isolated = next(
        step
        for step in steps
        if step.get("uses") == "./.github/actions/isolated-python"
    )
    assert isolated["with"]["torch-spec"] == "${{ matrix.torch }}"


def test_dependency_matrix_separates_cpu_wheels_from_ordinary_dependencies() -> None:
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    steps = jobs["dependency-bounds"]["steps"]
    installation = next(
        index
        for index, step in enumerate(steps)
        if step.get("uses") == "./.github/actions/install-cpu-torch"
    )
    assert steps[installation]["with"]["torch-spec"] == "${{ matrix.torch }}"
    assert "--upgrade pip" in steps[installation - 1]["run"]
    assert len(jobs["dependency-bounds"]["strategy"]["matrix"]["include"]) == 7


def test_portable_cpu_work_uses_general_or_validated_scale_sets() -> None:
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    portable = {
        "dependency-bounds",
        "cpu-core-3-12",
    }
    for name in portable:
        job = jobs[name]
        if name == "dependency-bounds":
            assert job["runs-on"] == (
                "${{ (needs.prepare-source.outputs.cpu-runner == 'self-hosted') "
                "&& 'flagquantum-bw1100-cpu' || 'ubuntu-latest' }}"
            )
            isolated = next(
                step
                for step in job["steps"]
                if step.get("uses") == "./.github/actions/isolated-python"
            )
            assert isolated["with"]["inherit-installed-dependencies"] == "false"
            installation = next(
                step
                for step in job["steps"]
                if step.get("name") == "Install project within the selected Torch bound"
            )
            assert installation["env"]["FQ_TORCH_SPEC"] == "${{ matrix.torch }}"
            assert "--constraint" in installation["run"]
            assert "--no-deps" not in installation["run"]
        else:
            assert any(
                f"'{label}'" in job["runs-on"]
                for label in {"flagquantum-cpu-general", *_inventoried_r300_labels()}
            ), name
        assert "flagquantum-a100-cpu" not in job["runs-on"], name
        if "flagcicd-r300-" not in job["runs-on"]:
            assert not any(
                str(step.get("uses", "")).startswith("actions/checkout@")
                for step in job["steps"]
            ), f"{name} must not need A800's unavailable HTTPS checkout"
    # Long suites and cache-dependent Triton setup use the isolated CPU pool;
    # the other portable environment checks stay on the general pool.
    for name in (
        "distributed-cpu-shard",
        "triton-optional",
    ):
        job = jobs[name]
        labels = '["self-hosted","linux","x64","flagquantum-cpu"]'
        if name == "distributed-cpu-shard":
            labels = (
                '["self-hosted","linux","x64","flagquantum-cpu",'
                '"flagquantum-core-qualified"]'
            )
        if name == "triton-optional":
            # The generic CPU label also exists on legacy A800 hosts without
            # the provisioned MC550 wheel directories and network path.
            labels = '["self-hosted","linux","x64","flagquantum-cpu","flagquantum-mc550-cpu"]'
        assert f"'{labels}'" in job["runs-on"]
        assert (
            "needs.prepare-source.outputs.cpu-runner == 'self-hosted'" in job["runs-on"]
        )
        assert "'[\"ubuntu-latest\"]'" in job["runs-on"]
        assert not any(
            str(step.get("uses", "")).startswith("actions/checkout@")
            for step in job["steps"]
        )
    assert any(
        step.get("run") == "python -I tools/ci/ci_cpu_budget.py --dedicated"
        for step in jobs["distributed-cpu-shard"]["steps"]
    )
    # CUDA-Q stays hosted because cold SDK downloads time out on the shared pool.
    assert jobs["cudaq-optional"]["runs-on"] == "ubuntu-latest"
    assert jobs["quality"]["runs-on"] == "ubuntu-latest"
    assert any(
        step.get("with", {}).get("fetch-depth") == 0
        for step in jobs["quality"]["steps"]
    ), "Evidence provenance still needs full Git history"

    assert jobs["qiskit-optional"]["runs-on"] == "ubuntu-latest"
    assert jobs["qiskit-optional"]["concurrency"]["group"] == "flagquantum-gh-4"
    for name in ("distributed-cpu", "ci-complete"):
        assert jobs[name]["runs-on"] == PORTABLE_SAME_REPO_ROUTE
        assert jobs[name]["permissions"] == {}
    assert "concurrency" not in jobs["ci-complete"]

    assert jobs["supply-chain"]["runs-on"] == "ubuntu-latest"
    assert jobs["supply-chain"]["concurrency"] == {
        "group": "flagquantum-gh-2",
        "queue": "max",
    }


def test_network_dependent_sdks_do_not_wait_for_the_preinstalled_pool() -> None:
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    core_groups = {
        jobs[name]["concurrency"]["group"]
        for name in ("cpu-runtime", "cpu-core-3-12-tests", "cpu-core")
    }

    for name in (
        "cirq-optional",
        "azure-optional",
        "braket-optional",
        "pennylane-optional",
        "qiskit-compat",
    ):
        job = jobs[name]
        assert job["runs-on"] == "ubuntu-latest"
        assert job["concurrency"]["group"] not in core_groups
        assert job["concurrency"]["group"] in {
            "flagquantum-gh-1",
            "flagquantum-gh-2",
            "flagquantum-gh-4",
            "flagquantum-gh-7",
        }
        assert job["timeout-minutes"] <= 30
        assert not any(
            step.get("continue-on-error")
            and step.get("id")
            not in ("source-incremental-download", "source-full-download")
            for step in job["steps"]
        )

    jax = jobs["jax-optional"]
    assert jax["runs-on"] == QUALIFIED_CPU_ROUTE
    assert jax["needs"] == ["plan", "prepare-source"]
    assert any(
        step.get("uses") == "./.github/actions/offline-cpu"
        and step["if"] == "runner.environment == 'self-hosted'"
        and step["with"]["profile"] == "coverage-py3.12"
        for step in jax["steps"]
    )
    assert not any("pip download" in step.get("run", "") for step in jax["steps"])


def test_focused_cpu_uses_the_portable_pool_and_verified_source() -> None:
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    focused = jobs["pr-focused-tests"]
    assert focused["runs-on"] == FOCUSED_CPU_ROUTE
    assert focused["needs"] == ["plan", "prepare-source"]
    assert focused["permissions"] == {
        "contents": "read",
        "actions": "read",
        "packages": "read",
    }
    assert any(
        step.get("uses") == "./.github/actions/offline-cpu"
        and step["if"] == "runner.environment == 'self-hosted' && matrix.locked"
        and step["with"]["profile"] == "coverage-py3.12"
        for step in focused["steps"]
    )
    assert not any(
        str(step.get("uses", "")).startswith("actions/checkout@")
        for step in focused["steps"]
    )
    assert any(
        step.get("name") == "Restore and verify this run's exact source commit"
        and 'test "$sha" = "$GITHUB_SHA"' in step["run"]
        for step in focused["steps"]
    )


def test_sdk_jobs_use_accepted_fixed_capacity() -> None:
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    for name in ("qiskit-compat", "cirq-optional", "braket-optional"):
        job = jobs[name]
        assert job["runs-on"] == "ubuntu-latest"
        assert "ubuntu-latest" in job["runs-on"]
        assert job["timeout-minutes"] == 30
        assert job["env"]["MAX_JOBS"] == "2"
        installer = next(
            step
            for step in job["steps"]
            if step.get("uses") == "./.github/actions/install-cpu-torch"
        )
        assert installer["timeout-minutes"] == 8
        assert not any(
            step.get("continue-on-error")
            and step.get("id")
            not in ("source-incremental-download", "source-full-download")
            for step in job["steps"]
        ), "SDK preparation must fail closed"


def test_sdk_jobs_retain_native_preflight_before_certification() -> None:
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    for name in ("qiskit-compat", "cirq-optional", "braket-optional"):
        steps = jobs[name]["steps"]
        index = next(
            index
            for index, step in enumerate(steps)
            if step.get("name") == "Validate the CPU runtime before SDK certification"
        )
        assert "adjoint.native_cpu_adjoint_available()" in steps[index]["run"]
        assert (
            "tests/test_native_circuit.py tests/test_backends.py tests/smoke/test_smoke_baseline.py -q"
            in steps[index]["run"]
        )
        sdk = name.removesuffix("-optional").removesuffix("-compat")
        assert any(
            f"python {source_path(ROOT, f'tools/check_{sdk}_interop_contract.py').relative_to(ROOT).as_posix()}"
            in step.get("run", "")
            for step in steps[index + 1 :]
        )


def test_r300_manual_diagnostics_remain_available() -> None:
    workflow = yaml.safe_load((WORKFLOWS / "r300-validation.yml").read_text())
    assert _inventoried_r300_labels() == {
        f"flagcicd-r300-cpu{i:02}" for i in range(1, 17)
    }
    assert workflow["jobs"]["resources"]["strategy"]["max-parallel"] == 4
    assert workflow["jobs"]["resources"]["timeout-minutes"] == 5


def test_r300_is_not_a_dependency_of_pr_source_preparation() -> None:
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    assert "r300-routes" not in jobs["prepare-source"]["outputs"]
    assert not any(
        "r300_pool.py" in step.get("run", "")
        for step in jobs["prepare-source"]["steps"]
    )
    assert all(
        "flagcicd-r300-" not in str(job.get("runs-on", ""))
        and "outputs.r300-routes" not in str(job.get("runs-on", ""))
        for job in jobs.values()
    )


@pytest.mark.parametrize(
    ("job", "profile"),
    [
        ("cpu-core", "core-py${{ matrix.python-version }}"),
        ("cpu-core-3-12-tests", "core-py3.12"),
        ("cpu-runtime", "core-py3.12"),
        ("coverage-shard", "coverage-py3.12"),
    ],
)
def test_cpu_suites_attach_the_locked_image(job: str, profile: str) -> None:
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    suite = jobs[job]
    if job == "cpu-runtime":
        assert "matrix.runner" in suite["runs-on"]
        assert all("runner" in row for row in suite["strategy"]["matrix"]["include"])

    steps = suite["steps"]
    attach = next(
        step for step in steps if step.get("uses") == "./.github/actions/offline-cpu"
    )
    assert "if" not in attach
    assert (
        attach["with"]["require-cached"] == "${{ runner.environment == 'self-hosted' }}"
    )
    assert attach["with"]["profile"] == profile
    assert attach["with"]["registry-token"] == "${{ github.token }}"
    assert not any(
        "setup-python" in step.get("uses", "") or "pip install" in step.get("run", "")
        for step in steps
    )


def test_core_routes_verify_their_actual_qualified_recipient_before_image_attach() -> (
    None
):
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    record = json.loads(
        (
            ROOT / "docs/development/migration/ci-cpu-cache-qualification.json"
        ).read_text()
    )
    core_route = FULL_CPU_ROUTE.replace(
        '"flagquantum-cpu"]', '"flagquantum-cpu","flagquantum-core-qualified"]'
    )
    for name, key, values, profile in (
        (
            "cpu-core",
            "python-version",
            ["3.10", "3.11"],
            "core-py${{ matrix.python-version }}",
        ),
        ("cpu-core-3-12-tests", "shard", list(range(8)), "core-py3.12"),
    ):
        job = jobs[name]
        assert job["strategy"]["matrix"] == {key: values}
        assert "name" not in job
        assert " ".join(job["runs-on"].split()) == core_route
        steps = job["steps"]
        qualification_index = next(
            index
            for index, step in enumerate(steps)
            if step.get("name")
            == "Verify the selected Core pool recipient qualification"
        )
        attach_index = next(
            index
            for index, step in enumerate(steps)
            if step.get("uses") == "./.github/actions/offline-cpu"
        )
        assert qualification_index < attach_index
        qualification = steps[qualification_index]
        if name == "cpu-core":
            assert qualification["env"]["FQ_CPU_PROFILE"] == profile
            assert qualification["run"] == (
                "python3 -I tools/ci/ci_cpu_cache_qualification.py "
                '--profile "$FQ_CPU_PROFILE"'
            )
        else:
            assert "env" not in qualification
            assert qualification["run"] == (
                "python3 -I tools/ci/ci_cpu_cache_qualification.py "
                "--profile core-py3.12"
            )
    slots = record["qualified_slots"]
    assert len({row["runner"] for row in slots}) == len(slots)
    assert sum(row["runner"].startswith("fq-bw1100-") for row in slots) == 126
    assert any(row["runner"].startswith("fq-mc550-") for row in slots)
    pilots = {
        "fq-h100-2-1-cpu03": 149778542791,
        "fq-h800-27-1-cpu01": 149778542539,
    }
    other_slots = [
        row
        for row in slots
        if not row["runner"].startswith(("fq-bw1100-", "fq-mc550-"))
    ]
    assert {row["runner"]: row["job"] for row in other_slots} == pilots
    assert all(
        row["run"] == 48724473156
        and row["selector"] == f'{row["runner"]}-cache-validation'
        for row in other_slots
    )


def test_runtime_partitions_share_qualified_capacity_and_retain_validated_recipients() -> (
    None
):
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    rows = jobs["cpu-runtime"]["strategy"]["matrix"]["include"]
    assert [row["shard"] for row in rows] == list(range(128))
    assert all(
        row["hosted-bucket"] == (4 if row["shard"] % 8 == 5 else row["shard"] % 8)
        for row in rows
    )
    assert all(row["hosted-bucket"] != 5 for row in rows)
    expected = {
        30: "fq-bw1100-16-cpu15-validation",
        31: "fq-bw1100-2-cpu14-validation",
    }
    assert {index: rows[index]["runner"] for index in expected} == expected
    bw17_overflow = {38, 46, 54, 62, 70, 78, 86, 94, 102, 110, 118, 126}
    pooled = set(range(30)) | {47, 68, 69, 85, 96, 124} | bw17_overflow
    assert {
        row["shard"] for row in rows if row["runner"] == "flagquantum-core-qualified"
    } == pooled
    recipients = [row["runner"] for row in rows if row["shard"] not in pooled]
    assert len(set(recipients)) == len(recipients) == 80
    record = json.loads(
        (
            ROOT / "docs/development/migration/ci-cpu-cache-qualification.json"
        ).read_text()
    )
    assert set(recipients) <= {row["selector"] for row in record["qualified_slots"]}
    for name in ("cpu-core", "cpu-core-3-12-tests"):
        assert all(value not in jobs[name]["runs-on"] for value in expected.values())
    coverage = (ROOT / "tools/ci/ci_coverage_plan.py").read_text()
    assert all(value not in coverage for value in expected.values())


def test_full_older_python_selections_cover_all_sixteen_shards_on_qualified_pool() -> (
    None
):
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    job = jobs["cpu-core-integration-tests"]
    rows = job["strategy"]["matrix"]["include"]
    assert {(row["python-version"], row["shard"]) for row in rows} == set(
        product(("3.10", "3.11"), range(32))
    )
    assert len(rows) == 64
    assert not any("runner" in row for row in rows)
    assert job["runs-on"] == FULL_CPU_ROUTE.replace(
        '"flagquantum-cpu"]', '"flagquantum-cpu","flagquantum-core-qualified"]'
    )
    assert "cpu-core-integration-tests" in jobs["ci-complete"]["needs"]
    assert "if" in job
    assert (
        "contains(fromJSON(needs.plan.outputs.jobs || '[]'), 'cpu-core-integration-tests')"
        in job["if"]
    )
    attach = next(
        step
        for step in job["steps"]
        if step.get("uses") == "./.github/actions/offline-cpu"
    )
    qualification = next(
        step
        for step in job["steps"]
        if step.get("name") == "Verify the selected Core pool recipient qualification"
    )
    assert attach["with"]["profile"] == "core-py${{ matrix.python-version }}"
    assert (
        attach["with"]["require-cached"] == "${{ runner.environment == 'self-hosted' }}"
    )
    assert qualification["env"]["FQ_CPU_PROFILE"] == (
        "core-py${{ matrix.python-version }}"
    )


@pytest.mark.parametrize(
    "workflow,name",
    [
        ("ci.yml", "plan"),
        ("ci.yml", "pre-commit"),
        ("ci.yml", "prepare-source"),
        ("local-gpu.yml", "plan"),
        ("local-gpu.yml", "prepare-source"),
        ("pre-commit.yaml", "pre-commit"),
        ("main-smoke.yml", "installed-wheel-smoke"),
    ],
)
def test_linux_prerequisites_keep_forks_off_private_cpu_runners(
    workflow: str, name: str
) -> None:
    document = yaml.safe_load((WORKFLOWS / workflow).read_text())
    job = document["jobs"][name]
    uses_entry_pool = name == "plan"
    if uses_entry_pool:
        assert job["runs-on"] == ENTRY_SAME_REPO_ROUTE
    if name == "prepare-source":
        assert job["runs-on"] == "ubuntu-latest"
        if workflow == "local-gpu.yml":
            assert (
                job["concurrency"]["group"]
                == "flagquantum-gpu-source-${{ github.run_id }}"
            )
        else:
            assert job["concurrency"]["group"].endswith(
                "&& 'flagquantum-gh-pr-source' || 'flagquantum-gh-5' }}"
            )
        assert job["env"]["GIT_CONFIG_COUNT"] == "1"
        assert job["env"]["GIT_CONFIG_KEY_0"] == "http.version"
        assert job["env"]["GIT_CONFIG_VALUE_0"] == "HTTP/1.1"
    elif workflow == "main-smoke.yml":
        assert job["runs-on"] == "ubuntu-22.04"
    elif not uses_entry_pool:
        assert job["runs-on"] == "ubuntu-latest"
        if name == "pre-commit":
            if workflow == "ci.yml":
                assert job["needs"] == "plan"
                assert job["concurrency"]["group"].endswith(
                    "&& 'flagquantum-gh-pr-hygiene' || 'flagquantum-gh-5' }}"
                )
            else:
                assert job["concurrency"]["group"] == "flagquantum-gh-5"
    assert "pull_request_target" not in document.get("on", document.get(True, {}))
    if name != "plan" or workflow == "local-gpu.yml":
        assert job["concurrency"]["queue"] == "max"
    assert not job.get("continue-on-error", False)
    if name == "prepare-source":
        assert job["timeout-minutes"] == 30
    else:
        assert job["timeout-minutes"] <= 15
    steps = job["steps"]
    checkout = next(
        index
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert steps[checkout]["with"]["persist-credentials"] is False
    if name == "plan":
        assert steps[checkout]["with"]["path"] == "fq-ci-plan"
        assert steps[checkout]["with"]["fetch-depth"] == 1
        expected_paths = (
            {".github/workflows", "contracts", "tests", "tools/ci"}
            if workflow == "ci.yml"
            else {"tools/ci"}
        )
        assert set(steps[checkout]["with"]["sparse-checkout"].split()) == expected_paths
        assert steps[checkout + 1]["working-directory"] == "fq-ci-plan"
        return
    if workflow == "ci.yml":
        assert steps[checkout]["with"]["fetch-depth"] == 16
    clearing = "\n".join(step.get("run", "") for step in steps[:checkout])
    assert "git sparse-checkout disable" in clearing
    assert "rm -f .git/info/sparse-checkout" in clearing
    assert "git config --local --unset core.sparseCheckout" in clearing
    if workflow == "ci.yml":
        assert (
            'git config --local remote.origin.url "https://github.com/${{ github.repository }}"'
            in clearing
        )
    for index, step in enumerate(steps):
        if str(step.get("uses", "")).startswith("actions/setup-python@"):
            assert "cache" not in step.get("with", {})
            assert steps[index + 1]["uses"] == "./.github/actions/isolated-python"


@pytest.mark.parametrize(
    "workflow,name",
    [
        ("ci.yml", "prepare-source"),
        ("local-gpu.yml", "prepare-source"),
    ],
)
def test_api_source_bootstrap_preserves_checkout_fallback(
    workflow: str, name: str
) -> None:
    jobs = yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"]
    steps = jobs[name]["steps"]
    bootstrap = next(step for step in steps if step.get("id") == "archive-source")
    expected_guard = "runner.environment == 'self-hosted'"
    if workflow == "local-gpu.yml":
        expected_guard += " && (!inputs.revision || inputs.revision == github.sha)"
    assert bootstrap["if"] == expected_guard
    assert bootstrap["continue-on-error"] is True
    assert bootstrap["timeout-minutes"] == 20
    assert jobs[name]["timeout-minutes"] - bootstrap["timeout-minutes"] == 10
    checkout = next(
        step for step in steps if "actions/checkout@" in step.get("uses", "")
    )
    assert checkout["if"] == "steps.archive-source.outcome != 'success'"
    commands = bootstrap["run"]
    assert 'digest.hexdigest() != metadata["oid"]' in commands
    assert 'len(code) != metadata["byteSize"]' in commands
    assert "GITHUB_GRAPHQL_URL" in commands
    assert 'metadata["isBinary"] or metadata["isTruncated"]' in commands
    expected_permissions = {"contents": "read"}
    if workflow == "ci.yml":
        expected_permissions["actions"] = "read"
    assert jobs[name]["permissions"] == expected_permissions
    assert commands.index("digest.hexdigest()") < commands.index("runpy.run_path")


def test_image_provisioning_keeps_credentials_off_the_import_hosts() -> None:
    document = yaml.safe_load((WORKFLOWS / "prewarm-ci-cpu.yml").read_text())
    export = document["jobs"]["export"]
    assert (
        export["if"]
        == "github.event_name == 'workflow_dispatch' && inputs.export-bundle"
    )
    assert "pull_request_target" not in document.get("on", document.get(True, {}))
    assert export["runs-on"] == "ubuntu-latest"
    assert export["concurrency"] == {"group": "flagquantum-gh-6", "queue": "max"}
    imported = document["jobs"]["prewarm"]
    assert imported["needs"] == "export"
    assert "flagquantum-cpu" in imported["runs-on"]
    assert imported["strategy"]["matrix"]["host"] == (
        '${{ fromJSON(inputs.runner-labels || \'["a800-171","a800-172"]\') }}'
    )
    dispatch = document[True]["workflow_dispatch"]["inputs"]
    assert dispatch["runner-labels"]["default"] == '["a800-171","a800-172"]'
    assert dispatch["runner-labels"]["type"] == "string"
    assert "head.repo.full_name == github.repository" in imported["if"]
    assert "needs.export.result == 'skipped'" in imported["if"]
    commands = "\n".join(step.get("run", "") for step in imported["steps"])
    assert 'docker image inspect "$archive_digest"' in commands
    assert "--pull never --network none" in commands
    assert "docker login" not in commands
    assert "docker pull" not in commands
    assert not any(
        "download-artifact" in step.get("uses", "")
        or "FQ_REGISTRY_TOKEN" in step.get("env", {})
        for step in imported["steps"]
    )


def test_quality_capacity_is_independent_of_platform_and_package_builds() -> None:
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    quality_group = jobs["quality"]["concurrency"]["group"]
    platform = jobs["release-wheel-platform"]
    platform_groups = {
        platform["concurrency"]["group"].replace(
            "${{ matrix.hosted-bucket }}", str(row["hosted-bucket"])
        )
        for row in platform["strategy"]["matrix"]["include"]
    }
    package_groups = {
        jobs[name]["concurrency"]["group"]
        for name in (
            "package-manylinux",
            "package-installed",
            "package-qec-installed",
        )
    }
    build_groups = platform_groups | package_groups
    assert jobs["package"]["concurrency"]["group"] == (
        "${{ (github.event_name == 'pull_request' && needs.plan.outputs.full != 'true') "
        "&& 'flagquantum-gh-5' || 'flagquantum-gh-4' }}"
    )
    assert len(build_groups) == 2
    assert "flagquantum-gh-5" not in build_groups
    assert quality_group not in build_groups
    assert build_groups <= {f"flagquantum-gh-{slot}" for slot in range(8)}
