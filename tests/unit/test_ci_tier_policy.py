from pathlib import Path

import pytest

from tools.ci.ci_tier import CI_TIERS, main

pytestmark = pytest.mark.unit


def test_ci_tiers_define_commands_and_triggers():
    expected = {
        "pr-default",
        "pr-runtime",
        "pr-ftqc-reference",
        "pr-graphviz",
        "pr-distributed",
        "nightly",
        "gpu-scheduled",
        "multinode-scheduled",
        "release",
    }
    assert set(CI_TIERS) == expected
    for tier in CI_TIERS.values():
        assert tier.trigger
        assert tier.proves
        assert tier.does_not_prove
        assert tier.commands
        assert all(command for command in tier.commands)


def test_default_pr_stays_fast_and_local():
    lines = CI_TIERS["pr-default"].command_lines()
    assert lines == (
        "python -m pytest -m (smoke or unit) and not ftqc_reference and not graphviz_render -q",
    )
    joined = "\n".join(lines)
    assert "distributed_cpu" not in joined
    assert "distributed_accel" not in joined
    assert "distributed_multinode" not in joined
    assert "benchmark" not in joined
    assert "scalability" not in joined


def test_runtime_pr_tier_uses_seeded_integration_marker():
    lines = CI_TIERS["pr-runtime"].command_lines()
    assert lines == (
        "python -m pytest -m integration and not ftqc_reference and not slow and not graphviz_render -q",
    )
    assert "integration marker" in CI_TIERS["pr-runtime"].proves
    assert "reference-only environments" in CI_TIERS["pr-runtime"].proves
    assert "FTQC reference comparisons" in CI_TIERS["pr-runtime"].does_not_prove
    reference = CI_TIERS["pr-ftqc-reference"].command_lines()
    assert reference == (
        "python -m pytest -m ftqc_reference and not graphviz_render -q",
    )


def test_distributed_pr_tier_is_contract_not_scalability_evidence():
    tier = CI_TIERS["pr-distributed"]
    lines = tier.command_lines()
    assert "python -m pytest -m distributed_cpu -q" in lines
    assert "python -m pytest -m benchmark_contract or release_gate -q" in lines
    assert "not release evidence" in tier.does_not_prove
    assert "scalability" in tier.does_not_prove


def test_scheduled_hardware_tiers_do_not_block_default_pr():
    assert CI_TIERS["pr-default"].blocks_default_pr is True
    assert CI_TIERS["gpu-scheduled"].blocks_default_pr is False
    assert CI_TIERS["multinode-scheduled"].blocks_default_pr is False
    assert CI_TIERS["gpu-scheduled"].command_lines() == (
        "python -m pytest -m distributed_accel and gpu -q",
        "python -m pytest -m triton and gpu -q",
    )

    # This tier used to select `distributed_multinode`, which no test carries:
    # the seven tests that did carry it need a launcher rather than a second
    # node and were renamed to `distributed_launch`. Selecting an empty marker
    # reports success having executed nothing, so the tier drives the two-node
    # lane directly instead, once per sharded workload.
    # Each command names the route rather than leaving it to NCCL and asks for
    # the measured leg. A lane that let the transport be chosen could record a
    # socket run and leave the fabric untested while looking like a pass, and a
    # lane that skipped the measurement would record one unsynchronized reading
    # as the whole performance result.
    def command(probe: str, report: str) -> str:
        return (
            "python tools/validation/multinode_launch_plan.py --run"
            + (f" --probe {probe}" if probe else "")
            + " --staging /nfs/fq-multinode-tier"
            " --checkpoint-directory /nfs/fq-multinode-tier-checkpoints"
            f" --report-directory {report}"
            " --interface ens22f0 --transport rdma --measure"
        )

    assert CI_TIERS["multinode-scheduled"].command_lines() == (
        command("", "hardware-run"),
        command("mps", "hardware-run-mps"),
        command("tn", "hardware-run-tn"),
    )


def test_release_tier_runs_fail_closed_benchmark_audits():
    lines = CI_TIERS["release"].command_lines()
    assert "python -m pytest -m not scalability -q" in lines
    assert "python benchmarks/audit_results.py --input artifacts/benchmarks" in lines
    assert (
        "python benchmarks/audit_results.py --input artifacts/benchmarks/scalability --require-scalability"
        in lines
    )


def test_ci_tier_commands_preserve_arg_boundaries_and_python_substitution():
    for tier in CI_TIERS.values():
        for command in tier.commands:
            assert command[0] == "{python}", tier.name
            assert all(token for token in command), tier.name
            assert not any(
                token in {"&&", "||", "|", ";"} for token in command
            ), tier.name
            benchmark_scripts = [
                token
                for token in command
                if token.startswith("benchmarks/") and token.endswith(".py")
            ]
            if benchmark_scripts:
                assert benchmark_scripts == ["benchmarks/audit_results.py"], tier.name

        rendered = tier.rendered_commands("PYTHON_EXE")
        assert all(command[0] == "PYTHON_EXE" for command in rendered), tier.name


def test_nightly_tier_excludes_hardware_multinode_scalability_and_benchmark_contracts():
    lines = CI_TIERS["nightly"].command_lines()
    assert lines == (
        "python -m pytest -m not benchmark_contract and not scalability and not distributed_multinode and not distributed_accel and not gpu and not graphviz_render -q",
    )
    line = lines[0]
    assert "not benchmark_contract" in line
    assert "not scalability" in line
    assert "not distributed_multinode" in line
    assert "not distributed_accel" in line
    assert "not gpu" in line
    assert "not graphviz_render" in line


def test_docs_ci_matrix_matches_script_tiers_and_fail_closed_boundaries():
    text = Path("docs/development/TESTING.md").read_text(encoding="utf-8")

    for tier_name in CI_TIERS:
        assert f"python tools/ci/ci_tier.py {tier_name}" in text
    assert "explicit accelerator runner" in text
    assert "explicit rank placement" in text
    assert "not scalability evidence" in text
    assert "fail-closed" in text
    assert "Release" in text


def test_ci_tier_cli_lists_and_dry_runs_without_executing(capsys):
    assert main(["--list"]) == 0
    list_output = capsys.readouterr().out
    for tier_name in CI_TIERS:
        assert tier_name in list_output

    assert main(["pr-distributed", "--dry-run", "--python", "PYTHON_EXE"]) == 0
    dry_run_output = capsys.readouterr().out
    assert "+ PYTHON_EXE -m pytest -m distributed_cpu -q" in dry_run_output
    assert (
        "+ PYTHON_EXE -m pytest -m benchmark_contract or release_gate -q"
        in dry_run_output
    )


@pytest.mark.parametrize(
    ("index", "marker", "shards"),
    [(0, "distributed_cpu", 4), (1, "benchmark_contract or release_gate", 2)],
)
def test_ci_tier_partitions_preserve_the_original_selection(
    index: int, marker: str, shards: int, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "pr-distributed",
                "--dry-run",
                "--python",
                "PYTHON_EXE",
                "--command-index",
                str(index),
                "--shard-count",
                str(shards),
                "--shard-index",
                "1",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert output.count("+ PYTHON_EXE -m pytest") == 1
    assert f"-m {marker} -q" in output
    assert (
        f"-p tools.ci.pytest_shard --fq-shard-count {shards} --fq-shard-index 1"
        in output
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["pr-distributed", "--command-index", "2"],
        ["pr-distributed", "--shard-count", "0"],
        ["pr-distributed", "--shard-count", "2", "--shard-index", "2"],
        ["release", "--command-index", "1", "--shard-count", "2"],
    ],
)
def test_ci_tier_rejects_invalid_partitions(arguments: list[str]) -> None:
    assert main(arguments) == 2
