"""The isolated Graphviz renderer uses one pinned and bounded installation."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.ci import ci_graphviz

pytestmark = pytest.mark.unit


def test_platform_mapping_is_explicit_and_checksummed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = {
        ("Linux", "x86_64"): (
            "linux-64",
            "701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd",
        ),
        ("Darwin", "arm64"): (
            "osx-arm64",
            "c547639f5caf742236641c362746abb4a3505774753ecd08fe341643670c4c01",
        ),
    }
    for (system, machine), distribution in expected.items():
        monkeypatch.setattr(
            ci_graphviz.platform, "system", lambda system=system: system
        )
        monkeypatch.setattr(
            ci_graphviz.platform, "machine", lambda machine=machine: machine
        )
        assert ci_graphviz._distribution() == distribution

    monkeypatch.setattr(ci_graphviz.platform, "system", lambda: "Windows")
    monkeypatch.setattr(ci_graphviz.platform, "machine", lambda: "AMD64")
    with pytest.raises(ValueError, match="supports Linux x86_64 and macOS arm64"):
        ci_graphviz._distribution()


def test_micromamba_uses_the_versioned_official_binary_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    digest = ci_graphviz._DISTRIBUTIONS[("linux", "x86_64")][1]
    downloads: list[tuple[str, Path, str]] = []
    monkeypatch.setattr(
        ci_graphviz,
        "_distribution",
        lambda: ("linux-64", digest),
    )

    def download(url: str, destination: Path, expected_digest: str) -> None:
        downloads.append((url, destination, expected_digest))
        destination.write_bytes(b"binary")

    monkeypatch.setattr(ci_graphviz, "_download", download)
    binary = ci_graphviz._ensure_micromamba(cache)

    assert binary == cache / "micromamba"
    assert binary.stat().st_mode & 0o777 == 0o755
    assert downloads == [
        (
            "https://github.com/mamba-org/micromamba-releases/releases/download/"
            "2.10.0-0/micromamba-linux-64",
            binary,
            digest,
        )
    ]


def test_supplied_micromamba_is_digest_verified_and_avoids_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    source = tmp_path / "micromamba"
    source.write_bytes(b"verified binary")
    digest = ci_graphviz._digest(source)
    monkeypatch.setattr(
        ci_graphviz,
        "_distribution",
        lambda: ("linux-64", digest),
    )
    monkeypatch.setattr(
        ci_graphviz,
        "_download",
        lambda *arguments: pytest.fail("supplied micromamba must not be downloaded"),
    )

    binary = ci_graphviz._ensure_micromamba(cache, source)

    assert binary.read_bytes() == source.read_bytes()
    assert binary.stat().st_mode & 0o777 == 0o755


def test_supplied_micromamba_fails_closed_on_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "micromamba"
    source.write_bytes(b"unexpected binary")
    monkeypatch.setattr(
        ci_graphviz,
        "_distribution",
        lambda: ("linux-64", "0" * 64),
    )

    with pytest.raises(ValueError, match="Supplied micromamba SHA-256 mismatch"):
        ci_graphviz._ensure_micromamba(tmp_path / "cache", source)

    assert not (tmp_path / "cache/micromamba").exists()


class _Response:
    def __init__(self, body: bytes, length: int | None = None) -> None:
        self._body = body
        self.headers = {} if length is None else {"Content-Length": str(length)}

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *arguments: object) -> None:
        return None

    def read(self, size: int) -> bytes:
        body, self._body = self._body[:size], self._body[size:]
        return body


def test_download_is_bounded_and_sha256_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "micromamba"
    monkeypatch.setattr(
        ci_graphviz,
        "urlopen",
        lambda request, timeout: _Response(b"x", ci_graphviz.MAX_MICROMAMBA_BYTES + 1),
    )
    with pytest.raises(ValueError, match="size limit"):
        ci_graphviz._download("https://example.invalid/mamba", destination, "0" * 64)
    assert not destination.exists()

    monkeypatch.setattr(
        ci_graphviz,
        "urlopen",
        lambda request, timeout: _Response(b"payload"),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ci_graphviz._download("https://example.invalid/mamba", destination, "0" * 64)
    assert not destination.exists()


def test_install_uses_pinned_conda_forge_and_replaces_stale_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    environment = tmp_path / "environment"
    environment.mkdir()
    (environment / "stale").write_text("old", encoding="utf-8")
    binary = cache / "micromamba"
    calls: list[tuple[str, ...]] = []
    verified: list[Path] = []
    persisted: list[Path] = []

    def ensure(cache_path: Path, supplied: Path | None = None) -> Path:
        assert supplied is None
        cache_path.mkdir(parents=True, exist_ok=True)
        binary.write_bytes(b"binary")
        return binary

    def run(arguments: tuple[str, ...], *, env: dict[str, str], timeout: int) -> str:
        calls.append(tuple(arguments))
        assert env["MAMBA_ROOT_PREFIX"] == str(cache)
        assert env["CONDA_PKGS_DIRS"] == str(cache / "pkgs")
        assert timeout == ci_graphviz.INSTALL_TIMEOUT_SECONDS
        assert timeout < 600
        return ""

    monkeypatch.setattr(ci_graphviz, "_ensure_micromamba", ensure)
    monkeypatch.setattr(ci_graphviz, "_run", run)
    monkeypatch.setattr(ci_graphviz, "_verify_environment", verified.append)
    monkeypatch.setattr(ci_graphviz, "_persist", persisted.append)
    ci_graphviz.install(cache, environment)

    assert not (environment / "stale").exists()
    assert calls == [
        (
            str(binary),
            "create",
            "--yes",
            "--prefix",
            str(environment),
            "--channel",
            "conda-forge",
            "--override-channels",
            "graphviz=14.1.2",
        )
    ]
    assert verified == [environment]
    assert persisted == [environment]


def test_environment_verification_checks_version_and_svg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = tmp_path / "environment"
    (environment / "bin").mkdir(parents=True)
    (environment / "bin/dot").write_text("dot", encoding="utf-8")
    outputs = iter(
        (
            "dot - graphviz version 14.1.2\n",
            "<svg><text>source</text><text>target</text></svg>\n",
        )
    )
    arguments: list[tuple[str, ...]] = []

    def run(
        values, *, env: dict[str, str], input_text: str | None = None, timeout: int
    ) -> str:
        arguments.append(tuple(values))
        assert env["GVBINDIR"] == str(environment / "lib/graphviz")
        assert timeout == 30
        return next(outputs)

    monkeypatch.setattr(ci_graphviz, "_run", run)
    ci_graphviz._verify_environment(environment)
    assert arguments == [
        (str(environment / "bin/dot"), "-V"),
        (str(environment / "bin/dot"), "-Tsvg"),
    ]


def test_persist_rejects_multiline_paths_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "github-env"
    destination.write_text("before\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_ENV", str(destination))
    monkeypatch.setenv("PATH", "/safe\nUNEXPECTED=value")
    with pytest.raises(ValueError, match="not one line"):
        ci_graphviz._persist(tmp_path / "environment")
    assert destination.read_text(encoding="utf-8") == "before\n"


def test_persist_exports_dot_and_plugin_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "github-env"
    environment = tmp_path / "environment"
    monkeypatch.setenv("GITHUB_ENV", str(destination))
    monkeypatch.setenv("PATH", "/usr/bin")
    ci_graphviz._persist(environment)
    assert destination.read_text(encoding="utf-8").splitlines() == [
        f"GRAPHVIZ_DOT={environment / 'bin/dot'}",
        f"GVBINDIR={environment / 'lib/graphviz'}",
        f"PATH={environment / 'bin'}:/usr/bin",
    ]


def test_composite_action_timeouts_live_on_workflow_calls() -> None:
    import yaml

    root = Path(__file__).resolve().parents[2]
    limits = {
        "prepare-graphviz": 10,
        "restore-ftqc-reference-environment": 35,
    }
    for name in limits:
        action = yaml.safe_load(
            (root / ".github/actions" / name / "action.yml").read_text()
        )
        assert all("timeout-minutes" not in step for step in action["runs"]["steps"])
    for workflow in ("ci.yml", "cpu-nightly.yml"):
        document = yaml.safe_load((root / ".github/workflows" / workflow).read_text())
        for job in document["jobs"].values():
            for step in job.get("steps", []):
                for name, limit in limits.items():
                    if step.get("uses") == f"./.github/actions/{name}":
                        assert 0 < step["timeout-minutes"] <= limit


def test_render_tests_are_parallel_shards_with_a_bounded_restore_budget() -> None:
    import yaml

    root = Path(__file__).resolve().parents[2]
    document = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    job = document["jobs"]["graphviz-render"]
    assert job["timeout-minutes"] == 60
    assert all(
        label in job["runs-on"]
        for label in (
            '"self-hosted"',
            '"linux"',
            '"x64"',
            '"flagquantum-cpu-general"',
        )
    )
    assert '"flagquantum-a800-cpu"' not in job["runs-on"]
    assert "ubuntu-latest" in job["runs-on"]
    restore = next(
        step
        for step in job["steps"]
        if step.get("uses") == "./.github/actions/restore-ftqc-reference-environment"
    )
    assert restore["with"]["artifact-id"] == (
        "${{ needs.ftqc-reference-plan.outputs.graphviz-artifact-id }}"
    )
    assert restore["with"]["profile"] == "graphviz"
    render = next(step for step in job["steps"] if step.get("id") == "graphviz-tests")
    assert render["timeout-minutes"] == 9
    assert all(
        step.get("uses") != "./.github/actions/prepare-graphviz"
        for step in job["steps"]
    )
    renderer = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Expose the sealed Graphviz renderer as dot"
    )
    assert "command -v graphviz-pure" in renderer
    assert 'ln -s "$renderer" "$bin_dir/dot"' in renderer
    assert '"$bin_dir/dot" -V' in renderer
    assert '>> "$GITHUB_PATH"' in renderer
    assert all("pip install" not in step.get("run", "") for step in job["steps"])
    assert job["strategy"] == {
        "fail-fast": False,
        "matrix": {
            "include": [
                {"shard": 0, "coverage-shard": 33, "hosted-bucket": 0},
                {"shard": 1, "coverage-shard": 34, "hosted-bucket": 1},
                {"shard": 2, "coverage-shard": 35, "hosted-bucket": 2},
                {"shard": 3, "coverage-shard": 36, "hosted-bucket": 3},
                {"shard": 4, "coverage-shard": 37, "hosted-bucket": 4},
                {"shard": 5, "coverage-shard": 38, "hosted-bucket": 0},
            ]
        },
    }
    assert "matrix.hosted-bucket" in job["concurrency"]["group"]
    assert "a100-cpu-{0}-graphviz-render-{1}" in job["concurrency"]["group"]
    assert "strategy.job-index || 0" in job["concurrency"]["group"]
    assert "|| 'gh'" in job["concurrency"]["group"]
    command = next(
        step["run"] for step in job["steps"] if step.get("id") == "graphviz-tests"
    )
    assert (
        "timeout --kill-after=10s 540s python tools/ci/ci_tier.py pr-graphviz"
        in command
    )
    assert "--plan-shard --shard-count 6" in command
    assert "--shard-index ${{ matrix.shard }}" in command
    action = yaml.safe_load(
        (
            root / ".github/actions/restore-ftqc-reference-environment/action.yml"
        ).read_text()
    )
    assert "FQ_PYTEST_SHARD_PLAN=$plan_root/plan" in action["runs"]["steps"][0]["run"]
    assert "FQ_COVERAGE_SHARDS + ${{ matrix.coverage-shard }}" in command

    coverage = document["jobs"]["coverage"]
    assert coverage["env"]["FQ_REFERENCE_SHARDS"] == "39"


def test_graphviz_wheel_is_pinned_in_the_shared_reference_environment() -> None:
    import yaml

    from tools.architecture.check_dependency_policy import load_toml

    root = Path(__file__).resolve().parents[2]
    document = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    policy = load_toml(root / "config/dependency-policy.toml")
    assert "graphviz-pure==1.2.0" in policy["test_environments"]["ftqc-reference"]
    plan = document["jobs"]["ftqc-reference-plan"]
    assert all("ci_graphviz.py" not in step.get("run", "") for step in plan["steps"])
    assert all(
        not step.get("with", {}).get("name", "").startswith("micromamba-")
        for step in plan["steps"]
    )
    ftqc_reference = document["jobs"]["ftqc-reference"]
    assert all(
        step.get("uses") != "actions/setup-node@v6" for step in ftqc_reference["steps"]
    )
