import hashlib
import json
import re
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib

from tools.architecture.check_dependency_policy import policy_errors
from tools.architecture.check_repository_hygiene import (
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_RESULT_BYTES,
    DEFAULT_MAX_RESULT_FILES,
    DEVELOPMENT_DOC_FILES_REVIEW_THRESHOLD,
    TOTAL_BYTES_REVIEW_THRESHOLD,
    TRACKED_FILES_REVIEW_THRESHOLD,
    growth_notices,
    repository_metrics,
    violations,
)
from tools.docs.fetch_example_assets import verify_asset
from tools.release.verify_distribution_artifacts import _forbidden
from tools.validation.check_import_time import sample_imports

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
MARKDOWN_LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def test_repository_has_no_tracked_cache_dataset_model_or_oversized_artifact():
    assert (
        violations(
            ROOT,
            max_file_bytes=DEFAULT_MAX_FILE_BYTES,
            max_result_bytes=DEFAULT_MAX_RESULT_BYTES,
            max_result_files=DEFAULT_MAX_RESULT_FILES,
        )
        == ()
    )


def test_generated_evidence_budgets_remain_strict() -> None:
    metrics = repository_metrics(ROOT)
    assert metrics["benchmark_result_files"] <= DEFAULT_MAX_RESULT_FILES
    assert metrics["benchmark_result_bytes"] <= DEFAULT_MAX_RESULT_BYTES


def test_general_growth_is_advisory_while_artifacts_remain_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import tools.architecture.check_repository_hygiene as hygiene

    source = tmp_path / "code.py"
    source.write_text("print('hello')\n")
    monkeypatch.setattr(hygiene, "tracked_files", lambda root: (source,))
    metrics = {
        "tracked_bytes": TOTAL_BYTES_REVIEW_THRESHOLD + 1,
        "tracked_files": TRACKED_FILES_REVIEW_THRESHOLD + 1,
        "development_doc_files": DEVELOPMENT_DOC_FILES_REVIEW_THRESHOLD + 1,
        "benchmark_result_bytes": 0,
        "benchmark_result_files": 0,
    }
    monkeypatch.setattr(hygiene, "repository_metrics", lambda root: metrics)
    assert len(growth_notices(metrics)) == 3
    assert violations(tmp_path, max_file_bytes=DEFAULT_MAX_FILE_BYTES) == ()

    # Exercise the actual CLI decision, not merely the notice formatter.
    monkeypatch.setattr(hygiene, "__file__", str(tmp_path / "tools/check.py"))
    monkeypatch.setattr(hygiene, "layout_violations", lambda root: ())
    monkeypatch.setattr(hygiene, "unsanitized_files", lambda: ())
    monkeypatch.setattr("sys.argv", ["check.py", "--report"])
    assert hygiene.main() == 0
    assert "NOTICE: tracked_bytes=" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["check.py", "--max-total-bytes", "0"])
    assert hygiene.main() == 1

    metrics["benchmark_result_bytes"] = DEFAULT_MAX_RESULT_BYTES + 1
    metrics["benchmark_result_files"] = DEFAULT_MAX_RESULT_FILES + 1
    errors = violations(tmp_path, max_file_bytes=DEFAULT_MAX_FILE_BYTES)
    assert len(errors) == 2 and all("benchmark results" in error for error in errors)


@pytest.mark.parametrize(
    "name", ["cache/__pycache__/x.pyc", "model.pt", "data.parquet", "large.txt"]
)
def test_artifact_and_large_file_rejections_survive_policy_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    import tools.architecture.check_repository_hygiene as hygiene

    artifact = tmp_path / name
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"x" * 20)
    monkeypatch.setattr(hygiene, "tracked_files", lambda root: (artifact,))
    errors = violations(tmp_path, max_file_bytes=10)
    assert any("tracked file exceeds" in error for error in errors)
    if name != "large.txt":
        assert any("forbidden binary/data artifact" in error for error in errors)
    if "__pycache__" in name:
        assert any("generated cache" in error for error in errors)


def test_repository_budgets_fail_closed_when_a_ceiling_is_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tools.architecture.check_repository_hygiene as hygiene

    files = tuple(
        tmp_path / name
        for name in (
            "source.py",
            "artifacts/benchmarks/comparison/result.json",
            "docs/development/report.md",
        )
    )
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n")
    monkeypatch.setattr(hygiene, "tracked_files", lambda root: files)
    errors = violations(
        tmp_path,
        max_file_bytes=DEFAULT_MAX_FILE_BYTES,
        max_total_bytes=0,
        max_tracked_files=0,
        max_result_bytes=0,
        max_result_files=0,
        max_development_doc_files=0,
    )
    assert any(error.startswith("tracked tree has") for error in errors)
    assert any(error.startswith("benchmark results has") for error in errors)
    assert any(error.startswith("development documentation has") for error in errors)


def test_evidence_archive_index_uses_immutable_verified_releases() -> None:
    payload = json.loads(
        (ROOT / "artifacts/releases/evidence-archives.json").read_text()
    )
    assert payload["schema"] == "flagquantum_evidence_archives_v2"
    assert payload["archives"]

    for archive in payload["archives"]:
        tag = archive["release_tag"]
        assert re.fullmatch(r"evidence-\d{4}-\d{2}-\d{2}\.\d+", tag)
        assert archive["release_url"].endswith(f"/releases/tag/{tag}")
        assert f"/releases/download/{tag}/" in archive["archive_url"]
        assert f"/releases/download/{tag}/" in archive["manifest_url"]
        assert re.fullmatch(r"[0-9a-f]{40}", archive["source_commit"])
        assert re.fullmatch(r"[0-9a-f]{64}", archive["sha256"])
        assert archive["archive_bytes"] > 0
        assert archive["file_count"] > 0
        assert archive["uncompressed_bytes"] >= archive["archive_bytes"]
        roots = archive["roots"]
        assert roots
        assert roots == sorted(set(roots))
        assert set(roots) <= {"benchmarks/results", "docs/development"}


def test_repository_root_has_no_generated_benchmark_or_retired_logo() -> None:
    assert not (ROOT / "mps_benchmark").exists()
    assert not (ROOT / "sv_benckend_benchmark_local").exists()
    assert not (ROOT / "assets" / "logo.png").exists()
    assert not (ROOT / "assets").exists()
    assert (ROOT / "docs" / "assets" / "logo_flagquantum.png").is_file()


def test_local_markdown_links_resolve() -> None:
    broken: list[str] = []
    for document in ROOT.rglob("*.md"):
        for target in MARKDOWN_LINK.findall(document.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            local_target = target.split("#", 1)[0]
            if local_target and not (document.parent / local_target).exists():
                broken.append(f"{document.relative_to(ROOT)} -> {target}")
    assert not broken, "\n".join(broken)


def test_dependency_groups_keep_core_minimal_and_ranges_executable():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = pyproject["project"]
    assert project["requires-python"] == ">=3.10,<3.13"
    assert project["dependencies"] == [
        "torch>=2.10,<2.15",
        "tomli>=2.0,<3; python_version < '3.11'",
    ]
    extras = project["optional-dependencies"]
    assert extras["jax"] == ["jax>=0.10,<0.11"]
    assert all("jax" not in item for item in extras["dev"])
    assert all("datasets" not in item for item in extras["dev"])
    assert all("transformers" not in item for item in extras["dev"])


def test_dependency_policy_matches_ci_python_matrix():
    policy = tomllib.loads((ROOT / "config" / "dependency-policy.toml").read_text())
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert policy["python"] == ["3.10", "3.11", "3.12"]
    for version in policy["python"]:
        assert f'"{version}"' in workflow
    assert policy_errors(policy, pyproject) == ()


def test_example_assets_are_versioned_and_checksummed_not_tracked_payloads(tmp_path):
    manifest = json.loads((ROOT / "examples/assets/manifest.json").read_text())
    assert manifest["schema"] == "flagquantum_example_assets_v1"
    for asset in manifest["assets"]:
        assert asset["revision"] not in {"", "main", "latest"}
        assert len(asset["sha256"]) == 64
        assert asset["bytes"] > 0
    payload = b"tiny maintained fixture"
    path = tmp_path / "fixture.bin"
    path.write_bytes(payload)
    verify_asset(
        path,
        {
            "id": "fixture",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    )
    assert not (ROOT / "examples/models").exists()


def test_distribution_quarantine_covers_models_datasets_and_generated_files():
    for member in (
        "flagquantum/__pycache__/x.pyc",
        "source/examples/data.parquet",
        "source/model.safetensors",
        "source/checkpoint.pt",
        "source/tests/test_api.py",
    ):
        assert _forbidden(member)
    assert not _forbidden("flagquantum/core/ir/__init__.py")


def test_lazy_import_budget_and_optional_jax_absence():
    samples = sample_imports(3)
    assert max(samples) < 0.5


def test_pinned_upload_bundle_size_ceiling_is_path_specific_and_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tools.architecture.check_repository_hygiene as hygiene

    relative = Path(".github/actions/upload-artifact/vendor/dist/upload/index.js")
    bundle = tmp_path / relative
    bundle.parent.mkdir(parents=True)
    ceiling = hygiene.ALLOWED_LARGE_FILES[relative]
    bundle.write_bytes(b"x" * ceiling)
    monkeypatch.setattr(hygiene, "tracked_files", lambda root: (bundle,))
    assert not violations(tmp_path, max_file_bytes=DEFAULT_MAX_FILE_BYTES)
    with bundle.open("ab") as stream:
        stream.write(b"x")
    assert any(
        "tracked file exceeds" in error
        for error in violations(tmp_path, max_file_bytes=DEFAULT_MAX_FILE_BYTES)
    )
    other = bundle.with_name("other.js")
    bundle.rename(other)
    monkeypatch.setattr(hygiene, "tracked_files", lambda root: (other,))
    assert any(
        "tracked file exceeds" in error
        for error in violations(tmp_path, max_file_bytes=DEFAULT_MAX_FILE_BYTES)
    )


def test_result_budget_counts_existing_qualtran_and_other_canonical_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tools.architecture.check_repository_hygiene as hygiene

    files = [
        tmp_path / "artifacts/benchmarks/qualtran/record.jsonl",
        tmp_path / "artifacts/benchmarks/local/record.json",
    ]
    for index, path in enumerate(files):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * (index + 2))
    monkeypatch.setattr(hygiene, "tracked_files", lambda root: tuple(files))
    metrics = hygiene.repository_metrics(tmp_path)
    assert metrics["benchmark_result_files"] == 2
    assert metrics["benchmark_result_bytes"] == 5
    errors = hygiene.violations(
        tmp_path, max_file_bytes=10, max_result_files=1, max_result_bytes=4
    )
    assert len(errors) == 2
    assert all("benchmark results" in error for error in errors)


def test_artifact_records_require_a_canonical_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tools.architecture.check_repository_hygiene as hygiene

    for name in ("benchmarks", "validation", "releases"):
        (tmp_path / "artifacts" / name).mkdir(parents=True)
    monkeypatch.setattr(hygiene, "tracked_files", lambda root: ())
    record = tmp_path / "artifacts/validation/record.json"
    record.write_text("{}\n", encoding="utf-8")
    assert hygiene.layout_violations(tmp_path) == ()
    record.rename(tmp_path / "artifacts/record.json")
    assert hygiene.layout_violations(tmp_path) == (
        "artifact JSON must live under a canonical owner: artifacts/record.json",
    )
