#!/usr/bin/env python3
"""Reject generated, oversized, dataset and model artifacts in Git."""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath

if __package__ in (None, ""):
    _entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))


import argparse
import subprocess
from pathlib import Path

try:
    from tools.release.sanitize_public_evidence import unsanitized_files
except ModuleNotFoundError:  # direct script execution
    from tools.release.sanitize_public_evidence import unsanitized_files

FORBIDDEN_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
FORBIDDEN_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".parquet",
    ".onnx",
    ".ckpt",
    ".safetensors",
    ".pt",
    ".pth",
    ".npy",
    ".npz",
}
FORBIDDEN_PAPER_SUFFIXES = {
    ".aux",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".log",
    ".out",
}
# The official upload action is already a CI dependency. Retaining its complete
# bundle removes a separate action-archive download from every partition's tail.
# Its exact upstream Git/SHA-256 identities are checked by the artifact tests;
# this byte ceiling does not admit other SDKs or generated production artifacts.
ALLOWED_LARGE_FILES: dict[Path, int] = {
    Path(".github/actions/upload-artifact/vendor/dist/upload/index.js"): 5_051_718,
}
DEFAULT_MAX_FILE_BYTES = 1_800_000
# The integrated MPS/statevector evidence corpus is part of the reproducibility
# contract and is referenced by benchmark-contract tests and public reports.
# General source/documentation growth is advisory, not an artifact violation.
TOTAL_BYTES_REVIEW_THRESHOLD = 61_900_000
TRACKED_FILES_REVIEW_THRESHOLD = 3_010
DEVELOPMENT_DOC_FILES_REVIEW_THRESHOLD = 200
# Same 162-byte slack as the original corpus, including both existing Qualtran records.
DEFAULT_MAX_RESULT_BYTES = 23_704_008
DEFAULT_MAX_RESULT_FILES = 287
CANONICAL_RESULT_DIRECTORIES = {
    "comparison",
    "local",
    "scalability",
    "smoke",
    "qualtran",
}
ARTIFACT_CONTAINER_DIRECTORIES = {"validation", "benchmarks", "releases"}
PACKAGE_ROOT_FILES = {
    "__init__.py",
    "_api.py",
    "_benchmark_cli.py",
    "_import_compat.py",
    # Physical register identity and the public dynamics entry points are
    # pinned by contracts/dynamics-{registers,dqme}-v1.json.
    "_register.py",
    "boson.py",
    "dynamics.py",
    "fermion.py",
    "states.py",
    "circuit.py",
    "dynamic.py",
    "errors.py",
    "gradients.py",
    "models.py",
    "py.typed",
    "training.py",
    "version.py",
}


def tracked_files(root: Path) -> tuple[Path, ...]:
    completed = subprocess.run(
        ("git", "ls-files", "-z"),
        cwd=root,
        capture_output=True,
    )
    if completed.returncode != 0:
        git_dir = root
        while git_dir != git_dir.parent and not (git_dir / ".git").exists():
            git_dir = git_dir.parent
        metadata = git_dir / ".git"
        if not metadata.exists() or (
            metadata.is_dir() and not (metadata / "HEAD").exists()
        ):
            return ()
        raise subprocess.CalledProcessError(
            completed.returncode,
            completed.args,
            output=completed.stdout,
            stderr=completed.stderr,
        )
    output = completed.stdout
    return tuple(root / item.decode() for item in output.split(b"\0") if item)


def repository_metrics(root: Path) -> dict[str, int]:
    """Return the tracked-tree measurements governed by repository budgets."""
    files = tuple(path for path in tracked_files(root) if path.is_file())
    relative_files = tuple(path.relative_to(root) for path in files)
    result_files = tuple(
        path for path in relative_files if path.parts[:2] == ("artifacts", "benchmarks")
    )
    development_docs = tuple(
        path for path in relative_files if path.parts[:2] == ("docs", "development")
    )
    return {
        "tracked_files": len(files),
        "tracked_bytes": sum((root / path).stat().st_size for path in relative_files),
        "benchmark_result_files": len(result_files),
        "benchmark_result_bytes": sum(
            (root / path).stat().st_size for path in result_files
        ),
        "development_doc_files": len(development_docs),
    }


def growth_notices(metrics: dict[str, int]) -> tuple[str, ...]:
    """Report general growth without classifying useful source as an artifact."""
    thresholds = {
        "tracked_bytes": TOTAL_BYTES_REVIEW_THRESHOLD,
        "tracked_files": TRACKED_FILES_REVIEW_THRESHOLD,
        "development_doc_files": DEVELOPMENT_DOC_FILES_REVIEW_THRESHOLD,
    }
    return tuple(
        f"{name}={metrics[name]} exceeds review reference {threshold}; review growth"
        for name, threshold in thresholds.items()
        if metrics[name] > threshold
    )


def violations(
    root: Path,
    *,
    max_file_bytes: int,
    max_total_bytes: int | None = None,
    max_tracked_files: int | None = None,
    max_result_bytes: int = DEFAULT_MAX_RESULT_BYTES,
    max_result_files: int = DEFAULT_MAX_RESULT_FILES,
    max_development_doc_files: int | None = None,
) -> tuple[str, ...]:
    errors = []
    for path in tracked_files(root):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        size = path.stat().st_size
        if FORBIDDEN_PARTS.intersection(relative.parts):
            errors.append(f"generated cache tracked: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden binary/data artifact tracked: {relative}")
        if relative.parts[0] == "paper" and (
            path.suffix.lower() in FORBIDDEN_PAPER_SUFFIXES
            or path.name.endswith("Notes.bib")
        ):
            errors.append(f"generated paper build artifact tracked: {relative}")
        allowed_size = ALLOWED_LARGE_FILES.get(relative, max_file_bytes)
        if size > allowed_size:
            errors.append(f"tracked file exceeds {max_file_bytes} bytes: {relative}")
        with path.open("rb") as stream:
            header = stream.read(43)
        if header == b"version https://git-lfs.github.com/spec/v1":
            errors.append(f"Git-LFS pointer is not allowed in source: {relative}")
    metrics = repository_metrics(root)
    budget_checks = (
        ("tracked tree", "tracked_bytes", max_total_bytes, "bytes"),
        ("tracked tree", "tracked_files", max_tracked_files, "files"),
        (
            "benchmark results",
            "benchmark_result_bytes",
            max_result_bytes,
            "bytes",
        ),
        (
            "benchmark results",
            "benchmark_result_files",
            max_result_files,
            "files",
        ),
        (
            "development documentation",
            "development_doc_files",
            max_development_doc_files,
            "files",
        ),
    )
    for label, metric, limit, unit in budget_checks:
        measured = metrics[metric]
        if limit is not None and measured > limit:
            errors.append(f"{label} has {measured} {unit}; limit is {limit}")
    return tuple(errors)


def layout_violations(root: Path) -> tuple[str, ...]:
    errors = [
        f"capability contract must live under contracts/: {path.name}"
        for path in sorted(root.glob("*-contract.toml"))
    ]
    errors.extend(
        f"artifact JSON must live under a canonical owner: {path.relative_to(root)}"
        for path in sorted((root / "artifacts").glob("*.json"))
    )
    result_directories = {
        path.name
        for path in (root / "artifacts" / "benchmarks").iterdir()
        if path.is_dir()
    }
    for name in sorted(result_directories - CANONICAL_RESULT_DIRECTORIES):
        errors.append(f"new top-level benchmark result family is forbidden: {name}")
    artifact_directories = {
        path.name for path in (root / "artifacts").iterdir() if path.is_dir()
    }
    for name in sorted(artifact_directories - ARTIFACT_CONTAINER_DIRECTORIES):
        errors.append(f"new top-level artifact family is forbidden: {name}")
    forbidden_roots = (
        root / ".codex" / "skills",
        root / "docs" / "reviews",
        root / "paper",
        root / "artifacts" / "legacy",
        root / "artifacts" / "development",
        root / "docs" / "development" / "evidence",
        root / "benchmarks" / "results",
        root / "artifacts" / "benchmarks" / "legacy",
        root / "benchmarks" / "internal" / "data",
        root / "benchmarks" / "internal" / "scripts",
        root / "benchmarks" / "development",
        root / "benchmarks" / "research",
    )
    tracked = tuple(path.relative_to(root) for path in tracked_files(root))
    package_root_files = {
        path.name
        for path in tracked
        if path.parent == Path("flagquantum") and (root / path).is_file()
    }
    for name in sorted(package_root_files - PACKAGE_ROOT_FILES):
        errors.append(f"unexpected file at package root: flagquantum/{name}")
    for path in forbidden_roots:
        relative = path.relative_to(root)
        if any(item == relative or relative in item.parents for item in tracked):
            errors.append(
                f"internal or archived asset must not be tracked here: {relative}"
            )
    return tuple(errors)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES)
    parser.add_argument(
        "--max-total-bytes", type=int, help="optional strict total-byte ceiling"
    )
    parser.add_argument(
        "--max-tracked-files", type=int, help="optional strict tracked-file ceiling"
    )
    parser.add_argument(
        "--max-result-bytes", type=int, default=DEFAULT_MAX_RESULT_BYTES
    )
    parser.add_argument(
        "--max-result-files", type=int, default=DEFAULT_MAX_RESULT_FILES
    )
    parser.add_argument(
        "--max-development-doc-files",
        type=int,
        help="optional strict development-document count ceiling",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="print the tracked-tree measurements checked by the budgets",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    metrics = repository_metrics(root)
    if args.report:
        for name, value in metrics.items():
            print(f"{name}={value}")
    for notice in growth_notices(metrics):
        print(f"NOTICE: {notice}")
    errors = (
        violations(
            root,
            max_file_bytes=args.max_file_bytes,
            max_total_bytes=args.max_total_bytes,
            max_tracked_files=args.max_tracked_files,
            max_result_bytes=args.max_result_bytes,
            max_result_files=args.max_result_files,
            max_development_doc_files=args.max_development_doc_files,
        )
        + layout_violations(root)
        + tuple(
            f"unsanitized public evidence: {path.relative_to(root)}"
            for path in unsanitized_files()
        )
    )
    if errors:
        print("\n".join(errors))
        return 1
    print("repository hygiene passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
