"""Source moves preserve frozen identities without hiding new declarations."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from tools.architecture.source_relocations import (
    relocation_errors,
    retired_import_errors,
    source_identity,
    source_location,
    source_path,
)

pytestmark = pytest.mark.unit


def test_repository_relocation_ledger_has_unique_current_owners() -> None:
    assert relocation_errors(Path(__file__).resolve().parents[2]) == ()


def test_whole_file_lookup_observes_manifest_changes_in_the_same_process(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "docs/development/migration/independent-structure-moves.json"
    manifest.parent.mkdir(parents=True)
    old = "flagquantum/original.py"

    def write(rows):
        manifest.write_text(json.dumps({"moves": rows}))

    row = {"old": old, "new": "flagquantum/first.py", "symbols": []}
    write([row])
    assert source_path(tmp_path, old) == tmp_path / row["new"]
    changed = {**row, "new": "flagquantum/other.py"}
    write([changed])
    assert source_path(tmp_path, old) == tmp_path / changed["new"]
    write([row, changed])
    assert source_path(tmp_path, old) == tmp_path / old
    write([{**row, "partial": True}])
    assert source_path(tmp_path, old) == tmp_path / old
    manifest.unlink()
    assert source_path(tmp_path, old) == tmp_path / old


def _moved_package(tmp_path: Path) -> Path:
    package = tmp_path / "flagquantum"
    package.mkdir()
    (package / "original.py").write_text(
        "from flagquantum.moved import Model as Model\n"
    )
    (package / "moved.py").write_text(
        "class Model:\n    def run(self, wire):\n        return wire\n"
    )
    manifest = tmp_path / "docs/development/migration/independent-structure-moves.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "moves": [
                    {
                        "old": "flagquantum/original.py",
                        "new": "flagquantum/moved.py",
                        "symbols": ["Model"],
                    }
                ]
            }
        )
    )
    return package


def test_known_source_keeps_its_ledger_identity_and_unknown_names_stay_visible(
    tmp_path: Path,
) -> None:
    package = _moved_package(tmp_path)
    assert relocation_errors(tmp_path) == ()
    census = importlib.import_module("tools.architecture.census_wire_vocabulary")
    before = census.census(package)
    assert [site.identifier for site in before.canonical] == [
        "flagquantum/original.py::Model.run::wire"
    ]
    with (package / "moved.py").open("a") as stream:
        stream.write("\ndef unregistered(wires):\n    return wires\n")
    after = census.census(package)
    assert "flagquantum/moved.py::unregistered::wires" in {
        site.identifier for site in after.canonical
    }
    assert (
        source_location(tmp_path, "flagquantum/original.py::Model.run::wire")
        == package / "moved.py"
    )
    assert source_identity(package, "flagquantum/moved.py", "unregistered") == (
        "flagquantum/moved.py"
    )


def test_retaining_the_original_implementation_is_not_a_valid_facade(
    tmp_path: Path,
) -> None:
    _moved_package(tmp_path)
    (tmp_path / "flagquantum/original.py").write_text("class Model:\n    pass\n")
    assert any(
        "still defines implementations" in error
        for error in relocation_errors(tmp_path)
    )


def test_missing_new_implementation_fails_closed(tmp_path: Path) -> None:
    package = _moved_package(tmp_path)
    (package / "moved.py").unlink()
    assert any(
        "missing relocated implementation" in error
        for error in relocation_errors(tmp_path)
    )


def test_keyword_guard_resolves_absolute_relative_and_module_imports() -> None:
    import ast

    census = importlib.import_module("tools.architecture.census_wire_vocabulary")
    aliases = census._import_aliases(
        ast.parse(
            "from flagquantum.core.measurement import samples as sample_request\n"
            "from ..measurement import counts\n"
            "from . import schema\n"
            "import flagquantum.core.measurement\n"
        ),
        "flagquantum.core.operators",
    )
    assert aliases == {
        "sample_request": "flagquantum.core.measurement.samples",
        "counts": "flagquantum.core.measurement.counts",
        "schema": "flagquantum.core.operators.schema",
        "flagquantum": "flagquantum",
    }


def test_retired_internal_imports_fail_for_absolute_and_parent_imports(
    tmp_path: Path,
) -> None:
    package = _moved_package(tmp_path)
    manifest = tmp_path / "docs/development/migration/independent-structure-moves.json"
    data = json.loads(manifest.read_text())
    data["moves"][0]["compatibility"] = "none"
    manifest.write_text(json.dumps(data))
    (package / "original.py").unlink()
    (package / "consumer.py").write_text(
        "from flagquantum import original\nfrom .original import Model\n"
    )
    assert relocation_errors(tmp_path) == ()
    errors = retired_import_errors(tmp_path)
    assert len(errors) == 2
    assert {error.split(":", 2)[1] for error in errors} == {"1", "2"}
    assert all(
        "imports retired internal path flagquantum.original" in error
        for error in errors
    )
    (package / "consumer.py").write_text("from .moved import Model\n")
    assert retired_import_errors(tmp_path) == ()


@pytest.mark.parametrize("state", ["valid", "drifted", "missing", "retained"])
def test_relocated_artifact_keeps_bytes_and_rejects_retained_source(
    tmp_path: Path, state: str
) -> None:
    import hashlib

    from tools.architecture.source_relocations import source_path

    original = "benchmarks/results/local/record.json"
    current = "artifacts/benchmarks/local/record.json"
    raw = b'{"scientific_status":"original"}\n'
    manifest = tmp_path / "docs/development/migration/independent-structure-moves.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "moves": [
                    {
                        "old": original,
                        "new": current,
                        "symbols": [],
                        "compatibility": "none",
                        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
                    }
                ]
            }
        )
    )
    target = tmp_path / current
    target.parent.mkdir(parents=True)
    if state != "missing":
        target.write_bytes(raw if state != "drifted" else b"changed scientific record")
    if state == "retained":
        old = tmp_path / original
        old.parent.mkdir(parents=True)
        old.write_bytes(raw)
    assert source_path(tmp_path, original) == target
    assert source_path(tmp_path, "unregistered.json") == tmp_path / "unregistered.json"
    errors = relocation_errors(tmp_path)
    if state == "valid":
        assert not errors
        assert target.read_bytes() == raw
    else:
        expected = {
            "drifted": "bytes changed",
            "missing": "missing relocated artifact",
            "retained": "retired artifact still exists",
        }[state]
        assert len(errors) == 1 and expected in errors[0]


def test_partial_extraction_tracks_module_to_package_without_allowing_duplicates(
    tmp_path,
):
    package = tmp_path / "flagquantum"
    package.mkdir()
    destination = package / "original"
    destination.mkdir()
    current = destination / "__init__.py"
    current.write_text("from flagquantum.moved import Model as Model\n")
    (package / "moved.py").write_text("class Model:\n    pass\n")
    manifest = tmp_path / "docs/development/migration/independent-structure-moves.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "moves": [
                    {
                        "old": "flagquantum/original.py",
                        "new": "flagquantum/moved.py",
                        "symbols": ["Model"],
                        "partial": True,
                    },
                    {
                        "old": "flagquantum/original.py",
                        "new": "flagquantum/original/__init__.py",
                        "symbols": [],
                    },
                ]
            }
        )
    )
    assert relocation_errors(tmp_path) == ()
    current.write_text("class Model:\n    pass\n")
    assert any(
        "still defines implementations" in error
        for error in relocation_errors(tmp_path)
    )


def test_partial_module_to_package_move_checks_the_physical_old_file(
    tmp_path: Path,
) -> None:
    package = tmp_path / "flagquantum"
    target = package / "original"
    target.mkdir(parents=True)
    (target / "__init__.py").write_text("# Published package entry point" + chr(10))
    implementation = package / "implementation.py"
    implementation.write_text("def operation(): return 1" + chr(10))
    old = "flagquantum/original.py"
    manifest = tmp_path / "docs/development/migration/independent-structure-moves.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "moves": [
                    {
                        "old": old,
                        "new": "flagquantum/implementation.py",
                        "symbols": ["operation"],
                        "compatibility": "none",
                    },
                    {
                        "old": old,
                        "new": "flagquantum/original/__init__.py",
                        "symbols": [],
                        "partial": True,
                    },
                ]
            }
        )
    )
    assert relocation_errors(tmp_path) == ()
    assert retired_import_errors(tmp_path) == ()
    (package / "original.py").write_text("# Stale physical module" + chr(10))
    assert any(
        "retained its old implementation" in error
        for error in relocation_errors(tmp_path)
    )
