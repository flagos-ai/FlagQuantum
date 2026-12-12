from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.validation import write_audit_requirements
from tools.validation.write_audit_requirements import audit_requirement, main

pytestmark = pytest.mark.unit


def test_audit_requirement_removes_only_the_local_build_suffix() -> None:
    assert audit_requirement("torch", "2.13.0+cpu") == "torch==2.13.0"
    assert audit_requirement("Example_Package", "1.2.3rc1") == (
        "example-package==1.2.3rc1"
    )


def test_audit_snapshot_is_pinned_and_excludes_the_editable_project(
    tmp_path: Path,
) -> None:
    output = tmp_path / "audit-requirements.txt"

    assert main([str(output)]) == 0

    requirements = output.read_text(encoding="utf-8").splitlines()
    assert requirements == sorted(set(requirements))
    assert requirements
    assert all("==" in requirement for requirement in requirements)
    assert all(
        not requirement.startswith("flagquantum==") for requirement in requirements
    )


def test_repository_owners_do_not_hide_external_or_transitive_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = [
        "FlagQuantum",
        "flagquantum_benchmarks",
        "flagquantum-validation",
        "flagquantum-provider",
        "numpy",
        "torch",
    ]
    monkeypatch.setattr(
        write_audit_requirements,
        "distributions",
        lambda: [
            SimpleNamespace(metadata={"Name": name}, version="1.2.3") for name in names
        ],
    )
    assert write_audit_requirements.installed_audit_requirements() == (
        "flagquantum-provider==1.2.3",
        "numpy==1.2.3",
        "torch==1.2.3",
    )
