"""Check attribution links and source pins in the repository checkout."""

import json
import re
from pathlib import Path

import pytest

from tools.architecture.check_dependency_policy import load_toml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "third_party"


def test_index_covers_bundled_sources() -> None:
    links = re.findall(
        r"\]\(([^)]+)\)", (INDEX / "README.md").read_text(encoding="utf-8")
    )
    targets = {(INDEX / link).resolve() for link in links}
    for target in targets:
        assert target.is_relative_to(ROOT) and target.exists(), target

    records = {
        directory / "PROVENANCE.toml"
        for directory in INDEX.iterdir()
        if directory.is_dir()
    }
    assert records == {path for path in targets if path.name == "PROVENANCE.toml"}
    registered = set()
    for record in records:
        data = load_toml(record)
        license_file = (
            ROOT / data["license_file"]
            if "license_file" in data
            else record.parent / "LICENSE"
        )
        assert (
            license_file in targets and license_file.read_text(encoding="utf-8").strip()
        )
        if "notice" in data:
            assert record.parent / data["notice"] in targets
        registered.update(ROOT / source for source in data.get("sources", []))

    for tree in (ROOT / "flagquantum", ROOT / "tools/reference/native_pipeline"):
        for vendor in tree.rglob("vendor"):
            if not vendor.is_dir() or "target" in vendor.parts:
                continue
            for component in vendor.iterdir():
                if component.is_dir() and component.name != "__pycache__":
                    assert component in registered, (
                        f"Missing provenance for {component}"
                    )


@pytest.mark.parametrize(
    "record", sorted(INDEX.glob("*/PROVENANCE.toml")), ids=lambda p: p.parent.name
)
def test_component_provenance(record: Path) -> None:
    data = load_toml(record)
    assert data["repository"].startswith("https://")
    assert data["license"].strip()
    if "adaptations" in data:
        for adaptation in data["adaptations"]:
            assert (ROOT / adaptation["native"]).is_file()
            assert adaptation["upstream"] and adaptation["changes"]
    else:
        assert data["changes"] and data["sources"]
        for source in data["sources"]:
            assert (ROOT / source).exists(), source

    if "source_lock" in data:
        lock = ROOT / data["source_lock"]
        if lock.name == "Cargo.lock":
            packages = load_toml(lock)["package"]
            pinned = {
                p["name"] for p in packages if p.get("version") and p.get("checksum")
            }
            assert data["crates"] and set(data["crates"]) <= pinned
            return
        metadata = json.loads(lock.read_text(encoding="utf-8"))
        assert metadata["vendor_root"] in data["sources"]
        assert metadata.get("upstream", data["repository"]) == data["repository"]
        assert metadata.get("license", data["license"]) == data["license"]
        revision = metadata.get("revision") or metadata["upstream_commit"]
    else:
        revision = data["revision"]
    assert re.fullmatch("[0-9a-f]{40}", revision)
    if record.parent.name in {"qiskit", "qualtran"}:
        assert revision in (ROOT / "NOTICE").read_text(encoding="utf-8")
    if "kickmix" in data:
        assert (ROOT / data["kickmix"]["source"]).is_file()
        assert data["kickmix"]["revision"] in (ROOT / "NOTICE").read_text(
            encoding="utf-8"
        )
