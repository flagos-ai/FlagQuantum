from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
ROADMAP = ROOT / "docs" / "roadmap" / "OPEN_SOURCE_API_QUALITY_PLAN.md"
PROPOSAL_007 = (
    ROOT / "docs" / "development" / "API_CHANGE_PROPOSAL_007_ALPHA_FREEZE_READINESS.md"
)
EXTENSION_CANDIDATE = ROOT / "contracts" / "extension-protocol-v1-candidate.json"
PUBLIC_API_CANDIDATE = ROOT / "contracts" / "public-api-v1-candidate.json"


def _candidate_is_frozen(path: Path) -> bool:
    candidate = json.loads(path.read_text(encoding="utf-8"))
    frozen = candidate["rules"]["candidate_is_frozen_contract"]
    assert isinstance(frozen, bool)
    return frozen


def _checkbox_state(document: str, label: str) -> bool:
    matches = [
        line
        for line in document.splitlines()
        if label in line and line.startswith("- [")
    ]
    assert len(matches) == 1, f"expected one checkbox for {label!r}, found {matches!r}"
    line = matches[0]
    assert line.startswith(("- [ ] ", "- [x] ")), line
    return line.startswith("- [x] ")


def test_freeze_docs_match_machine_candidate_status() -> None:
    roadmap = ROADMAP.read_text(encoding="utf-8")
    proposal_007 = PROPOSAL_007.read_text(encoding="utf-8")

    assert _checkbox_state(
        roadmap,
        "API owner reapproves the migrated extension protocol freeze (Proposal 019)",
    ) is _candidate_is_frozen(EXTENSION_CANDIDATE)
    assert "API owner separately approves Proposal 007 freeze" not in roadmap

    assert _checkbox_state(
        proposal_007, "API owner reapproves the migrated extension contract freeze"
    ) is _candidate_is_frozen(EXTENSION_CANDIDATE)
    assert _checkbox_state(
        proposal_007,
        "API owner separately approves the overall first public alpha freeze",
    ) is _candidate_is_frozen(PUBLIC_API_CANDIDATE)
