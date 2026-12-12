import hashlib
import json
from pathlib import Path

import pytest

from tools.release import sanitize_public_evidence as evidence
from tools.release.sanitize_public_evidence import sanitize_text, unsanitized_files

pytestmark = pytest.mark.unit


def test_public_evidence_is_sanitized() -> None:
    assert unsanitized_files() == ()


def test_sanitizer_redacts_infrastructure_identity() -> None:
    payload = (
        '{"hostname": "worker-01", '
        '"address": "10.20.30.40:1234", '
        '"command": "/home/alice/src/FlagQuantum/FlagQuantum/tools/run.py"}'
    )

    sanitized = sanitize_text(payload)

    assert '"hostname": "redacted"' in sanitized
    assert "<redacted-private-address>:1234" in sanitized
    assert '"command": "tools/run.py"' in sanitized
    assert sanitize_text(sanitized) == sanitized


@pytest.mark.parametrize(
    "state", ("unchanged", "changed", "missing", "ambiguous", "unknown", "retained")
)
def test_raw_record_move_preserves_admission_only_with_exact_original_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    monkeypatch.setattr(evidence, "ROOT", tmp_path)
    monkeypatch.setattr(evidence, "PUBLIC_EVIDENCE_ROOTS", (tmp_path / "artifacts",))
    relative = "artifacts/validation/record.json"
    raw = b'{"hostname": "recorded-worker"}\n'
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(raw)
    row = {
        "old": "docs/development/evidence/record.json",
        "new": relative,
        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
    }
    rows = [row]
    if state == "changed":
        target.write_bytes(raw + b" ")
    elif state == "missing":
        target.unlink()
    elif state == "ambiguous":
        rows.append({**row, "old": "docs/development/evidence/other.json"})
    elif state == "unknown":
        rows = []
    elif state == "retained":
        previous = tmp_path / row["old"]
        previous.parent.mkdir(parents=True)
        previous.write_bytes(raw)
    manifest = tmp_path / "docs/development/migration/independent-structure-moves.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"moves": rows}), encoding="utf-8")

    if state == "unchanged":
        assert evidence.unsanitized_files() == ()
    elif state == "unknown":
        assert evidence.unsanitized_files() == (target,)
    else:
        with pytest.raises(ValueError, match="raw evidence"):
            evidence.unsanitized_files()
        monkeypatch.setattr("sys.argv", ["sanitize_public_evidence.py"])
        assert evidence.main() == 1


def test_new_validation_records_keep_the_original_public_privacy_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evidence, "ROOT", tmp_path)
    monkeypatch.setattr(evidence, "PUBLIC_EVIDENCE_ROOTS", (tmp_path / "artifacts",))
    path = tmp_path / "artifacts/validation/new-record.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"hostname": "new-worker"}', encoding="utf-8")
    assert evidence.unsanitized_files() == (path,)
