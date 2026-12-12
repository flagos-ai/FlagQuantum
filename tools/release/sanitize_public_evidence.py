#!/usr/bin/env python3
"""Detect or redact infrastructure identifiers in public evidence files."""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath

if __package__ in (None, ""):
    _entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))


import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_EVIDENCE_ROOTS = (ROOT / "artifacts",)

HOSTNAME = re.compile(r'("hostname"\s*:\s*)"(?!redacted")[^"]*"')
PRIVATE_IPV4 = re.compile(
    r"(?<!\d)(?:10|127)\.\d{1,3}\.\d{1,3}\.\d{1,3}(?!\d)"
    r"|(?<!\d)192\.168\.\d{1,3}\.\d{1,3}(?!\d)"
    r"|(?<!\d)172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}(?!\d)"
)
PROJECT_HOME_PREFIX = re.compile(
    r"/(?:root|home/[^/\s\"]+|Users/[^/\s\"]+)/"
    r"(?:[^/\s\"]+/)*FlagQuantum/FlagQuantum/"
)
ABSOLUTE_HOME_TOKEN = re.compile(r"/(?:root|home/[^/\s\"]+|Users/[^/\s\"]+)/[^\s\"]+")


def sanitize_text(text: str) -> str:
    """Return a deterministic public representation without local identities."""

    text = HOSTNAME.sub(r'\1"redacted"', text)
    text = PRIVATE_IPV4.sub("<redacted-private-address>", text)
    text = PROJECT_HOME_PREFIX.sub("", text)
    return ABSOLUTE_HOME_TOKEN.sub("<redacted-path>", text)


def evidence_files() -> tuple[Path, ...]:
    """Preserve the original public scan across immutable raw-record moves."""
    manifest = ROOT / "docs/development/migration/independent-structure-moves.json"
    moves = (
        json.loads(manifest.read_text(encoding="utf-8"))["moves"]
        if manifest.is_file()
        else []
    )
    raw_records: set[Path] = set()
    for row in moves:
        historical = row["old"]
        if not historical.startswith(
            "docs/development/evidence/"
        ) or not historical.endswith(".json"):
            continue
        if row.get("partial"):
            continue
        relative = Path(row["new"])
        if any(
            path.is_absolute() or ".." in path.parts
            for path in (Path(historical), relative)
        ):
            raise ValueError(
                f"raw evidence relocation escapes the repository: {historical}"
            )
        target = ROOT / relative
        if target in raw_records:
            raise ValueError(f"ambiguous raw evidence relocation: {relative}")
        if (ROOT / historical).exists():
            raise ValueError(f"retired raw evidence still exists: {historical}")
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"missing regular raw evidence record: {relative}")
        if hashlib.sha256(target.read_bytes()).hexdigest() != row.get(
            "artifact_sha256"
        ):
            raise ValueError(f"immutable raw evidence bytes changed: {relative}")
        raw_records.add(target)
    paths: list[Path] = []
    for root in PUBLIC_EVIDENCE_ROOTS:
        if root.exists():
            paths.extend(
                path
                for path in root.rglob("*.json")
                if path.is_file() and path not in raw_records
            )
    return tuple(sorted(paths))


def unsanitized_files() -> tuple[Path, ...]:
    return tuple(
        path
        for path in evidence_files()
        if sanitize_text(path.read_text(encoding="utf-8"))
        != path.read_text(encoding="utf-8")
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite public evidence in place; the default only checks",
    )
    args = parser.parse_args()

    try:
        dirty = unsanitized_files()
    except (OSError, ValueError) as error:
        print(f"public evidence admission could not be verified: {error}")
        return 1
    if args.write:
        for path in dirty:
            original = path.read_text(encoding="utf-8")
            path.write_text(sanitize_text(original), encoding="utf-8")
        print(f"sanitized {len(dirty)} public evidence files")
        return 0

    if dirty:
        for path in dirty:
            print(f"unsanitized public evidence: {path.relative_to(ROOT)}")
        return 1
    print("public evidence privacy passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
