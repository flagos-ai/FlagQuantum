"""Deterministic execution plan encoding shared by versioned readers."""

import hashlib
import json


def canonical_json(payload: object, *, indent: int | None = None) -> str:
    """Serialize a contract payload deterministically."""

    return json.dumps(
        payload,
        ensure_ascii=True,
        indent=indent,
        separators=(",", ":") if indent is None else None,
        sort_keys=True,
    )


def canonical_hash(payload: object) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
